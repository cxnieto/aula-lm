"""Runs the same benchmarks and the same private set on the base model or on an adapter."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .checks import check
from .common import ARTIFACTS, CONFIG, ROOT, base_revision, read_json, read_rows, sha256, shard, write_json


def load(model: str, revision: str | None, adapter: str | None):
    gpu = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
    net = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, dtype=torch.bfloat16 if gpu else torch.float32, device_map={"": 0} if gpu else None
    )
    if adapter:
        from peft import PeftModel

        # Merged, as it is served later. It also makes both runs go through the same layers.
        net = PeftModel.from_pretrained(net, adapter).merge_and_unload()
    return net.eval(), tokenizer


def generate(net, tokenizer, prompts: list[str], batch: int) -> list[tuple[str, bool]]:
    out = []
    ends = net.generation_config.eos_token_id
    ends = {*(ends if isinstance(ends, list) else [ends]), tokenizer.eos_token_id}
    for start in range(0, len(prompts), batch):
        chats = [
            [{"role": "system", "content": CONFIG["system"]}, {"role": "user", "content": p}]
            for p in prompts[start : start + batch]
        ]
        inputs = tokenizer.apply_chat_template(
            chats, add_generation_prompt=True, padding=True, return_tensors="pt", return_dict=True
        ).to(net.device)
        with torch.no_grad():
            tokens = net.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                max_new_tokens=CONFIG["eval"]["max_new_tokens"],
                pad_token_id=tokenizer.pad_token_id,
            )[:, inputs["input_ids"].shape[1] :]
        for row in tokens.tolist():
            out.append((tokenizer.decode(row, skip_special_tokens=True).strip(), bool(ends & set(row))))
        print(f"private set {min(start + batch, len(prompts))}/{len(prompts)}", flush=True)
    return out


def benchmarks(net, tokenizer, batch: int, tasks: list[str], samples: list[int] | None = None) -> dict:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    result = lm_eval.simple_evaluate(
        model=HFLM(pretrained=net, tokenizer=tokenizer, batch_size=batch),
        tasks=tasks,
        samples={tasks[0]: samples} if samples else None,
        apply_chat_template=True,
        random_seed=CONFIG["seed"],
        bootstrap_iters=0,
    )
    found = {}
    for task, rows in result["samples"].items():
        metric = "acc" if "acc" in rows[0] else "prompt_level_strict_acc"
        family = next(t for t in CONFIG["eval"]["tasks"] if task.startswith(t))
        cases = {f"{task}/{r['doc_id']}": float(r[metric]) for r in rows}
        found.setdefault(family, {"metric": metric, "cases": {}})["cases"] |= cases
    return found


def merge(name: str) -> dict:
    """Joins the parts that several machines evaluated, and refuses if one is missing or was run in another way."""
    parts = [read_json(p) for p in sorted((ARTIFACTS / "eval" / "parts").glob(f"{name}-*.json"))]
    if not parts:
        raise SystemExit(f"there are no parts of {name}")
    same = ("model", "base_model", "revision", "evalset_sha256", "settings")
    report = {key: parts[0][key] for key in same} | {"benchmarks": {}}
    answers = {}
    for part in parts:
        if any(part[key] != report[key] for key in same):
            raise SystemExit(f"the parts of {name} were not run in the same way")
        answers |= {a["id"]: a for a in part["answers"]}
        for task, found in part["benchmarks"].items():
            report["benchmarks"].setdefault(task, {"metric": found["metric"], "cases": {}})["cases"] |= found["cases"]
    cases = read_rows(ARTIFACTS / "evalset.jsonl")
    if missing := [c["id"] for c in cases if c["id"] not in answers]:
        raise SystemExit(f"{len(missing)} answers of {name} are missing")
    for task, size in (("belebele_spa_Latn", 900), ("ifeval_es", 541)):
        if len(report["benchmarks"].get(task, {"cases": {}})["cases"]) != size:
            raise SystemExit(f"{task} of {name} is not complete")
    if "global_mmlu_es" not in report["benchmarks"]:
        raise SystemExit(f"global_mmlu_es of {name} is missing")
    report["benchmarks"] = dict(sorted(report["benchmarks"].items()))
    return report | {"answers": [answers[c["id"]] for c in cases]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="name under runs/; without it, the base model is evaluated")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--part", choices=["private", *CONFIG["eval"]["tasks"]], help="run only this part")
    parser.add_argument("--shard", type=shard, default=(0, 1))
    parser.add_argument("--merge", action="store_true", help="join the parts")
    args = parser.parse_args()
    path = ARTIFACTS / "eval" / f"{args.run or 'base'}.json"
    if args.merge:
        return write_json(path, merge(args.run or "base"))
    index, count = args.shard
    if args.part:
        path = path.parent / "parts" / f"{path.stem}-{args.part}-{index}.json"
    saved = read_json(path, {})
    frozen = sha256(ARTIFACTS / "evalset.jsonl")
    if saved.get("evalset_sha256") == frozen and "benchmarks" in saved:
        print(f"{path.name} already exists")
        return
    cases = read_rows(ARTIFACTS / "evalset.jsonl")[index::count] if args.part in (None, "private") else []
    adapter = str(ROOT / "runs" / args.run / "adapter") if args.run else None
    net, tokenizer = load(CONFIG["base_model"], base_revision(), adapter)
    answers = generate(net, tokenizer, [c["prompt"] for c in cases], args.batch)
    report = {
        "model": args.run or "base",
        "base_model": CONFIG["base_model"],
        "revision": base_revision(),
        "evalset_sha256": frozen,
        "settings": {"batch": args.batch, "greedy": True, "system": CONFIG["system"], "torch": torch.__version__},
        "answers": [
            {"id": c["id"], "task": c["task"], "answer": a, "checks": check(c, a, end)}
            for c, (a, end) in zip(cases, answers, strict=True)
        ],
    }
    write_json(path, report)
    tasks = [args.part] if args.part else CONFIG["eval"]["tasks"]
    sizes = {"belebele_spa_Latn": 900, "ifeval_es": 541}
    samples = list(range(index, sizes[args.part], count)) if count > 1 and args.part != "private" else None
    report["benchmarks"] = {} if args.part == "private" else benchmarks(net, tokenizer, args.batch, tasks, samples)
    write_json(path, report)


if __name__ == "__main__":
    main()
