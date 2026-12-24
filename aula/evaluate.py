"""Runs the same benchmarks and the same private set on the base model or on an adapter."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .checks import check
from .common import ARTIFACTS, CONFIG, ROOT, base_revision, read_json, read_rows, sha256, write_json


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


def benchmarks(net, tokenizer, batch: int) -> dict:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    result = lm_eval.simple_evaluate(
        model=HFLM(pretrained=net, tokenizer=tokenizer, batch_size=batch),
        tasks=CONFIG["eval"]["tasks"],
        apply_chat_template=True,
        random_seed=CONFIG["seed"],
        bootstrap_iters=0,
    )
    found = {}
    for task, samples in result["samples"].items():
        metric = "acc" if "acc" in samples[0] else "prompt_level_strict_acc"
        family = next(t for t in CONFIG["eval"]["tasks"] if task.startswith(t))
        rows = found.setdefault(family, {"metric": metric, "cases": {}})["cases"]
        rows |= {f"{task}/{s['doc_id']}": float(s[metric]) for s in samples}
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="name under runs/; without it, the base model is evaluated")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    path = ARTIFACTS / "eval" / f"{args.run or 'base'}.json"
    saved = read_json(path, {})
    frozen = sha256(ARTIFACTS / "evalset.jsonl")
    if saved.get("evalset_sha256") == frozen and "benchmarks" in saved:
        print(f"{path.name} already exists")
        return
    cases = read_rows(ARTIFACTS / "evalset.jsonl")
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
    report["benchmarks"] = benchmarks(net, tokenizer, args.batch)
    write_json(path, report)


if __name__ == "__main__":
    main()
