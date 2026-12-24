"""Joins the sources, cleans them and writes train.jsonl and validation.jsonl. Every row keeps source and license."""

import random
import re
from collections import Counter

from datasketch import MinHash, MinHashLSH

from .checks import foreign, plain
from .common import ARTIFACTS, CONFIG, ROOT, read_rows, sha256, text_id, write_json, write_rows

PRIVATE = {
    "email": r"[\w.+-]+@[\w-]+\.\w{2,}",
    "panama_id": r"\b(?:\d{1,2}|PE|E|N)-\d{1,4}-\d{1,6}\b",
    "phone": r"(?:\+\d{1,3}[\s-]?)?\(?\b\d{3,4}\)?[\s-]\d{4}\b(?!\s*(?:a\.|d\.))|\b6\d{7}\b",
    "card": r"\b(?:\d[ -]?){15}\d\b",
    "ip": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}
YEARS = re.compile(r"\b[12]\d{3}\s?[-–]\s?[12]\d{3}\b")
CLAIMS = re.compile(r"\b(openai|chatgpt|open ?assistant|laion|como (un )?modelo de lenguaje|cohere|alibaba)\b", re.I)


def aya() -> list[dict]:
    from datasets import load_dataset

    rows = load_dataset("CohereLabs/aya_dataset", split="train")
    return [
        {"prompt": r["inputs"], "answer": r["targets"], "source": "CohereLabs/aya_dataset", "license": "Apache-2.0"}
        for r in rows
        if r["language_code"] == "spa"
    ]


def oasst() -> list[dict]:
    from datasets import load_dataset

    return pairs(load_dataset("OpenAssistant/oasst2", split="train"))


def pairs(messages) -> list[dict]:
    """The best rated Spanish answer to each opening question."""
    messages = [m for m in messages if m["lang"] == "es" and not m["deleted"] and m["review_result"]]
    roots = {m["message_id"]: m["text"] for m in messages if m["role"] == "prompter" and m["parent_id"] is None}
    return [
        {
            "prompt": roots[m["parent_id"]],
            "answer": m["text"],
            "source": "OpenAssistant/oasst2",
            "license": "Apache-2.0",
        }
        for m in messages
        if m["role"] == "assistant" and m["parent_id"] in roots and m["rank"] == 0
    ]


def synthetic() -> list[dict]:
    return [
        {k: r[k] for k in ("prompt", "answer", "group", "url", "license", "task")}
        | {"source": f"synthetic/{r['teacher']}"}
        for r in read_rows(ARTIFACTS / "synthetic.jsonl")
        if not r["failed"]
    ]


def handwritten() -> list[dict]:
    rows = read_rows(ROOT / "data" / "handwritten.jsonl")
    return [
        {"prompt": r["prompt"], "answer": r["answer"], "source": "handwritten", "license": "CC-BY-SA-4.0"} for r in rows
    ]


def reject(row: dict) -> str | None:
    text, limits = f"{row['prompt']}\n{row['answer']}", CONFIG["data"]
    if foreign(text):
        return "foreign_script"
    for name, pattern in PRIVATE.items():
        if re.search(pattern, YEARS.sub(" ", text)):
            return f"private_{name}"
    if CLAIMS.search(text):
        return "talks_as_another_assistant"
    size = len(row["answer"].split())
    if size < limits["min_answer_words"]:
        return "too_short"
    if size > limits["max_answer_words"] or len(row["prompt"].split()) > 500:
        return "too_long"
    if not re.search(r"\b(el|la|los|las|que|de|en|un|una)\b", row["answer"].lower()):
        return "not_spanish"
    return None


def grams(text: str, size: int) -> set[str]:
    words = re.findall(r"\w+", plain(text))
    return {" ".join(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}


def deduplicate(rows: list[dict], threshold: float) -> tuple[list[dict], int]:
    index = MinHashLSH(threshold=threshold, num_perm=128)
    kept = []
    for row in rows:
        signature = MinHash(num_perm=128)
        signature.update_batch([g.encode() for g in grams(f"{row['prompt']} {row['answer']}", 5)])
        if index.query(signature):
            continue
        index.insert(row["id"], signature)
        kept.append(row)
    return kept, len(rows) - len(kept)


def evaluation_texts() -> list[str]:
    from datasets import load_dataset

    texts = [r["prompt"] for r in read_rows(ARTIFACTS / "evalset.jsonl")]
    for r in load_dataset("facebook/belebele", "spa_Latn", split="test"):
        texts += [r["flores_passage"], r["question"]]
    texts += [r["question"] for r in load_dataset("CohereLabs/Global-MMLU-Lite", "es", split="test")]
    texts += [r["prompt"] for r in load_dataset("BSC-LT/IFEval_es", split="test")]
    return texts


def build(sources: dict[str, list[dict]], held_out: list[str]) -> tuple[list[dict], list[dict], dict]:
    limits, rng = CONFIG["data"], random.Random(CONFIG["seed"])
    report, rows = {"sources": {}, "rejected": Counter()}, []
    for name, found in sources.items():
        good, seen = [], set()
        for row in found:
            row = row | {"prompt": row["prompt"].strip(), "answer": row["answer"].strip()}
            row = {"id": text_id(row["prompt"], row["answer"])} | row
            if reason := reject(row):
                report["rejected"][reason] += 1
            elif row["id"] not in seen:
                seen.add(row["id"])
                good.append(row)
        rng.shuffle(good)
        good = good[: limits.get(f"{name}_max", len(good))]
        report["sources"][name] = {"found": len(found), "used_before_deduplication": len(good)}
        rows += good
    rows, report["near_duplicates"] = deduplicate(rows, limits["near_duplicate"])

    size = limits["overlap_words"]
    # Shorter texts cannot share a run of that many words, so they are compared whole.
    forbidden = set().union(*(grams(t, size) for t in held_out)) if held_out else set()
    clean = [r for r in rows if not grams(r["prompt"], size) & forbidden and not grams(r["answer"], size) & forbidden]
    report["overlaps_evaluation"] = len(rows) - len(clean)

    # Rows from one article stay together: otherwise validation would contain texts already seen in training.
    groups = sorted({r.get("group") or r["prompt"] for r in clean})
    rng.shuffle(groups)
    chosen = set(groups[: max(1, int(len(groups) * limits["validation"]))])
    validation = [r for r in clean if (r.get("group") or r["prompt"]) in chosen]
    train = [r for r in clean if (r.get("group") or r["prompt"]) not in chosen]
    rng.shuffle(train)
    report |= {"train": len(train), "validation": len(validation), "by_source": Counter(r["source"] for r in train)}
    return train, validation, report


def main() -> None:
    sources = {"aya": aya(), "oasst": oasst(), "synthetic": synthetic(), "handwritten": handwritten()}
    train, validation, report = build(sources, evaluation_texts())
    write_rows(ARTIFACTS / "train.jsonl", train)
    write_rows(ARTIFACTS / "validation.jsonl", validation)
    write_rows(ARTIFACTS / "review.jsonl", random.Random(CONFIG["seed"]).sample(train, min(100, len(train))))
    report["sha256"] = {n: sha256(ARTIFACTS / f"{n}.jsonl") for n in ("train", "validation")}
    write_json(ARTIFACTS / "dataset.json", report)
    print(report)
    print("Read artifacts/review.jsonl: 100 random training rows.")


if __name__ == "__main__":
    main()
