"""Checks the tuned model inside bare-llm: same tokens and same predictions as transformers on real text."""

import argparse
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import ARTIFACTS, read_rows, write_json


def run(binary: str, model: str, text: str, mode: str) -> list[list[str]]:
    result = subprocess.run([binary, model, text, mode], capture_output=True, encoding="utf-8", check=True)
    return [line.split() for line in result.stdout.splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main")
    parser.add_argument("--binary", required=True)
    args = parser.parse_args()
    merged = ARTIFACTS / "merged" / args.run
    tokenizer = AutoTokenizer.from_pretrained(merged)
    net = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float32).eval()
    texts = [c["passage"] for c in read_rows(ARTIFACTS / "evalset.jsonl") if "passage" in c][:3]
    texts = [" ".join(t.split()[:60]) for t in texts]
    report = {}
    for kind in ("f16", "q8_0"):
        model = str(ARTIFACTS / "gguf" / f"aula-{args.run}-{kind}.gguf")
        same_tokens = same = total = 0
        for text in texts:
            tokens = tokenizer.encode(text, add_special_tokens=False)
            same_tokens += tokens == [int(r[0]) for r in run(args.binary, model, text, "--tokens")]
            with torch.no_grad():
                best = net(torch.tensor([tokens])).logits[0].argmax(-1).tolist()
            scores = run(args.binary, model, text, "--score")
            total += len(scores)
            same += sum(int(row[0]) == want for row, want in zip(scores, best, strict=False))
        report[kind] = {"texts": len(texts), "same_tokens": same_tokens, "positions": total, "same_best_token": same}
        print(kind, report[kind])
    write_json(ARTIFACTS / "eval" / f"bare-{args.run}.json", report)


if __name__ == "__main__":
    main()
