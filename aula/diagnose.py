"""Which kinds of instruction the tuned model stopped following in IFEval_es."""

import argparse
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

from .common import read_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="where base.json and main.json are")
    folder = parser.parse_args().folder
    base, tuned = (read_json(folder / f"{n}.json")["benchmarks"]["ifeval_es"]["cases"] for n in ("base", "main"))
    kinds = defaultdict(list)
    for i, row in enumerate(load_dataset("BSC-LT/IFEval_es", split="test")):
        pair = base[f"ifeval_es/{i}"], tuned[f"ifeval_es/{i}"]
        for name in {n.removeprefix("es:") for n in row["instruction_id_list"]}:
            kinds[name].append(pair)
    print("| Prompts with this instruction | n | Base | Tuned |\n|---|---:|---:|---:|")
    rows = sorted(kinds.items(), key=lambda k: sum(t - b for b, t in k[1]))
    for name, pairs in rows:
        was, now = (sum(p[i] for p in pairs) for i in (0, 1))
        print(f"| {name} | {len(pairs)} | {was:.0f} | {now:.0f} |")


if __name__ == "__main__":
    main()
