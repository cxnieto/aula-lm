"""What quantizing costs: the private set again, now on the GGUF files through Ollama, base and tuned."""

import argparse
import time

from .checks import check
from .common import ARTIFACTS, CONFIG, chat, read_rows, unload, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main")
    run = parser.parse_args().run
    cases, report = read_rows(ARTIFACTS / "evalset.jsonl"), {}
    for name in ("base", f"aula-{run}"):
        for kind in ("q8_0", "q4_k_m"):
            totals: dict[str, list[bool]] = {}
            start = time.time()
            for case in cases:
                messages = [
                    {"role": "system", "content": CONFIG["system"]},
                    {"role": "user", "content": case["prompt"]},
                ]
                answer, finished = chat(f"aula-check:{name}-{kind}", messages, seed=CONFIG["seed"])
                for key, good in check(case, answer, finished).items():
                    totals.setdefault(key, []).append(good)
            report[f"{name}-{kind}"] = {k: sum(v) / len(v) for k, v in totals.items()} | {
                "seconds_per_answer": round((time.time() - start) / len(cases), 2)
            }
            unload(f"aula-check:{name}-{kind}")
            print(name, kind, report[f"{name}-{kind}"], flush=True)
    write_json(ARTIFACTS / "eval" / f"served-{run}.json", report)


if __name__ == "__main__":
    main()
