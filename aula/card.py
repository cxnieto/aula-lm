"""Prepares the folder for Hugging Face. It uploads only with --upload, and refuses if the evaluation is not finished."""

import argparse
import shutil

from .common import ARTIFACTS, CONFIG, ROOT, read_json
from .report import table


def card(run: str, repo: str) -> str:
    report = read_json(ARTIFACTS / "eval" / f"report-{run}.json")
    data = read_json(ARTIFACTS / "dataset.json")
    summary = read_json(ROOT / "runs" / run / "summary.json")
    served = read_json(ARTIFACTS / "eval" / f"served-{run}.json", {})
    sources = "\n".join(f"| {name} | {n} |" for name, n in sorted(data["by_source"].items()))
    keys = ["finished", "length", "numbers_in_source", "covers_everything", "only_free_days"]
    loss = "\n".join(
        f"| {name} | " + " | ".join(f"{row[k]:.1%}" if k in row else "" for k in keys) + " |"
        for name, row in served.items()
    )
    gguf = "\n".join(
        f"- `{n}`: {f['mib']} MiB" for n, f in read_json(ARTIFACTS / "gguf.json", {}).items() if "base" not in n
    )
    return f"""---
language: es
license: apache-2.0
base_model: {CONFIG["base_model"]}
library_name: transformers
pipeline_tag: text-generation
tags: [lora, education, spanish, gguf]
datasets: [CohereLabs/aya_dataset, OpenAssistant/oasst2]
---

# {repo.split("/")[-1]}

A LoRA fine-tune of {CONFIG["base_model"]} that answers students in Spanish: explains topics, summarizes class notes and writes study plans. It was built for students in Panama. That describes who it is for: the training **does not make it a reliable source of facts about Panama** or anything else.

## Results

Both models ran with the same prompts, template, precision and settings.

{table(report)}
"Tuned" is this model. The success rules were fixed before training: preference above 50% with the whole 95% interval, and no benchmark clearly down by more than {CONFIG["eval"]["max_benchmark_drop"]:.0%} (its interval must leave out zero).

### After quantizing

Automatic checks on the private set, through Ollama.

| Model | {" | ".join(keys)} |
|---|{"---:|" * len(keys)}
{loss}

## Training data

{data["train"]} rows for training and {data["validation"]} for validation.

| Source | Rows |
|---|---:|
{sources}

- Aya and OASST2 are Apache 2.0. The synthetic answers were written by {CONFIG["teacher"]} (Apache 2.0) from Spanish Wikipedia passages (CC BY-SA), and rows that failed automatic checks were removed.
- Rows with emails, phone numbers, ID or card numbers were removed with patterns. Patterns can miss things.
- {data["near_duplicates"]} near duplicates and {data["overlaps_evaluation"]} rows that shared text with an evaluation set were removed.

## Training

LoRA rank {CONFIG["train"]["rank"]}, {CONFIG["train"]["epochs"]} epochs, learning rate {CONFIG["train"]["learning_rate"]}, seed {CONFIG["seed"]}, {summary["minutes"]} minutes. Base model revision `{summary["revision"]}`.

## Limitations

- It has 1.5 billion parameters and invents facts. Check anything you will be graded on.
- The private set was written by the author with help from an AI assistant, and one person labeled the pairs.
- The synthetic part of the training data comes from the same model family, so it can repeat its mistakes.
- Do not use it for medical, legal or financial decisions, or to grade students.

## Files

{gguf}

Ollama: download a GGUF and its Modelfile into one folder, and run `ollama create aula -f Modelfile.aula-{run}-q4_k_m`.

## License

Apache 2.0, like the base model. Wikipedia text used in training is by its contributors, under CC BY-SA.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main")
    parser.add_argument("--repo", default="cxnieto/aula-1.5b")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    report = read_json(ARTIFACTS / "eval" / f"report-{args.run}.json")
    if not report or report["decided_by"] is None:
        raise SystemExit("The evaluation is not finished: label the pairs and run the report first.")
    out = ARTIFACTS / "hub"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(
        ROOT / "runs" / args.run / "adapter", out / "adapter", ignore=shutil.ignore_patterns("README.md", "*.bin")
    )
    shutil.copytree(ARTIFACTS / "merged" / args.run, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("exported"))
    for path in (ARTIFACTS / "gguf").glob(f"*aula-{args.run}-q*"):
        shutil.copy(path, out / path.name)
    (out / "README.md").write_text(card(args.run, args.repo), "utf-8", newline="\n")
    print(f"Read {out / 'README.md'} before uploading.")
    if args.upload:
        from huggingface_hub import HfApi

        HfApi().create_repo(args.repo, exist_ok=True)
        HfApi().upload_folder(repo_id=args.repo, folder_path=out, commit_message="Release")
        print(f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
