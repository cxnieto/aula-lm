import argparse
import os
import subprocess
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

from .common import ARTIFACTS, CONFIG, ROOT, base_revision, read_json, read_rows, sha256, write_json


class Deadline(TrainerCallback):
    """Saves and stops before the machine is taken away; the next run continues from there."""

    def __init__(self, hours: float):
        self.end = time.time() + hours * 3600
        self.reached = False

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() > self.end and state.global_step < state.max_steps:
            self.reached = control.should_save = control.should_training_stop = True


def conversations(name: str) -> Dataset:
    system = {"role": "system", "content": CONFIG["system"]}
    return Dataset.from_list(
        [
            {
                "prompt": [system, {"role": "user", "content": r["prompt"]}],
                "completion": [{"role": "assistant", "content": r["answer"]}],
            }
            for r in read_rows(ARTIFACTS / f"{name}.jsonl")
        ]
    )


def commit() -> str:
    result = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() or "no git"


def train(name: str, model: str, revision: str | None, batch: int, steps: int = -1, hours: float = 1e6) -> dict | None:
    t, out, gpu = CONFIG["train"], ROOT / "runs" / name, torch.cuda.is_available()
    set_seed(CONFIG["seed"])
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "aula-lm")
    deadline = Deadline(hours)
    trainer = SFTTrainer(
        model=AutoModelForCausalLM.from_pretrained(
            model,
            revision=revision,
            dtype=torch.bfloat16 if gpu else torch.float32,
            device_map={"": 0} if gpu else None,
        ),
        processing_class=AutoTokenizer.from_pretrained(model, revision=revision),
        train_dataset=conversations("train"),
        eval_dataset=conversations("validation"),
        peft_config=LoraConfig(
            r=t["rank"],
            lora_alpha=t["alpha"],
            lora_dropout=t["dropout"],
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        args=SFTConfig(
            output_dir=str(out),
            run_name=name,
            report_to="mlflow",
            seed=CONFIG["seed"],
            num_train_epochs=t["epochs"],
            max_steps=steps,
            learning_rate=t["learning_rate"],
            lr_scheduler_type="cosine",
            warmup_steps=0.05,
            per_device_train_batch_size=batch,
            per_device_eval_batch_size=batch,
            gradient_accumulation_steps=max(1, t["effective_batch"] // batch),
            activation_checkpointing=True,
            max_length=t["max_length"],
            bf16=gpu,
            use_cpu=not gpu,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=t["epochs"] > 1,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        ),
        callbacks=[deadline],
    )
    start = time.time()
    checkpoints = list(out.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=bool(checkpoints))
    if deadline.reached:
        print(f"stopped at step {trainer.state.global_step} of {trainer.state.max_steps}")
        return None
    trainer.save_model(str(out / "adapter"))
    best = [r["eval_loss"] for r in trainer.state.log_history if "eval_loss" in r]
    summary = {
        "name": name,
        "commit": commit(),
        "base_model": model,
        "revision": revision,
        "config": CONFIG,
        "batch": batch,
        "dataset_sha256": {n: sha256(ARTIFACTS / f"{n}.jsonl") for n in ("train", "validation")},
        "eval_loss_by_epoch": best,
        "minutes": round((time.time() - start) / 60, 1),
        "resumed": bool(checkpoints),
        "peak_vram_mib": torch.cuda.max_memory_reserved() >> 20 if gpu else None,
        "torch": torch.__version__,
    }
    write_json(out / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="main")
    parser.add_argument("--steps", type=int, default=-1, help="stop early, only to test the installation")
    parser.add_argument("--hours", type=float, default=1e6, help="save and stop after this time")
    args = parser.parse_args()
    name = args.name
    if (ROOT / "runs" / name / "summary.json").exists():
        print(f"runs/{name} is already trained; use --name for another run")
        return
    batch = read_json(ARTIFACTS / "hardware.json", {"batch": 1})["batch"]
    print(train(name, CONFIG["base_model"], base_revision(), batch, args.steps, args.hours))


if __name__ == "__main__":
    main()
