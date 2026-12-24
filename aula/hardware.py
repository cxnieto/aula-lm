"""Measures what fits on this GPU: free VRAM, and peak VRAM and speed of real LoRA steps."""

import platform
import subprocess
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from .common import ARTIFACTS, CONFIG, base_revision, write_json

STEPS = 10
KEEP_FREE = 0.9


def measure(model, batch: int, length: int) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6)
    tokens = torch.randint(0, 50000, (batch, length), device="cuda")
    try:
        for step in range(STEPS + 2):
            if step == 2:
                torch.cuda.synchronize()
                start = time.perf_counter()
            with torch.autocast("cuda", torch.bfloat16):
                model(input_ids=tokens, labels=tokens).loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - start) / STEPS
    except torch.OutOfMemoryError:
        return {"batch": batch, "length": length, "fits": False}
    # Windows can move VRAM to system memory instead of failing, so a peak near the limit does not count as fitting.
    peak, total = torch.cuda.max_memory_reserved(), torch.cuda.get_device_properties(0).total_memory
    return {
        "batch": batch,
        "length": length,
        "fits": peak < total * KEEP_FREE,
        "peak_mib": peak >> 20,
        "seconds_per_step": round(seconds, 3),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch does not see the GPU. Run setup.ps1 again and read its last lines.")
    query = "name,driver_version,memory.total,memory.used,memory.free"
    smi = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True
    )
    report = {
        "nvidia_smi": dict(zip(query.split(","), smi.stdout.strip().split(", "), strict=False)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "system": platform.platform(),
    }
    print(report)
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["base_model"], revision=base_revision(), dtype=torch.bfloat16, device_map={"": 0}
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    t = CONFIG["train"]
    model = get_peft_model(
        model, LoraConfig(r=t["rank"], lora_alpha=t["alpha"], target_modules="all-linear", task_type="CAUSAL_LM")
    )
    model.train()
    report["runs"] = []
    for batch in (1, 2, 4, 8):
        found = measure(model, batch, t["max_length"])
        print(found)
        report["runs"].append(found)
        if not found["fits"]:
            break
    fitting = [r for r in report["runs"] if r["fits"]]
    if not fitting:
        raise SystemExit("Not even batch 1 fits. Close what uses the GPU, or lower train.max_length in config.yaml.")
    report["batch"] = max(fitting, key=lambda r: r["batch"] / r["seconds_per_step"])["batch"]
    write_json(ARTIFACTS / "hardware.json", report)
    print("batch size for training:", report["batch"])


if __name__ == "__main__":
    main()
