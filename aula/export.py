"""Merges the adapter, converts base and tuned to GGUF with the same tools, and registers both in Ollama."""

import argparse
import shutil
import subprocess
import sys

import torch
from huggingface_hub import snapshot_download

from .common import ARTIFACTS, CONFIG, ROOT, base_revision, sha256, write_json
from .evaluate import load

TEMPLATE = """{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""


def modelfile(gguf: str) -> str:
    return (
        f'FROM ./{gguf}\nTEMPLATE """{TEMPLATE}"""\nSYSTEM """{CONFIG["system"]}"""\n'
        f'PARAMETER stop "<|im_end|>"\nPARAMETER temperature 0.3\nPARAMETER repeat_penalty 1.0\nPARAMETER num_ctx 4096\n'
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main")
    run = parser.parse_args().run
    out = ARTIFACTS / "gguf"
    merged = ARTIFACTS / "merged" / run
    out.mkdir(parents=True, exist_ok=True)
    base = snapshot_download(
        CONFIG["base_model"], revision=base_revision(), allow_patterns=["*.json", "*.safetensors", "*.txt"]
    )
    net, tokenizer = load(CONFIG["base_model"], base_revision(), str(ROOT / "runs" / run / "adapter"))
    net.to(torch.bfloat16).save_pretrained(merged)
    tokenizer.save_pretrained(merged)
    # The converter recognizes the tokenizer by its own files, and training does not change them.
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(f"{base}/{name}", merged / name)
    del net
    llama = ROOT / "tools" / "llama.cpp"
    quantize = next((ROOT / "tools" / "bin").rglob("llama-quantize*"))
    files = {}
    for name, folder in (("base", base), (f"aula-{run}", merged)):
        for kind in ("f16", "q8_0"):
            target = out / f"{name}-{kind}.gguf"
            subprocess.run(
                [sys.executable, llama / "convert_hf_to_gguf.py", folder, "--outfile", target, "--outtype", kind],
                check=True,
            )
            files[target.name] = {"mib": target.stat().st_size >> 20, "sha256": sha256(target)}
        target = out / f"{name}-q4_k_m.gguf"
        subprocess.run([quantize, out / f"{name}-f16.gguf", target, "Q4_K_M"], check=True)
        files[target.name] = {"mib": target.stat().st_size >> 20, "sha256": sha256(target)}
        for kind in ("q8_0", "q4_k_m"):
            recipe = out / f"Modelfile.{name}-{kind}"
            recipe.write_text(modelfile(f"{name}-{kind}.gguf"), "utf-8", newline="\n")
            tag = f"aula-check:{name}-{kind}"
            subprocess.run(["ollama", "create", tag, "-f", recipe.name], cwd=out, check=True)
    write_json(ARTIFACTS / "gguf.json", files)
    (merged / "exported").touch()


if __name__ == "__main__":
    main()
