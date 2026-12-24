from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).parent.parent
ARTIFACTS = ROOT / "artifacts"
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text("utf-8"))
if extra := os.environ.get("AULA_CONFIG"):
    for section, values in yaml.safe_load((ROOT / extra).read_text("utf-8")).items():
        CONFIG[section] |= values


def read_json(path: Path, default=None):
    return json.loads(path.read_text("utf-8")) if path.exists() else default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", "utf-8", newline="\n")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def write_rows(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shard(text: str) -> tuple[int, int]:
    """ "2/8" is the third of eight parts, which other machines can run at the same time."""
    index, count = map(int, text.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"bad shard {text}")
    return index, count


def text_id(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def base_revision() -> str:
    """The commit of the base model, resolved once and reused by every step."""
    path = ARTIFACTS / "base_model.json"
    saved = read_json(path)
    if not saved or saved["model"] != CONFIG["base_model"]:
        from huggingface_hub import HfApi

        saved = {"model": CONFIG["base_model"], "revision": HfApi().model_info(CONFIG["base_model"]).sha}
        write_json(path, saved)
    return saved["revision"]


def chat(model: str, messages: list[dict], *, seed: int, temperature: float = 0.0, tokens: int = 700, schema=None):
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"seed": seed, "temperature": temperature, "num_predict": tokens, "num_ctx": 4096},
    }
    if schema:
        body["format"] = schema
    response = requests.post(f"{CONFIG['ollama_url']}/api/chat", json=body, timeout=600)
    response.raise_for_status()
    answer = response.json()
    return answer["message"]["content"].strip(), answer.get("done_reason") == "stop"


def unload(model: str) -> None:
    """Gives the VRAM back before the next step needs it."""
    requests.post(f"{CONFIG['ollama_url']}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
