"""A local model of another family compares both answers, blind and in both orders. If the orders disagree, it is a tie."""

import argparse
import json

from .common import ARTIFACTS, CONFIG, append_row, chat, read_json, read_rows, shard, unload

RULES = """Eres un profesor que compara dos respuestas a un estudiante. Decide cuál le sirve más, en este orden:
1. Correcta: sin datos falsos ni inventados. Si hay un texto, solo cuenta lo que dice el texto.
2. Cumple lo pedido: límite de palabras, días, materias.
3. Clara y ordenada para estudiar.
No premies el largo. Si son equivalentes, responde "empate"."""
SCHEMA = {
    "type": "object",
    "properties": {"motivo": {"type": "string"}, "mejor": {"type": "string", "enum": ["A", "B", "empate"]}},
    "required": ["motivo", "mejor"],
}


def ask(prompt: str, a: str, b: str) -> str:
    text = f"PETICIÓN:\n{prompt}\n\nRESPUESTA A:\n{a}\n\nRESPUESTA B:\n{b}\n\nExplica el motivo en una frase y elige."
    messages = [{"role": "system", "content": RULES}, {"role": "user", "content": text}]
    answer, _ = chat(CONFIG["judge"], messages, seed=CONFIG["seed"], tokens=300, schema=SCHEMA)
    try:
        return json.loads(answer)["mejor"]
    except (json.JSONDecodeError, KeyError):
        return "invalid"


def combine(first: str, second: str) -> float | None:
    """Points of the tuned model: it is B in the first order and A in the second."""
    if "invalid" in (first, second):
        return None
    if (first, second) == ("B", "A"):
        return 1.0
    if (first, second) == ("A", "B"):
        return 0.0
    return 0.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main")
    parser.add_argument("--shard", type=shard, default=(0, 1))
    args = parser.parse_args()
    run, (index, count) = args.run, args.shard
    path = ARTIFACTS / "eval" / f"judge-{run}.jsonl"
    prompts = {c["id"]: c["prompt"] for c in read_rows(ARTIFACTS / "evalset.jsonl")}
    base, tuned = (
        {a["id"]: a["answer"] for a in read_json(ARTIFACTS / "eval" / f"{name}.json")["answers"]}
        for name in ("base", run)
    )
    done = {r["id"] for r in read_rows(path)}
    for i, (key, prompt) in enumerate(list(prompts.items())[index::count], 1):
        if key in done:
            continue
        first, second = ask(prompt, base[key], tuned[key]), ask(prompt, tuned[key], base[key])
        append_row(path, {"id": key, "orders": [first, second], "tuned": combine(first, second)})
        if i % 10 == 0:
            print(f"judge {i}/{len(prompts) // count}", flush=True)
    unload(CONFIG["judge"])


if __name__ == "__main__":
    main()
