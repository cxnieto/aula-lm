"""A local Apache 2.0 model writes answers from Wikipedia passages. Rows that fail the checks are thrown away."""

import argparse
import random
import time
from collections import Counter

from .checks import check
from .common import ARTIFACTS, CONFIG, ROOT, append_row, chat, read_json, read_rows, shard, text_id, unload
from .evalset import plan_case

PATH = ARTIFACTS / "synthetic.jsonl"
ASKS = {
    "resumir": [
        "Hazme un resumen de esta clase, de {limit} palabras como mucho:\n\n{passage}",
        "Necesito repasar rápido. Resume esto sin pasar de {limit} palabras:\n\n{passage}",
        "¿Cuáles son las ideas principales de este texto? Máximo {limit} palabras.\n\n{passage}",
    ],
    "explicar": [
        "No entendí esta parte del libro. Explícamela con palabras sencillas y un ejemplo:\n\n{passage}",
        "Explícame este apunte como si fuera la primera vez que veo el tema:\n\n{passage}",
        "Explícame esto paso a paso y dime qué es lo más importante para el examen:\n\n{passage}",
    ],
}
PLAN = [
    "Hazme un plan de estudio. Materias: {a} y {b}. Examen: {exam}. Puedo estudiar {days}, {hours} horas por día.",
    "El {exam} me examinan de {a} y {b}. Tengo libre {days} y puedo dedicar {hours} horas cada día. ¿Cómo lo reparto?",
]
GUIDE = {
    "resumir": "Usa solo lo que dice el texto. No agregues cifras ni datos. Respeta el máximo de palabras.",
    "explicar": "Usa solo lo que dice el texto; el ejemplo puede ser cotidiano. No agregues cifras. Menos de 220 palabras.",
    "plan": "Escribe un apartado por cada día libre y ninguno más. Reparte las dos materias, incluye un repaso final "
    "y no nombres otros días de la semana. Menos de 200 palabras.",
}


def requests_for(rng: random.Random, total: int) -> list[dict]:
    pool = [(r, p) for r in read_rows(ARTIFACTS / "passages.jsonl") if r["split"] == "train" for p in r["passages"]]
    rng.shuffle(pool)
    per_task = total // 3
    if not pool:
        raise SystemExit("There are no training passages. Run the wiki step first.")
    cases = []
    for task, start in (("resumir", 0), ("explicar", per_task)):
        for row, passage in pool[start : start + per_task]:
            limit = rng.choice([50, 70, 90, 120])
            prompt = rng.choice(ASKS[task]).format(limit=limit, passage=passage)
            case = {"task": task, "prompt": prompt, "passage": passage, "url": row["url"], "group": row["title"]}
            case["max_words"] = limit if task == "resumir" else 260
            cases.append(case | {"license": row["license"]})
    subjects = read_json(ROOT / "data" / "train_subjects.json")
    for _ in range(per_task):
        case = plan_case(rng, subjects, PLAN)
        cases.append(case | {"group": case["prompt"], "license": "Apache-2.0"})
    rng.shuffle(cases)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=shard, default=(0, 1))
    index, count = parser.parse_args().shard
    seed, teacher = CONFIG["seed"], CONFIG["teacher"]
    cases = requests_for(random.Random(seed + 1), CONFIG["data"]["synthetic_max"])[index::count]
    done = {row["id"] for row in read_rows(PATH)}
    pending = [c for c in cases if text_id(c["prompt"]) not in done]
    start, dropped = time.time(), Counter()
    for i, case in enumerate(pending, 1):
        system = f"{CONFIG['system']} {GUIDE[case['task']]}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": case["prompt"]}]
        answer, finished = chat(teacher, messages, seed=seed, temperature=0.4)
        failed = [name for name, good in check(case, answer, finished).items() if not good]
        dropped.update(failed)
        kept = {k: case.get(k) for k in ("task", "prompt", "group", "url", "license")}
        append_row(
            PATH, {"id": text_id(case["prompt"])} | kept | {"answer": answer, "failed": failed, "teacher": teacher}
        )
        if i % 20 == 0 or i == len(pending):
            left = (time.time() - start) / i * (len(pending) - i) / 60
            print(f"{i}/{len(pending)}, about {left:.0f} min left, dropped so far: {dict(dropped)}", flush=True)
    unload(teacher)


if __name__ == "__main__":
    main()
