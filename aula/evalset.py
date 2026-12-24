"""Builds the 150 private test cases and freezes them. It runs before any training data exists."""

import random

from .common import ARTIFACTS, CONFIG, ROOT, read_json, read_rows, sha256, text_id, write_json, write_rows

PATH = ARTIFACTS / "evalset.jsonl"
DAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
PLAN = [
    "Tengo parcial de {a} y de {b} el {exam}. Solo puedo estudiar {days}, {hours} horas cada día. "
    "Hazme un horario día por día.",
    "Ayúdame a organizarme: debo repasar {a} y {b} para el {exam}. Estoy libre {days}, {hours} horas por día. "
    "Dame el plan por día.",
]


def words(days: list[str]) -> str:
    return ", ".join(days[:-1]) + " y " + days[-1]


def plan_case(rng: random.Random, subjects: list[str], templates: list[str]) -> dict:
    a, b = rng.sample(subjects, 2)
    exam = rng.randrange(3, 7)
    days = sorted(rng.sample(range(exam), rng.choice([2, 3])))
    names = [DAYS[d] for d in days]
    prompt = rng.choice(templates).format(
        a=a, b=b, exam=DAYS[exam], days=words([f"el {d}" for d in names]), hours=rng.choice([1, 2, 3])
    )
    other = [d for i, d in enumerate(DAYS) if i not in days and i != exam]
    return {"task": "plan", "prompt": prompt, "must": [a, b, *names], "must_not": other}


def main() -> None:
    lock = ROOT / "data" / "evalset.sha256"
    if PATH.exists() and lock.exists() and lock.read_text().strip() == sha256(PATH):
        print("evaluation set already frozen")
        return
    if (ARTIFACTS / "train.jsonl").exists():
        raise SystemExit("The evaluation set changed after building training data. Delete artifacts/ and start over.")
    rng = random.Random(CONFIG["seed"])
    source = read_json(ROOT / "data" / "eval_prompts.json")
    cases = [
        {"task": "explicar", "prompt": f"{q} Usa menos de 150 palabras.", "max_words": 150} for q in source["explicar"]
    ]
    held_out = [(r, p) for r in read_rows(ARTIFACTS / "passages.jsonl") if r["split"] == "eval" for p in r["passages"]]
    if len(held_out) < 50:
        raise SystemExit(f"Only {len(held_out)} evaluation passages; 50 are needed.")
    for row, passage in rng.sample(held_out, 50):
        limit = rng.choice([60, 80, 100])
        prompt = f"Resume este apunte de clase en un máximo de {limit} palabras:\n\n{passage}"
        cases.append(
            {"task": "resumir", "prompt": prompt, "max_words": limit, "passage": passage, "source": row["url"]}
        )
    seen = set()
    while len(seen) < 50:
        case = plan_case(rng, source["materias"], PLAN)
        if case["prompt"] not in seen:
            seen.add(case["prompt"])
            cases.append(case)
    cases = [{"id": text_id(c["prompt"])} | c for c in cases]
    write_rows(PATH, cases)
    lock.write_text(sha256(PATH) + "\n")
    write_json(
        ARTIFACTS / "evalset_counts.json",
        {t: sum(c["task"] == t for c in cases) for t in ("explicar", "resumir", "plan")},
    )
    print(f"{len(cases)} cases frozen, sha256 {sha256(PATH)[:12]}")


if __name__ == "__main__":
    main()
