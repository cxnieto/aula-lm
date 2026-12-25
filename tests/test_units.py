import random

import pytest

from aula import dataset, evalset, judge, label, report, wiki
from aula.checks import check, foreign, has, numbers

GOOD = "La célula es la unidad básica de los seres vivos y realiza todas las funciones que un organismo necesita para vivir."


def row(prompt, answer=GOOD, **more):
    return {"prompt": prompt, "answer": answer, "source": "x", "license": "y"} | more


def test_numbers_ignore_list_numbering_and_separators():
    assert numbers("1. Hay 1.500 casos\n2) y 3,5 más en 1999") == {"1500", "35", "1999"}


def test_checks_catch_each_failure():
    case = {"max_words": 5, "passage": "En 1914 abrió."}
    assert all(check(case, "Abrió en 1914.").values())
    assert not check(case, "Abrió en 1915.")["numbers_in_source"]
    assert not check(case, "uno dos tres cuatro cinco seis")["length"]
    assert not check(case, "Abrió.", finished=False)["finished"]
    plan = {"must": ["Química", "miércoles"], "must_not": ["lunes"]}
    assert check(plan, "MIERCOLES: quimica")["covers_everything"]
    assert not check(plan, "Lunes: química")["only_free_days"]
    assert not has("bioquímica", "Química")
    assert foreign("hola 你好") and not foreign("¿Qué tal, señor?")


def test_plan_cases_are_consistent():
    rng = random.Random(1)
    for _ in range(200):
        case = evalset.plan_case(rng, ["Biología", "Redes", "Inglés"], evalset.PLAN)
        assert all(has(case["prompt"], word) for word in case["must"])
        assert not any(has(case["prompt"], word) for word in case["must_not"])


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("escribe a ana@correo.com", "private_email"),
        ("mi cédula es 8-123-4567", "private_panama_id"),
        ("llama al 6123-4567", "private_phone"),
        ("ChatGPT, ayúdame", "talks_as_another_assistant"),
        ("你好", "foreign_script"),
        ("entre 1914-1918 hubo guerra", None),
        ("¿Qué es una célula?", None),
    ],
)
def test_reject(text, reason):
    assert dataset.reject(row(text)) == reason


def test_oasst_takes_only_reviewed_best_spanish_answers():
    def message(id, parent, role, **more):
        base = {"message_id": id, "parent_id": parent, "role": role, "text": id, "lang": "es", "deleted": False}
        return base | {"review_result": True, "rank": 0} | more

    found = dataset.pairs(
        [
            message("q", None, "prompter"),
            message("best", "q", "assistant"),
            message("second", "q", "assistant", rank=1),
            message("en", "q", "assistant", lang="en"),
            message("bad", "q", "assistant", review_result=False),
        ]
    )
    assert [r["answer"] for r in found] == ["best"]


def test_build_removes_duplicates_and_leaks_and_keeps_articles_together():
    rng = random.Random(2)
    vocabulary = [f"palabra{i}" for i in range(400)]

    def text():
        return "la " + " ".join(rng.choices(vocabulary, k=40))

    rows = [row(text(), text(), group=f"article {i // 4}") for i in range(200)]
    leaked = "uno dos tres cuatro cinco seis siete ocho nueve diez"
    rows += [row(rows[0]["prompt"], rows[0]["answer"] + " fin"), row(f"Dime: {leaked}", text())]
    train, validation, info = dataset.build({"synthetic": rows}, [f"Antes {leaked} después"])
    assert info["near_duplicates"] == 1
    assert info["overlaps_evaluation"] == 1
    assert len(train) + len(validation) == 200
    assert validation and not {r["group"] for r in train} & {r["group"] for r in validation}
    assert dataset.build({"synthetic": rows}, [])[0][0]["id"] == dataset.build({"synthetic": rows}, [])[0][0]["id"]


def test_wiki_passages_skip_references_and_short_paragraphs():
    long = " ".join(["palabra"] * 130) + "."
    text = f"Corto.\n{long}\n== Historia ==\n{long}\n== Referencias ==\n{long}"
    assert wiki.passages(text) == [long, long]


def test_judge_needs_both_orders_to_agree():
    assert [judge.combine(*p) for p in [("B", "A"), ("A", "B"), ("A", "A"), ("B", "empate")]] == [1.0, 0.0, 0.5, 0.5]
    assert judge.combine("invalid", "A") is None


def test_label_points_follow_the_hidden_side():
    assert label.points("left", True) == label.points("right", False) == 1.0
    assert label.points("left", False) == 0.0
    assert label.points("tie", True) == 0.5


def test_kappa():
    assert report.kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1
    assert report.kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0


def runs(tuned_score):
    def one(score):
        answers = [{"id": str(i), "task": "plan", "answer": "a b", "checks": {"finished": True}} for i in range(120)]
        cases = {str(i): float(i < score) for i in range(100)}
        return {
            "evalset_sha256": "x", "revision": "r", "settings": {}, "answers": answers,
            "benchmarks": {"b": {"metric": "acc", "cases": cases}},
        }  # fmt: skip

    return one(60), one(tuned_score)


def votes(wins, n):
    return [{"id": str(i), "tuned": float(i < wins)} for i in range(n)]


def test_verdict_follows_the_fixed_rules():
    base, same = runs(60)
    _, worse = runs(50)
    assert report.build(base, same, votes(90, 120), [])["verdict"].startswith("pending")
    assert report.build(base, same, votes(90, 120), votes(90, 100))["verdict"] == "better"
    assert "benchmark" in report.build(base, worse, votes(90, 120), votes(90, 100))["verdict"]
    assert "benchmark" in report.build(base, worse, [], [])["verdict"]
    assert "preference" in report.build(base, same, votes(52, 120), votes(52, 100))["verdict"]
    mixed = [{"id": str(i), "tuned": float(i % 2)} for i in range(120)]
    uncalibrated = report.build(base, same, mixed, votes(90, 100))
    assert uncalibrated["decided_by"] == "human" and not uncalibrated["judge_calibrated"]
    assert "kappa" in report.table(uncalibrated)


def test_runs_with_other_settings_are_refused():
    base, tuned = runs(60)
    with pytest.raises(SystemExit):
        report.build(base, tuned | {"settings": {"batch": 1}}, [], [])


def test_a_small_noisy_drop_does_not_decide():
    base, _ = runs(60)
    _, noisy = runs(60)
    cases = noisy["benchmarks"]["b"]["cases"]
    cases |= {str(i): 0.0 for i in range(8)} | {str(i): 1.0 for i in range(60, 65)}
    built = report.build(base, noisy, votes(90, 120), votes(90, 100))
    assert built["benchmarks"]["b"]["change"] == pytest.approx(-0.03)
    assert built["verdict"] == "better"
