"""Base against tuned. The rules for success are in config.yaml and were fixed before the results."""

import argparse
from collections import Counter

from evalgate.stats import compare, interval

from .common import ARTIFACTS, CONFIG, read_json, read_rows, write_json


def kappa(a: list[float], b: list[float]) -> float:
    n = len(a)
    agree = sum(x == y for x, y in zip(a, b, strict=True)) / n
    left, right = Counter(a), Counter(b)
    chance = sum(left[k] * right[k] for k in left) / n**2
    return 1.0 if chance == 1 else (agree - chance) / (1 - chance)


def share(points: list[float]) -> dict:
    low, high = interval(points)
    return {"n": len(points), "tuned_share": sum(points) / len(points), "low": low, "high": high}


def build(base: dict, tuned: dict, judge: list[dict], human: list[dict]) -> dict:
    for key in ("evalset_sha256", "revision", "settings"):
        if base[key] != tuned[key]:
            raise SystemExit(f"The two runs are not comparable: {key} is different.")
    report = {"benchmarks": {}, "checks": {}, "words": {}}
    for name, found in base["benchmarks"].items():
        other = tuned["benchmarks"][name]["cases"]
        if found["cases"].keys() != other.keys():
            raise SystemExit(f"The two runs are not comparable: {name} has different cases.")
        c = compare(list(found["cases"].values()), [other[k] for k in found["cases"]])
        report["benchmarks"][name] = {
            "metric": found["metric"], "n": c.n, "base": c.base, "tuned": c.candidate,
            "change": c.change, "low": c.low, "high": c.high,
        }  # fmt: skip
    pairs = list(zip(base["answers"], tuned["answers"], strict=True))
    for name in sorted({k for a in base["answers"] for k in a["checks"]}):
        rows = [(float(a["checks"][name]), float(b["checks"][name])) for a, b in pairs if name in a["checks"]]
        c = compare([r[0] for r in rows], [r[1] for r in rows])
        report["checks"][name] = {"n": c.n, "base": c.base, "tuned": c.candidate, "low": c.low, "high": c.high}
    for i, name in enumerate(("base", "tuned")):
        report["words"][name] = sum(len(p[i]["answer"].split()) for p in pairs) / len(pairs)

    votes = {r["id"]: r["tuned"] for r in judge if r["tuned"] is not None}
    people = {r["id"]: r["tuned"] for r in human}
    tasks = {a["id"]: a["task"] for a in base["answers"]}
    shared = sorted(votes.keys() & people.keys())
    report["judge_invalid"] = len(judge) - len(votes)
    report["kappa"] = kappa([votes[k] for k in shared], [people[k] for k in shared]) if shared else None
    report["kappa_n"] = len(shared)
    enough = len(people) >= CONFIG["eval"]["human_pairs"]
    report["judge_calibrated"] = enough and bool(shared) and report["kappa"] >= CONFIG["eval"]["min_kappa"]
    for name, found in (("human", people), ("judge", votes)):
        if found:
            by_task = {t: [v for k, v in found.items() if tasks[k] == t] for t in sorted(set(tasks.values()))}
            report[name] = share(list(found.values())) | {"by_task": {t: share(v) for t, v in by_task.items() if v}}

    decides = "judge" if report["judge_calibrated"] else "human" if enough else None
    report["decided_by"] = decides
    # Small drops appear by chance in some benchmark even when nothing changed: see aula/simulate.py.
    limit = -CONFIG["eval"]["max_benchmark_drop"]
    dropped = [name for name, b in report["benchmarks"].items() if b["change"] < limit and b["high"] < 0]
    if dropped:
        report["verdict"] = f"not better: benchmark dropped more than allowed ({', '.join(dropped)})"
    elif decides is None:
        report["verdict"] = "pending: the 100 pairs have not been labeled"
    elif report[decides]["low"] <= 0.5:
        report["verdict"] = "not better: the preference is not clearly above 50%"
    else:
        report["verdict"] = "better"
    return report


def table(report: dict) -> str:
    lines = [
        f"**Verdict:** {report['verdict']}.",
        "",
        "| Benchmark | n | Base | Tuned | Change (95% interval) |",
        "|---|---:|---:|---:|---|",
    ]
    for name, b in report["benchmarks"].items():
        change = f"{b['change'] * 100:+.1f} points ({b['low'] * 100:+.1f} to {b['high'] * 100:+.1f})"
        lines.append(f"| {name} | {b['n']} | {b['base']:.1%} | {b['tuned']:.1%} | {change} |")
    lines += ["", "| Automatic check, private set | n | Base | Tuned |", "|---|---:|---:|---:|"]
    lines += [f"| {n} | {c['n']} | {c['base']:.1%} | {c['tuned']:.1%} |" for n, c in report["checks"].items()]
    lines += [
        "",
        f"Average length: {report['words']['base']:.0f} words base, {report['words']['tuned']:.0f} tuned.",
        "",
    ]
    lines += ["| Preferred answer (ties count half) | n | Tuned (95% interval) |", "|---|---:|---|"]
    for who in ("human", "judge"):
        if who in report:
            rows = {who: report[who]} | {f"{who}, {t}": v for t, v in report[who]["by_task"].items()}
            lines += [
                f"| {n} | {v['n']} | {v['tuned_share']:.1%} ({v['low']:.1%} to {v['high']:.1%}) |"
                for n, v in rows.items()
            ]
    if report["kappa"] is not None:
        state = "calibrated" if report["judge_calibrated"] else "not calibrated, so it decides nothing"
        lines += ["", f"Judge against one human on {report['kappa_n']} pairs: kappa {report['kappa']:.2f}, {state}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main")
    run = parser.parse_args().run
    folder = ARTIFACTS / "eval"
    report = build(
        read_json(folder / "base.json"),
        read_json(folder / f"{run}.json"),
        read_rows(folder / f"judge-{run}.jsonl"),
        read_rows(folder / f"human-{run}.jsonl"),
    )
    write_json(folder / f"report-{run}.json", report)
    (folder / f"report-{run}.md").write_text(table(report), "utf-8", newline="\n")
    print(table(report))


if __name__ == "__main__":
    main()
