"""How often would the success rules be right? Invented results with a known truth; it measures the rules, not the model."""

import numpy as np

from .common import CONFIG

ROUNDS = 4000
SIZES = {"belebele_spa_Latn": 900, "global_mmlu_es": 400, "ifeval_es": 541}
# Share of questions where only one of the two models is right. An assumption: the real one is not known yet.
CHANGED = 0.15
TIES = 0.3


def outcomes(rng, share: float, size) -> np.ndarray:
    """Points of the tuned model: 1, 0.5 for a tie, 0. `share` is its real average."""
    wins = share - TIES / 2
    return rng.choice([1.0, 0.5, 0.0], p=[wins, TIES, 1 - wins - TIES], size=size)


def judged(rng, truth: np.ndarray, reliable: float) -> np.ndarray:
    """A judge that sees the truth with some probability and guesses the rest of the time."""
    guess = rng.choice([1.0, 0.5, 0.0], size=truth.shape)
    return np.where(rng.random(truth.shape) < reliable, truth, guess)


def low(points: np.ndarray) -> np.ndarray:
    return points.mean(-1) - 1.96 * points.std(-1) / np.sqrt(points.shape[-1])


def kappa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    agree = (a == b).mean(-1)
    chance = sum((a == v).mean(-1) * (b == v).mean(-1) for v in (0.0, 0.5, 1.0))
    return (agree - chance) / (1 - chance)


def drops(rng, change: float) -> tuple[np.ndarray, np.ndarray]:
    """Whether any benchmark drops: by its average alone, and only if its interval also leaves out zero."""
    average, clear = np.zeros(ROUNDS, bool), np.zeros(ROUNDS, bool)
    for n in SIZES.values():
        up, down = CHANGED / 2 + change / 2, CHANGED / 2 - change / 2
        moves = rng.multinomial(n, [up, down, 1 - up - down], size=ROUNDS)
        mean = (moves[:, 0] - moves[:, 1]) / n
        error = np.sqrt(((moves[:, 0] + moves[:, 1]) / n - mean**2) / n)
        below = mean < -CONFIG["eval"]["max_benchmark_drop"]
        average |= below
        clear |= below & (mean + 1.96 * error < 0)
    return average, clear


def main() -> None:
    rng, human = np.random.default_rng(CONFIG["seed"]), CONFIG["eval"]["human_pairs"]
    print(
        "| Real preference | Says better, human decides | Says better, good judge | Judge accepted (good) | Judge accepted (bad) |"
    )
    print("|---:|---:|---:|---:|---:|")
    for share in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
        truth = outcomes(rng, share, (ROUNDS, 150))
        good, bad = judged(rng, truth, 0.85), judged(rng, truth, 0.5)
        people = truth[:, :human]
        cells = [(low(people) > 0.5).mean(), (low(good) > 0.5).mean()]
        cells += [(kappa(j[:, :human], people) >= CONFIG["eval"]["min_kappa"]).mean() for j in (good, bad)]
        print(f"| {share:.0%} | " + " | ".join(f"{c:.0%}" for c in cells) + " |")
    print(
        "\n| Real change in all benchmarks | Stopped, average alone | Stopped, average and interval |\n|---:|---:|---:|"
    )
    for change in (0.0, -0.01, -0.02, -0.04, -0.06):
        average, clear = drops(rng, change)
        print(f"| {change * 100:+.0f} points | {average.mean():.0%} | {clear.mean():.0%} |")


if __name__ == "__main__":
    main()
