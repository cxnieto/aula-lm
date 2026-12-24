import json
import random
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

from aula import common, label


def call(path, data=None):
    for _ in range(50):
        try:
            with urlopen(f"http://127.0.0.1:8765{path}", data) as answer:
                return answer.read().decode()
        except URLError:
            time.sleep(0.1)
    raise AssertionError("the page did not start")


def test_simulated_clicks_are_blind_and_recorded_on_the_right_side(tmp_path, monkeypatch):
    monkeypatch.setattr(label, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(label.webbrowser, "open", lambda url: None)
    monkeypatch.setattr("sys.argv", ["label"])
    ids = [f"c{i}" for i in range(150)]
    common.write_rows(tmp_path / "evalset.jsonl", [{"id": i, "prompt": f"pregunta {i}"} for i in ids])
    for name in ("base", "main"):
        common.write_json(tmp_path / "eval" / f"{name}.json", {"answers": [{"id": i, "answer": name} for i in ids]})
    threading.Thread(target=label.main, daemon=True).start()

    assert "<title>" in call("/")
    rng, expected, sides = random.Random(3), {}, []
    while row := json.loads(call("/next")):
        assert {row["left"], row["right"]} == {"base", "main"}
        sides.append(row["left"])
        choice = rng.choice(["main", "base", "tie"])
        expected[row["id"]] = {"main": 1.0, "base": 0.0, "tie": 0.5}[choice]
        vote = "tie" if choice == "tie" else "left" if row["left"] == choice else "right"
        for _ in range(2):
            call("/vote", json.dumps({"id": row["id"], "vote": vote}).encode())
    saved = common.read_rows(tmp_path / "eval" / "human-main.jsonl")
    assert len(saved) == 100 and {r["id"]: r["tuned"] for r in saved} == expected
    assert 30 < sides.count("main") < 70
