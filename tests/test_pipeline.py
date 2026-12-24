"""The whole chain with a tiny random model and a fake Ollama: it proves the parts fit, not that the model is good."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from aula import card, common, dataset, evalset, evaluate, export, judge, report, synthetic, train

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
TEXT = (
    "El agua cambia de estado con el calor del sol y vuelve a la tierra en forma de lluvia sobre los ríos número {}. "
)


class FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body.get("messages", [{}])[-1].get("content", "")
        if "format" in body:
            text = json.dumps({"motivo": "x", "mejor": "B"})
        else:
            text = f"Esta es una respuesta de estudio para la clase sobre lo que pide el texto. {prompt[:400]}"
        data = json.dumps({"message": {"content": text}, "done_reason": "stop"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def world(tmp_path, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    artifacts = tmp_path / "artifacts"
    (tmp_path / "data").mkdir()
    for path in (common.ROOT / "data").glob("*.json"):
        (tmp_path / "data" / path.name).write_text(path.read_text("utf-8"), "utf-8")
    for module in (common, dataset, evalset, evaluate, judge, report, synthetic, train, card, export):
        monkeypatch.setattr(module, "ARTIFACTS", artifacts)
        if hasattr(module, "ROOT"):
            monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(evalset, "PATH", artifacts / "evalset.jsonl")
    monkeypatch.setattr(synthetic, "PATH", artifacts / "synthetic.jsonl")
    monkeypatch.setitem(common.CONFIG, "ollama_url", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setitem(common.CONFIG["data"], "synthetic_max", 60)
    monkeypatch.setitem(common.CONFIG["train"], "max_length", 256)
    monkeypatch.setitem(common.CONFIG["eval"], "max_new_tokens", 4)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.chdir(tmp_path)

    rows = []
    for split, count in (("eval", 30), ("train", 40)):
        for i in range(count):
            passage = " ".join(TEXT.format(f"{split}{i} parte{j}") for j in range(6))
            rows.append(
                {
                    "split": split,
                    "title": f"{split} {i}",
                    "url": "u",
                    "license": "l",
                    "passages": [passage, passage + " fin."],
                }
            )
    common.write_rows(artifacts / "passages.jsonl", rows)

    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    raw.train_from_iterator(
        [r["passages"][0] for r in rows],
        trainers.BpeTrainer(
            vocab_size=600, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tokenizer.chat_template = TEMPLATE
    model = tmp_path / "model"
    tokenizer.save_pretrained(model)
    config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, eos_token_id=2, bos_token_id=0, tie_word_embeddings=True,
    )  # fmt: skip
    Qwen2ForCausalLM(config).save_pretrained(model)
    yield tmp_path, artifacts, str(model)
    server.shutdown()


def test_from_passages_to_model_card(world, monkeypatch):
    root, artifacts, model = world
    evalset.main()
    cases = common.read_rows(artifacts / "evalset.jsonl")
    assert len(cases) == 150 and len({c["id"] for c in cases}) == 150
    for part in ("0/2", "1/2"):
        monkeypatch.setattr("sys.argv", ["x", "--shard", part])
        synthetic.main()
    count = len(common.read_rows(artifacts / "synthetic.jsonl"))
    monkeypatch.setattr("sys.argv", ["x"])
    synthetic.main()
    assert count == len(common.read_rows(artifacts / "synthetic.jsonl")) == 60

    train_rows, validation, info = dataset.build({"synthetic": synthetic_rows(artifacts)}, [c["prompt"] for c in cases])
    common.write_rows(artifacts / "train.jsonl", train_rows)
    common.write_rows(artifacts / "validation.jsonl", validation)
    common.write_json(artifacts / "dataset.json", info)
    with pytest.raises(SystemExit):
        (artifacts / "evalset.jsonl").write_text("changed", "utf-8")
        evalset.main()
    common.write_rows(artifacts / "evalset.jsonl", cases)

    monkeypatch.setitem(common.CONFIG["train"], "epochs", 1)
    assert train.train("main", model, None, batch=2, steps=3, hours=0) is None
    assert not (root / "runs" / "main" / "summary.json").exists()
    summary = train.train("main", model, None, batch=2, steps=3)
    assert summary["resumed"]
    assert summary["eval_loss_by_epoch"] and (root / "runs" / "main" / "adapter" / "adapter_config.json").exists()

    runs = {}
    for name in ("base", "main"):
        net, tokenizer = evaluate.load(model, None, None if name == "base" else str(root / "runs" / "main" / "adapter"))
        answers = evaluate.generate(net, tokenizer, [c["prompt"] for c in cases], 25)
        runs[name] = {
            "evalset_sha256": "x", "revision": "r", "settings": {},
            "benchmarks": {"fake": {"metric": "acc", "cases": {"1": 1.0, "2": 0.0}}},
            "answers": [
                {"id": c["id"], "task": c["task"], "answer": a, "checks": evaluate.check(c, a, end)}
                for c, (a, end) in zip(cases, answers, strict=True)
            ],
        }  # fmt: skip
        common.write_json(artifacts / "eval" / f"{name}.json", runs[name])

    monkeypatch.setattr("sys.argv", ["x"])
    judge.main()
    votes = common.read_rows(artifacts / "eval" / "judge-main.jsonl")
    # This judge always answers "B": the two orders contradict each other and nobody wins.
    assert len(votes) == 150 and {v["tuned"] for v in votes} == {0.5}
    report.main()
    with pytest.raises(SystemExit):
        card.main()
    common.write_rows(artifacts / "eval" / "human-main.jsonl", [{"id": c["id"], "tuned": 0.5} for c in cases[:100]])
    report.main()
    text = card.card("main", "me/model")
    assert "not better" in text and "invents facts" in text


def synthetic_rows(artifacts):
    rows = common.read_rows(artifacts / "synthetic.jsonl")
    keys = ("prompt", "answer", "group", "url", "license", "task")
    return [{k: r[k] for k in keys} | {"source": "synthetic"} for r in rows]


def test_parts_are_joined_only_when_complete_and_alike(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "ARTIFACTS", tmp_path)
    common.write_rows(tmp_path / "evalset.jsonl", [{"id": str(i)} for i in range(4)])
    info = {"model": "base", "base_model": "m", "revision": "r", "evalset_sha256": "x", "settings": {"batch": 8}}

    def write(name, answers=(), more=None, **found):
        found = {task: {"metric": "acc", "cases": {f"{task}/{i}": 1.0 for i in ids}} for task, ids in found.items()}
        part = info | {"answers": [{"id": str(i)} for i in answers], "benchmarks": found} | (more or {})
        common.write_json(tmp_path / "eval" / "parts" / f"base-{name}.json", part)

    write("private-0", [0, 2])
    write("mmlu", global_mmlu_es=range(400))
    write("belebele-0", belebele_spa_Latn=range(0, 900, 2))
    write("belebele-1", belebele_spa_Latn=range(1, 900, 2))
    write("ifeval", ifeval_es=range(541))
    with pytest.raises(SystemExit, match="2 answers"):
        evaluate.merge("base")
    write("private-1", [1, 3])
    joined = evaluate.merge("base")
    assert [a["id"] for a in joined["answers"]] == ["0", "1", "2", "3"]
    assert len(joined["benchmarks"]["belebele_spa_Latn"]["cases"]) == 900
    write("private-1", [1, 3], {"settings": {"batch": 1}})
    with pytest.raises(SystemExit, match="same way"):
        evaluate.merge("base")
