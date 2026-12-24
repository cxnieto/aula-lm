# aula-lm

Fine-tunes Qwen2.5 1.5B with LoRA to help students in Spanish: explain a topic, summarize class notes and write study plans. It runs on one laptop GPU, and it measures whether the result is really better than the original model.

> **Status:** the pipeline works with the real weights from the first download to Ollama and bare-llm, but only with four training steps. The model is not trained yet, so there are no quality results to show.

## What it does

```mermaid
flowchart LR
    wiki[Wikipedia passages] --> evalset[Private test set<br/>frozen first]
    wiki --> teacher[Local model writes answers]
    aya[Aya + OASST2] --> clean[Filter, deduplicate,<br/>remove leaks]
    teacher --> clean --> train[LoRA] --> compare
    evalset --> compare[Base against tuned] --> card[Model card]
    train --> gguf[GGUF] --> served[Ollama and bare-llm]
```

- **The test set comes first.** 150 cases are frozen with a hash before any training data exists. Whole Wikipedia articles belong to one side or the other.
- **Every training row keeps its source and license.** Rows with emails, phones, ID or card numbers are dropped, and so are rows that share eight words in a row with an evaluation text.
- **Same evaluation for both models.** The report refuses to compare runs with different cases, settings or model revision.
- **The judge has to earn it.** A local model of another family compares answers in both orders. It only decides if it agrees with 100 blind human labels (kappa of 0.6 or more). Otherwise the human labels decide.
- **The rules for "better" were written before the results**, in [`config.yaml`](config.yaml).

## Run it

Needs Windows 11, an NVIDIA GPU, Python 3.12, Git and Ollama.

```powershell
.\setup.ps1
.\run.ps1
.\.venv\Scripts\python -m aula.label
.\run.ps1
```

`run.ps1` skips what is already done, so it can be stopped at any point. `aula.label` opens a page where you compare 100 pairs of answers with the keys 1, 2 and 3, without knowing which model wrote them.

Experiments are tracked in MLflow: `.\.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db`.

To check the result in [bare-llm](https://github.com/cxnieto/bare-llm), add `-BareLlm path\to\bare-llm.exe`.

## Would the rules be right?

`python -m aula.simulate` tests the rules with invented results whose truth is known. It says nothing about the model.

| Real preference for the tuned model | Times the 100 labels say "better" |
|---:|---:|
| 50% (equal) | 2% |
| 55% | 22% |
| 60% | 69% |
| 65% | 96% |

So a small improvement will usually be missed, and a false "better" is rare. The simulation also changed one rule before any training. Stopping when a benchmark fell 2 points on average rejected a model that had not changed 28% of the time. Now the interval must leave out zero too, and that happens 7% of the time. The price: a real drop of 2 points in every benchmark goes unnoticed 41% of the time.

It assumes 30% of ties and that the models differ in 15% of the benchmark questions.

## Without a GPU

The `train` workflow runs the experiment on GitHub Actions with [`cloud.yaml`](cloud.yaml): fewer rows and one epoch, everything else the same. Training takes about 11 seconds per example there. The machine stops before its time limit and the next one continues from the checkpoint. The results go to the `results` branch.

## Data

| Source | License | Use |
|---|---|---|
| [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset), Spanish | Apache 2.0 | Questions and answers written by people |
| [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2), Spanish | Apache 2.0 | The best rated answer to each question |
| Spanish Wikipedia | CC BY-SA, checked when downloading | Passages to explain and summarize |
| qwen2.5 7B, through Ollama | Apache 2.0 | Writes the synthetic answers |
| `data/handwritten.jsonl` | CC BY-SA 4.0 | Your own examples: `{"prompt": "...", "answer": "..."}` |

Belebele, Global-MMLU-Lite and IFEval_es are used only to evaluate.

## Limitations

- LoRA on a model this small changes how it answers more than what it knows. It will not become a reliable source about Panama.
- The synthetic answers come from the same family as the base model, so they can repeat its mistakes. The checks catch wrong numbers, missing days and broken limits, not every false sentence.
- Personal data is found with patterns, which can miss things.
- The private set was written with help from an AI assistant, and a single person labels the pairs.
- A 95% interval on 100 pairs is wide: a small improvement can end up as "not better".

## Development

```powershell
.\.venv\Scripts\python -m pip install pytest ruff
.\.venv\Scripts\python -m pytest
```

The tests run the whole chain with a tiny random model and a fake Ollama. They prove that the parts fit, not that the model is good.

## License

MIT for the code. Models and data keep their own licenses.
