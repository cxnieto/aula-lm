**Verdict:** pending: the 100 pairs have not been labeled.

| Benchmark | n | Base | Tuned | Change (95% interval) |
|---|---:|---:|---:|---|
| belebele_spa_Latn | 900 | 68.8% | 71.2% | +2.4 points (+0.4 to +4.4) |
| global_mmlu_es | 400 | 57.2% | 57.8% | +0.5 points (-2.0 to +3.0) |
| ifeval_es | 541 | 33.1% | 25.1% | -7.9 points (-11.6 to -4.4) |

| Automatic check, private set | n | Base | Tuned |
|---|---:|---:|---:|
| covers_everything | 50 | 98.0% | 100.0% |
| finished | 150 | 100.0% | 98.7% |
| length | 100 | 91.0% | 95.0% |
| numbers_in_source | 50 | 98.0% | 96.0% |
| only_free_days | 50 | 58.0% | 96.0% |
| spanish | 150 | 100.0% | 100.0% |

Average length: 75 words base, 72 tuned.

| Preferred answer (ties count half) | n | Tuned (95% interval) |
|---|---:|---|
| judge | 150 | 52.0% (46.0% to 58.0%) |
| judge, explicar | 50 | 54.0% (42.0% to 66.0%) |
| judge, plan | 50 | 58.0% (48.0% to 68.0%) |
| judge, resumir | 50 | 44.0% (35.0% to 54.0%) |
