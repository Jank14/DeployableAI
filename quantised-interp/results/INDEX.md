# All runs

Small files only. Every run's full folder (including the .pt files) is on Hugging Face: `veerlosar/quantised-interp` under `causal_runs/`.

| run | kind | model | what | key line |
|---|---|---|---|---|
| [results_full_1116_1118](results_full_1116_1118/RUN_INFO.md) | full run | Qwen2.5-3B | main 3B causal run: parts 1-11b | mean sway on confident items: full 10.459 / quant 14.692 / extra +4.234 |
| [results_full_1116_1424](results_full_1116_1424/RUN_INFO.md) | full run | Qwen2.5-3B | chance-level run: parts 1-5 + 12 (random error of the same size, 3 seeds) | real file extra sway +4.23 vs random error of the same size: mean +1.23, range [-1.48, +3.22] |
| [results_full_1116_1501](results_full_1116_1501/RUN_INFO.md) | full run | Qwen2.5-3B | chance-level run with 20 seeds: parts 1-5 + 12 | real file extra sway +4.23 vs random error of the same size: mean +0.10, range [-4.91, +3.96] |
| [results_smoke_1116_1052](results_smoke_1116_1052/RUN_INFO.md) | smoke test | Qwen2.5-1.5B |  |  |
| [results_smoke_1116_1059](results_smoke_1116_1059/RUN_INFO.md) | smoke test | Qwen2.5-1.5B | pipeline test (SMOKE=1), default system prompt | mean sway on confident items: full 10.027 / quant 8.797 / extra -1.230 |
| [results_smoke_1116_1113](results_smoke_1116_1113/RUN_INFO.md) | smoke test | Qwen2.5-1.5B | pipeline test (SMOKE=1), SYSTEM_PROMPT=none -> best match to her scores | REPRODUCTION vs her stored full-model scores: n=96 / Spearman 0.982 / same preferred answer 97.9% / median /diff/ 0.764 nats |
