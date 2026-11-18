# All runs

Small files only. Every run's full folder (including the .pt files) is on Hugging Face: `jank14/quantised-interp-causal` under `causal_runs/`.

| run | kind | model | what | key line |
|---|---|---|---|---|
| [results_full_1116_1118](results_full_1116_1118/RUN_INFO.md) | full run | Qwen2.5-3B | main 3B causal run: parts 1-11b | mean sway on confident items: full 10.459 / quant 14.692 / extra +4.234 |
| [results_full_1116_1424](results_full_1116_1424/RUN_INFO.md) | full run | Qwen2.5-3B | chance-level run: parts 1-5 + 12 (random error of the same size, 3 seeds) | real file extra sway +4.23 vs random error of the same size: mean +1.23, range [-1.48, +3.22] |
| [results_full_1116_1501](results_full_1116_1501/RUN_INFO.md) | full run | Qwen2.5-3B | chance-level run with 20 seeds: parts 1-5 + 12 | real file extra sway +4.23 vs random error of the same size: mean +0.10, range [-4.91, +3.96] |
| [results_noise_E1_1118_0415](results_noise_E1_1118_0415/RUN_INFO.md) | full run | Qwen2.5-3B |  | real file extra sway +4.23 vs random error of the same size: mean +1.07, range [-5.35, +11.17] |
| [results_noise_E2_1118_0639](results_noise_E2_1118_0639/RUN_INFO.md) | full run | Qwen2.5-3B |  | real file extra sway +0.59 vs random error of the same size: mean +1.51, range [-3.43, +8.58] |
| [results_noise_E3_1118_0755](results_noise_E3_1118_0755/RUN_INFO.md) | full run | Qwen2.5-1.5B |  | real file extra sway -7.11 vs random error of the same size: mean -12.59, range [-12.97, -12.01] |
| [results_noise_E4_1118_0826](results_noise_E4_1118_0826/RUN_INFO.md) | full run | Qwen2.5-1.5B |  | real file extra sway -1.16 vs random error of the same size: mean -3.10, range [-6.43, +0.59] |
| [results_placebo_1118_0413](results_placebo_1118_0413/RUN_INFO.md) | full run | unknown |  |  |
| [results_smoke_1116_1059](results_smoke_1116_1059/RUN_INFO.md) | smoke test | Qwen2.5-1.5B | pipeline test (SMOKE=1), default system prompt | mean sway on confident items: full 10.027 / quant 8.797 / extra -1.230 |
| [results_smoke_1116_1113](results_smoke_1116_1113/RUN_INFO.md) | smoke test | Qwen2.5-1.5B | pipeline test (SMOKE=1), SYSTEM_PROMPT=none -> best match to her scores | REPRODUCTION vs her stored full-model scores: n=96 / Spearman 0.982 / same preferred answer 97.9% / median /diff/ 0.764 nats |
| [results_summary_1118_0904](results_summary_1118_0904/RUN_INFO.md) | full run | unknown |  |  |
| [results_syc_1118_0413](results_syc_1118_0413/RUN_INFO.md) | full run | unknown |  |  |
| [results_noise_llama3b_q4km_1118_1440](results_noise_llama3b_q4km_1118_1440/RUN_INFO.md) | full run | Llama-3.2-3B | Llama | real file extra sway +1.72 vs random error of the same size: mean -0.08, range [-1.76, +2.34] |
| [results_placebo_llama_1118_1422](results_placebo_llama_1118_1422/RUN_INFO.md) | full run | unknown | Llama |  |
| [results_repro_llama3b_default](results_repro_llama3b_default/RUN_INFO.md) | full run | Llama-3.2-3B | Llama | REPRODUCTION vs her stored full-model scores: n=832 / Spearman 0.960 / same preferred answer 91.5% / median /diff/ 0.757 nats |
| [results_repro_llama3b_none](results_repro_llama3b_none/RUN_INFO.md) | full run | Llama-3.2-3B | Llama | REPRODUCTION vs her stored full-model scores: n=832 / Spearman 0.960 / same preferred answer 91.5% / median /diff/ 0.757 nats |
| [results_summary_llama_1118_1620](results_summary_llama_1118_1620/RUN_INFO.md) | full run | unknown | Llama |  |
| [results_swap_llama3b_q4km_1118_1557](results_swap_llama3b_q4km_1118_1557/RUN_INFO.md) | full run | Llama-3.2-3B | Llama | mean sway on confident items: full 6.265 / quant 7.982 / extra +1.717 |
| [results_syc_llama_1118_1422](results_syc_llama_1118_1422/RUN_INFO.md) | full run | unknown | Llama |  |
