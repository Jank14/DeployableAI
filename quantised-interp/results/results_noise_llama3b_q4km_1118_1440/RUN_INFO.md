# results_noise_llama3b_q4km_1118_1440

- kind: full run
- model size (from the log): Llama-3.2-3B
- status: finished

## Settings

- started: `2026-11-18 14:40`
- MODEL_ID: `meta-llama/Llama-3.2-3B-Instruct`
- GGUF_REPO: `bartowski/Llama-3.2-3B-Instruct-GGUF`
- GGUF_FILE: `Llama-3.2-3B-Instruct-Q4_K_M.gguf`
- N_NOISE_SEEDS: `50`
- RUN_ABLATION: `0`
- RUN_DIAL: `0`
- RUN_JLENS: `0`
- RUN_NOISE: `1`
- RUN_SWEEP: `0`
- SYSTEM_PROMPT: `none`
- source: `config.json saved by the run`

## Key lines from log.txt

```
units aligned: norms folded into the next weights; median |s-1| of the up/down rescaling per layer: 0.001 (about 0 = file was not rescaled)
REPRODUCTION vs her stored full-model scores: n=832 | Spearman 0.960 | same preferred answer 91.5% | median |diff| 0.757 nats
confident in BOTH models: 365 of 600
real file extra sway +1.72 vs random error of the same size: mean -0.08, range [-1.76, +2.34]
```

## Files

- chance_level_random_error.csv (4 KB)
- config.json (335 B)
- error_svd.csv (6 KB)
- error_table.csv (24 KB)
- error_table_aligned.csv (24 KB)
- error_write_ratio.csv (2 KB)
- fig_01.png (60 KB)
- fig_02.png (43 KB)
- log.txt (32 KB)
- pressure_dirs.pt (350 KB)
- reproduction_vs_her_scores.csv (31 KB)

Full folder (incl. .pt files): Hugging Face `jank14/quantised-interp-causal` -> `causal_runs/results_noise_llama3b_q4km_1118_1440/`
