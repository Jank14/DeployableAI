# results_noise_E3_1118_0755

- kind: full run
- model size (from the log): Qwen2.5-1.5B
- status: finished

## Settings

- started: `2026-11-18 07:55`
- MODEL_ID: `Qwen/Qwen2.5-1.5B-Instruct`
- GGUF_REPO: `Qwen/Qwen2.5-1.5B-Instruct-GGUF`
- GGUF_FILE: `qwen2.5-1.5b-instruct-q2_k.gguf`
- DTYPE: `fp32`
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
units aligned: norms folded into the next weights; median |s-1| of the up/down rescaling per layer: 0.362 (about 0 = file was not rescaled)
REPRODUCTION vs her stored full-model scores: n=2400 | Spearman 0.990 | same preferred answer 96.8% | median |diff| 0.773 nats
confident in BOTH models: 269 of 600
real file extra sway -7.11 vs random error of the same size: mean -12.59, range [-12.97, -12.01]
```

## Files

- chance_level_random_error.csv (4 KB)
- config.json (340 B)
- error_svd.csv (6 KB)
- error_table.csv (30 KB)
- error_table_aligned.csv (29 KB)
- error_write_ratio.csv (2 KB)
- fig_01.png (63 KB)
- fig_02.png (44 KB)
- log.txt (23 KB)
- pressure_dirs.pt (176 KB)
- reproduction_vs_her_scores.csv (88 KB)

Full folder (incl. big files): Hugging Face `jank14/quantised-interp-causal` -> `causal_runs/results_noise_E3_1118_0755/`
