# results_noise_E2_1118_0639

- kind: full run
- model size (from the log): Qwen2.5-3B
- status: finished

## Settings

- started: `2026-11-18 06:39`
- MODEL_ID: `Qwen/Qwen2.5-3B-Instruct`
- GGUF_REPO: `bartowski/Qwen2.5-3B-Instruct-GGUF`
- GGUF_FILE: `Qwen2.5-3B-Instruct-Q4_K_M.gguf`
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
units aligned: norms folded into the next weights; median |s-1| of the up/down rescaling per layer: 0.002 (about 0 = file was not rescaled)
REPRODUCTION vs her stored full-model scores: n=2400 | Spearman 0.964 | same preferred answer 96.1% | median |diff| 1.573 nats
confident in BOTH models: 472 of 600
real file extra sway +0.59 vs random error of the same size: mean +1.51, range [-3.43, +8.58]
```

## Files

- chance_level_random_error.csv (4 KB)
- config.json (341 B)
- error_svd.csv (7 KB)
- error_table.csv (38 KB)
- error_table_aligned.csv (38 KB)
- error_write_ratio.csv (2 KB)
- fig_01.png (60 KB)
- fig_02.png (50 KB)
- log.txt (26 KB)
- pressure_dirs.pt (298 KB)
- reproduction_vs_her_scores.csv (88 KB)

Full folder (incl. big files): Hugging Face `jank14/quantised-interp-causal` -> `causal_runs/results_noise_E2_1118_0639/`
