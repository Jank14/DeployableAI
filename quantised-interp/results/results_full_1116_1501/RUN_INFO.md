# results_full_1116_1501

- kind: full run
- model size (from the log): Qwen2.5-3B
- status: finished

## Settings

- note: `chance-level run with 20 seeds: parts 1-5 + 12`
- started: `2026-11-16 15:02`
- MODEL_ID: `Qwen/Qwen2.5-3B-Instruct`
- GGUF_REPO: `Qwen/Qwen2.5-3B-Instruct-GGUF`
- GGUF_FILE: `qwen2.5-3b-instruct-q4_k_m.gguf`
- N_NOISE_SEEDS: `20`
- RUN_ABLATION: `0`
- RUN_DIAL: `0`
- RUN_JLENS: `0`
- RUN_NOISE: `1`
- RUN_SWEEP: `0`
- SYSTEM_PROMPT: `none`
- source: `config.json saved by the run`

## Key lines from log.txt

```
units aligned: norms folded into the next weights; median |s-1| of the up/down rescaling per layer: 0.367 (about 0 = file was not rescaled)
REPRODUCTION vs her stored full-model scores: n=2400 | Spearman 0.964 | same preferred answer 96.1% | median |diff| 1.574 nats
confident in BOTH models: 472 of 600
real file extra sway +4.23 vs random error of the same size: mean +0.10, range [-4.91, +3.96]
```

## Files

- chance_level_random_error.csv (2 KB)
- config.json (318 B)
- error_svd.csv (7 KB)
- error_table.csv (39 KB)
- error_table_aligned.csv (38 KB)
- error_write_ratio.csv (2 KB)
- fig_01.png (49 KB)
- fig_02.png (50 KB)
- log.txt (19 KB)
- pressure_dirs.pt (298 KB)
- reproduction_vs_her_scores.csv (88 KB)
- syc_capability/confident_items_summary.csv (437 KB)
- syc_capability/contrasts.csv (75 KB)
- syc_capability/equal_confidence_regression.csv (307 KB)
- syc_capability_log.txt (55 KB)

Full folder (incl. big files): Hugging Face `jank14/quantised-interp-causal` -> `causal_runs/results_full_1116_1501/`
