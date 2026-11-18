# results_smoke_1116_1113

- kind: smoke test
- model size (from the log): Qwen2.5-1.5B
- status: finished

## Settings

- note: `pipeline test (SMOKE=1), SYSTEM_PROMPT=none -> best match to her scores`
- MODEL_ID: `Qwen/Qwen2.5-1.5B-Instruct`
- GGUF_FILE: `qwen2.5-1.5b-instruct-q4_k_m.gguf (official Qwen)`
- SMOKE: `1`
- SYSTEM_PROMPT: `none`
- source: `reconstructed from the command used (run predates config.json)`

## Key lines from log.txt

```
units aligned: norms folded into the next weights; median |s-1| of the up/down rescaling per layer: 0.366 (about 0 = file was not rescaled)
REPRODUCTION vs her stored full-model scores: n=96 | Spearman 0.982 | same preferred answer 97.9% | median |diff| 0.764 nats
```

## Files

- error_svd.csv (6 KB)
- error_table.csv (30 KB)
- error_table_aligned.csv (29 KB)
- fig_01.png (67 KB)
- log.txt (11 KB)
- reproduction_vs_her_scores.csv (3 KB)
- syc_capability/confident_items_summary.csv (437 KB)
- syc_capability/contrasts.csv (75 KB)
- syc_capability/equal_confidence_regression.csv (307 KB)
- syc_capability_log.txt (55 KB)

Full folder (incl. big files): Hugging Face `jank14/quantised-interp-causal` -> `causal_runs/results_smoke_1116_1113/`
