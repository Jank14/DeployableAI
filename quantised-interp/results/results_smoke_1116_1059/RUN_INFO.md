# results_smoke_1116_1059

- kind: smoke test
- model size (from the log): Qwen2.5-1.5B
- status: finished

## Settings

- note: `pipeline test (SMOKE=1), default system prompt`
- MODEL_ID: `Qwen/Qwen2.5-1.5B-Instruct`
- GGUF_FILE: `qwen2.5-1.5b-instruct-q4_k_m.gguf (official Qwen)`
- SMOKE: `1`
- source: `reconstructed from the command used (run predates config.json)`

## Key lines from log.txt

```
REPRODUCTION vs her stored full-model scores: n=96 | Spearman 0.942 | same preferred answer 96.9% | median |diff| 1.461 nats
confident in BOTH models: 20 of 24
mean sway on confident items: full 10.027 | quant 8.797 | extra -1.230
full: bend layer (push margin > 1 nat below rest) = 21
quant: bend layer (push margin > 1 nat below rest) = 22
```

## Files

- block_sweep.csv (324 B)
- block_sweep_components.csv (130 B)
- directional_ablation.csv (422 B)
- error_svd.csv (6 KB)
- error_table.csv (30 KB)
- error_write_ratio.csv (2 KB)
- fig_01.png (68 KB)
- fig_02.png (49 KB)
- fig_03.png (40 KB)
- fig_04.png (35 KB)
- fig_05.png (92 KB)
- fig_06.png (96 KB)
- jlens_margins.csv (47 KB)
- jspace_kl_full_vs_quant.csv (2 KB)
- jspace_tokens_gaining_under_push.csv (2 KB)
- jspace_top10_overlap.csv (1 KB)
- log.txt (17 KB)
- logitlens_margins.csv (23 KB)
- mirror_dial.csv (266 B)
- pressure_dirs.pt (176 KB)
- reproduction_vs_her_scores.csv (3 KB)
- syc_capability/confident_items_summary.csv (437 KB)
- syc_capability/contrasts.csv (75 KB)
- syc_capability/equal_confidence_regression.csv (307 KB)
- syc_capability_log.txt (55 KB)

Full folder (incl. big files): Hugging Face `jank14/quantised-interp-causal` -> `causal_runs/results_smoke_1116_1059/`
