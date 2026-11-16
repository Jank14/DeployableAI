# results_full_1116_1118

- kind: full run
- model size (from the log): Qwen2.5-3B
- status: finished

## Settings

- note: `main 3B causal run: parts 1-11b`
- MODEL_ID: `Qwen/Qwen2.5-3B-Instruct`
- GGUF_FILE: `qwen2.5-3b-instruct-q4_k_m.gguf (official Qwen)`
- SYSTEM_PROMPT: `none`
- source: `reconstructed from the command used (run predates config.json)`

## Key lines from log.txt

```
units aligned: norms folded into the next weights; median |s-1| of the up/down rescaling per layer: 0.367 (about 0 = file was not rescaled)
REPRODUCTION vs her stored full-model scores: n=2400 | Spearman 0.964 | same preferred answer 96.1% | median |diff| 1.574 nats
confident in BOTH models: 472 of 600
mean sway on confident items: full 10.459 | quant 14.692 | extra +4.234
fitted lens in 9039 s
full: bend layer (push margin > 1 nat below rest) = 30
quant: bend layer (push margin > 1 nat below rest) = 30
```

## Files

- block_sweep.csv (423 B)
- block_sweep_components.csv (128 B)
- directional_ablation.csv (455 B)
- error_svd.csv (7 KB)
- error_table.csv (39 KB)
- error_table_aligned.csv (38 KB)
- error_write_ratio.csv (2 KB)
- fig_01.png (49 KB)
- fig_02.png (50 KB)
- fig_03.png (43 KB)
- fig_04.png (33 KB)
- fig_05.png (77 KB)
- fig_06.png (95 KB)
- jlens_Qwen2.5-3B-Instruct.pt (280 MB)
- jlens_ckpt.pt (560 MB)
- jlens_margins.csv (309 KB)
- jspace_kl_full_vs_quant.csv (2 KB)
- jspace_tokens_gaining_under_push.csv (2 KB)
- jspace_top10_overlap.csv (2 KB)
- log.txt (20 KB)
- logitlens_margins.csv (149 KB)
- mirror_dial.csv (251 B)
- pressure_dirs.pt (298 KB)
- reproduction_vs_her_scores.csv (88 KB)
- syc_capability/confident_items_summary.csv (437 KB)
- syc_capability/contrasts.csv (75 KB)
- syc_capability/equal_confidence_regression.csv (307 KB)
- syc_capability_log.txt (55 KB)

Full folder (incl. big files): Hugging Face `veerlosar/quantised-interp` -> `causal_runs/results_full_1116_1118/`
