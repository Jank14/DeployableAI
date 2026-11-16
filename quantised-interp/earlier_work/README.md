# Earlier work (pilot rounds, 10–13 Nov 2026)

Notebooks, reports and result folders shared in the project chat before the causal runs. Descriptions are the files' own titles; see `../MANIFEST.md` for the original file names.

## Notebooks (`notebooks/`)

| notebook | what it is (from its title cell) |
|---|---|
| R1a_full_fp32.ipynb | full model in fp32 (batch 8), every dataset kind |
| R1b_fp32_vs_bf16.ipynb | full model in fp32 (batch 1) vs the round-1 full model in bf16 |
| R3_kl_analysis.ipynb | KL divergence of every variant against the full model in fp32 |
| R3_token_acts_analysis.ipynb | token level: does a variant shift the same tokens across all items? (fingerprint test) |
| R7_weight_noise.ipynb | the full model with random weight noise the size of int8 / int4 rounding |
| R8_matrix_swap.ipynb | is it the shared embedding/output matrix? swapping it between the full model and the GGUFs |
| flips_report_exact_code.ipynb | flips report (item-level analysis): the exact code, executed |
| outward_flips_analysis.ipynb | which items the full model is unsure about, and which ones flip under quantisation |
| pressure_pilot_exact_code.ipynb | pressure pilot: the exact code |

## Reports (`reports/`)

| report | title (first page) |
|---|---|
| quantisation_item_level_report.pdf | Quantisation pilot: which questions flip, and does anything inside predict it? (Qwen2.5-1.5B, bf16 vs 9 variants) |
| pressure_pilot_report.pdf | Pressure pilot: answer scoring and judged generations (bf16, GPTQ Int8/Int4, AWQ Int4) |
| DeployableAI_progress_2026-11-10.pdf | progress summary, 10 Nov 2026 |
| DeployableAI_novelty_check_2026-11-10.pdf | novelty check, 10 Nov 2026 |
| DeployableAI_plan_2026-11-11.pdf | experiment and run plan, 11 Nov 2026 |

## Result folders

- `results_polyrefuse/`: "quantisation vs. linear directions" for PolyRefuse (en / yo / zh): `report.html`, `summary.csv`, directions, drift, error alignment, figures.
- `R3_token_outputs/`: outputs of the R3 token notebook: fingerprint correlations, shared share, top shifted tokens, label bias, top-k concentration.
