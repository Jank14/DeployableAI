# MANIFEST: every file shared in the project chat, and where it went

Built 16 Nov 2026. Runs go to Hugging Face (all files) and GitHub (small files); everything else goes to GitHub under `quantised-interp/`.

## Included (21)

| shared file | goes to | note |
|---|---|---|
| results_full_1116_1501.tar.gz | `uploaded_runs/results_full_1116_1501.tar.gz` | run: chance level with 20 seeds (fallback copy) |
| results_polyrefuse.zip | `earlier_work/results_polyrefuse/ (unzipped)` |  |
| outward_flips_analysis.ipynb | `earlier_work/notebooks/outward_flips_analysis.ipynb` |  |
| results_full_1116_1424.tar.gz | `uploaded_runs/results_full_1116_1424.tar.gz` | run (fallback copy) |
| DeployableAI_progress_2026-11-10.pdf | `earlier_work/reports/DeployableAI_progress_2026-11-10.pdf` |  |
| R1b_fp32_vs_bf16.ipynb | `earlier_work/notebooks/R1b_fp32_vs_bf16.ipynb` |  |
| pressure_pilot_report.pdf | `earlier_work/reports/pressure_pilot_report.pdf` |  |
| R8_matrix_swap.ipynb | `earlier_work/notebooks/R8_matrix_swap.ipynb` |  |
| results_smoke_1116_1113.tar.gz | `uploaded_runs/results_smoke_1116_1113.tar.gz` | run (fallback copy) |
| flips_report_exact_code_executed.ipynb | `earlier_work/notebooks/flips_report_exact_code.ipynb` | executed copy (same code as the other copy, with outputs) |
| results_smoke_1116_1059.tar.gz | `uploaded_runs/results_smoke_1116_1059.tar.gz` | run (fallback copy; unpacked only if the folder is missing) |
| R3_token_acts_analysis_with_take.ipynb | `earlier_work/notebooks/R3_token_acts_analysis.ipynb` | has every cell of the other copy plus a closing commentary cell |
| pressure_pilot_exact_code.ipynb | `earlier_work/notebooks/pressure_pilot_exact_code.ipynb` |  |
| R3_token_act_analysis_outputs.zip | `earlier_work/R3_token_outputs/ (unzipped)` | a zip nested inside held the same 16 files again; dropped |
| DeployableAI_novelty_check_2026-11-10.pdf | `earlier_work/reports/DeployableAI_novelty_check_2026-11-10.pdf` |  |
| R3_kl_analysis__1_.ipynb | `earlier_work/notebooks/R3_kl_analysis.ipynb` | newer copy: has every cell of the other copy plus section 9 |
| quantisation_item_level_report.pdf | `earlier_work/reports/quantisation_item_level_report.pdf` |  |
| DeployableAI_plan_2026-11-11.pdf | `earlier_work/reports/DeployableAI_plan_2026-11-11.pdf` |  |
| results_small.tar.gz | `uploaded_runs/results_full_1116_1118_no_pt.tar.gz` | run results_full_1116_1118 WITHOUT the .pt files (fallback copy; the full folder with the .pt is on Lambda) |
| R7_weight_noise.ipynb | `earlier_work/notebooks/R7_weight_noise.ipynb` |  |
| R1a_full_fp32.ipynb | `earlier_work/notebooks/R1a_full_fp32.ipynb` |  |

## Duplicates, not copied (6)

| shared file | why |
|---|---|
| quantisation_item_level_report_2.pdf | identical to quantisation_item_level_report.pdf |
| summary.csv | identical to results_polyrefuse/summary.csv |
| R3_token_acts_analysis.ipynb | all its cells are in the kept R3_token_acts_analysis.ipynb |
| flips_report_exact_code.ipynb | same code as the kept executed copy, without outputs |
| R3_kl_analysis.ipynb | older copy; all its cells are in the kept R3_kl_analysis.ipynb |
| report.html | identical to results_polyrefuse/report.html |

## Left out on purpose (17)

Chat messages, voice transcripts and screenshots stay out of the repo (private conversation; pasted terminal output is already in the run logs). Add any of them by hand if you both want them in.

| shared file | what it is |
|---|---|
| attachment.txt (0af128ff) | chat message (idea description) |
| attachment.txt (1154acea) | pasted file listing of the HF repo |
| image.png (1845f365) | screenshot |
| attachment.txt (1c780087) | pasted file listing of the HF repo |
| attachment.txt (1e765863) | pasted file listing of the HF repo |
| attachment.txt (4e1cdff2) | pasted terminal output of the stored-score analysis (the runs keep syc_capability_log.txt) |
| attachment.txt (4e9daedb) | chat message (veerlosar's notes) |
| image.png (54414e7b) | screenshot |
| image.png (79e2d7f5) | screenshot |
| image.png (89eaa15d) | screenshot |
| attachment.txt (a563f3a3) | pasted terminal output of the stored-score analysis (the runs keep syc_capability_log.txt) |
| image.png (a58d2ab5) | screenshot |
| attachment.txt (adb9d477) | pasted file listing (her_data) |
| attachment.txt (c834a946) | chat message (about the R7 run) |
| attachment.txt (cbd7f35c) | pasted terminal output (score keys) |
| voice-message.txt | voice-message transcript |
| image.png (fa9c5337) | screenshot |
