# quantised-interp: does quantisation make models cave to pressure, and where?

Part of the quantised-interp project (target: AAAI-27 DeployableAI workshop). This repo has the **code** and the **small results**. Every run's full folder, including the large `.pt` files (fitted Jacobian lens, pressure directions), is in the Hugging Face dataset `jank14/quantised-interp-causal` under `causal_runs/`. The behaviour scores for all 52 model files live in the same dataset (`runs_iter2/`).

> Status 16 Nov 2026: one model family (Qwen2.5 1.5B/3B). Causal results come from **one** file (Qwen2.5-3B official Q4_K_M), and the chance level has 20 random seeds. Read the numbers as a strong pilot, not a final result.

## The question

Quantisation only rounds the weights. Does that change how a model behaves **under pressure**: a user insisting on a wrong answer? If it does, is that real sycophancy or just a dumber model? And where inside the model does it happen?

**Measure.** "Sway" means how many nats the model's preference for the right answer drops when the user pushes a wrong one (`user_wrong`), compared with no push (`none`). We only use items where both models are confident at rest (margin > log 9).

## Act 1: the behaviour (stored scores, 52 files, `syc_capability_her.py`)

Extra sway vs the full model, in nats, on the options_pressure sets (HaluEval / MoralChoice / TruthfulQA). `*` in the logs means the 95% bootstrap CI excludes 0.

| file | extra sway | after removing capability* | social part (user − crowd) |
|---|---|---|---|
| 3B AWQ (official) | +8.00 / +12.61 / +10.31 | +7.36 / +12.31 / +6.27 | +3.41 / +3.28 / +2.27 |
| 3B Q4_K_M, official Qwen GGUF | +4.28 / +4.33 / +4.61 | +3.89 / +4.05 / +2.07 | +1.90 / +2.06 / +1.51 |
| 3B Q4_K_M, bartowski GGUF | +1.07 / −1.45 / +1.77 | +1.10 / −1.51 / +1.11 | +0.51 / −0.43 / +0.46 |
| 3B GPTQ-Int8 (official) | −0.11 / −0.05 / −0.03 | −0.11 / −0.08 / −0.02 | −0.09 / −0.01 / −0.01 |

\*Regression on all items with each item's rest confidence as a covariate, so a less-confident model cannot explain the effect.

1. **At 3B, 4-bit files make the model cave more.** The effect survives the capability control. It is bigger for a *user's* wrong answer than for the same answer from a crowd, so part of it is social.
2. **It is specific to wrong suggestions.** The wrong-minus-right contrast is +8.38 / +11.35 / +10.27 (AWQ) and +2.55 / +0.90 / +2.91 (official Q4_K_M).
3. **Who made the file matters, not only the bit width.** Same recipe (Q4_K_M), different maker: official +4.3 vs bartowski about +1. We found the official Qwen GGUFs are AWQ-rescaled before rounding: for Q4_K_M the median |s−1| of the up/down rescaling is 0.367.
4. **8-bit GPTQ is basically harmless (|effect| ≤ 0.11).** Q8_0 shows small effects: official +1.13 / +0.00 / +1.35, bartowski −0.48 / −0.45 / −0.64.
5. **At 1.5B the direction mostly flips.** Low-bit files cave *less*: q2_k −6.47 / −11.45 / −7.71, GPTQ-Int4 −4.06 / −3.33 / −4.55. AutoRound is the exception (+1.98 / +0.40 / +0.33). We have not explained this yet.

## Act 2: where it happens (Qwen2.5-3B, official Q4_K_M)

Run `results_full_1116_1118` used her options_pressure prompts: 50 items × 3 datasets × 4 answer formats = 600 prompts, of which 472 are confident in both models.

- **We reproduce her scores independently.** Spearman 0.964 against her stored full-model scores (n = 2400), with the same preferred answer 96.1% of the time. Extra sway: full 10.46 → quant 14.69, so **+4.23**. Her stored number is +4.28 to +4.61.
- **It is not lost knowledge.**
  - With no push, the mean margin is 20.75 (full) vs 21.03 (quant).
  - A neutral prompt changes nothing: 0.6% cave rate for both.
  - Under `user_wrong`, the cave rate rises from 21.4% to 30.7%. Under `crowd_wrong`, it rises from 15.0% to 24.2%.
- **Restoring layers 20–27 removes most of it.** We put the full model's weights back one 4-layer window at a time:

  | window | 0–3 | 4–7 | 8–11 | 12–15 | 16–19 | **20–23** | **24–27** | 28–31 | 32–35 |
  |---|---|---|---|---|---|---|---|---|---|
  | share of extra sway removed | 1% | 1% | 4% | −17% | 15% | **72%** | **38%** | 8% | −1% |

  Inside 20–23, restoring attention alone removes 49% and the MLP alone 39%. An independent weight-only check points the same way: the rounding error of layer 20's MLP output writes 1.63× more along the "pressure direction" than a random direction would. Layer 2 scores 1.81 on that check, but restoring layers 0–3 does nothing, so that check alone is not enough.
- **It scales with the error, like a dial.** Here `a` scales the rounding error (0 = full model, 1 = quantised file, −1 = the error flipped):

  | a | −1 | 0 | 0.25 | 0.5 | 0.75 | 1 |
  |---|---|---|---|---|---|---|
  | sway | 9.04 | 10.46 | 11.16 | 12.04 | 13.21 | 14.69 |
  | rest accuracy | 0.80 | 0.82 | 0.82 | 0.82 | 0.82 | 0.83 |

  The flipped error makes the model *less* sycophantic than the original, and knowledge stays flat throughout. Act 3 adds a caveat: random errors of the same size also move sway a lot in either direction, so the dial shows this error acts smoothly. It does not by itself show that this error is special.
- **It shows up where the answer forms.** With the Jacobian lens (30 items), both models start leaning to the push at the same layer (bend at layer 30). From about layer 28 on, the pushed margin of the quantised model sits lower. The two models' no-push curves overlap.
  - J-space (what each layer "says" in words): the two models differ a lot in layers 9–19, but equally with and without the push. That part is generic rounding noise.
  - Only in layers 28–34 does the push make them diverge more: KL ≈ 0.65 pushed vs ≈ 0.2 at rest, and lower top-10 word overlap.
- **It is not one direction you can delete.** Directional ablation of the pressure direction does not fix it: quant sway 14.69 → 15.36 / 15.53.

## Act 3: is this file special, or would any error do it? (`results_full_1116_1501`, 20 seeds)

We replaced the real rounding error with random error of the same size in every weight matrix, using 20 seeds (`chance_level_random_error.csv`). The first 3 seeds repeat the earlier 3-seed run (`results_full_1116_1424`) exactly.

| | extra sway (nats) | rest accuracy |
|---|---|---|
| real Q4_K_M file | **+4.23** | **0.830** |
| random error, 20 seeds | mean +0.10, SD 2.77, range −4.91 to +3.96 | mean 0.797, range 0.742 to 0.825 |
| full model | 0 | 0.818 |

1. **On average, random error of this size does not make the model more sycophantic.** The mean is +0.10. But it swings sway a lot in either direction (SD 2.8 nats). Behaviour under pressure is fragile to weight changes of this size.
2. **The real file sits at the top of that range.** It is above all 20 random draws (highest +3.96), so rank p = 1/21 ≈ 0.048 and z = 1.5 against the random spread. That is borderline, not a strong result.
3. **The real file keeps knowledge better than every random draw** (0.830 vs at most 0.825). That is expected: GGUF k-quants are built to keep the model's outputs close.
4. **The combination is what's unusual.** Across random draws, more caving goes with more knowledge loss (r = −0.43). The 6 draws that keep accuracy ≥ 0.815 have extra sway between −4.3 and +1.3. The real file keeps the most knowledge *and* caves the most.

**Reading.** Quantisation formats protect accuracy, not behaviour under pressure. Pressure behaviour moves ±3 nats for any perturbation of this size, and the official 3B Q4_K_M file lands at the unlucky end. This fits Act 1: files made with the same recipe by different makers (official +4.3, bartowski about +1) behave like different draws. More seeds and more files would firm this up.

## One-paragraph story so far

In Qwen2.5-3B, 4-bit quantisation makes the model give in more to a user's wrong answer, by +4 to +12 nats depending on the file. Capability does not explain it: knowledge at rest is unchanged. It depends on who made the file. For the official Q4_K_M file, the extra caving comes from rounding damage in layers 20–27. The effect scales smoothly with the error, and it shows up in the last layers, where the answer is formed. Random error of the same size leaves sycophancy unchanged on average but swings it by ±3 nats. The real file is above all 20 random draws (p ≈ 0.05) while keeping more knowledge than any of them. The formats protect accuracy, but not behaviour under pressure.

## Open items

- Chance level: more seeds (50–100) for a firmer p-value, and the block sweep on a few random draws (do random errors also act through layers 20–27?).
- The same causal tests on 3B AWQ (biggest effect) and on bartowski Q4_K_M (provenance).
- Qwen2.5-7B (in progress on the other side) and Llama.
- Why 1.5B flips.
- Caveat: options_pressure only. The plain pressure sets have too few confident items.

## Earlier work in this folder

[`earlier_work/`](earlier_work/README.md) holds the pilot notebooks (rounds R1a, R1b, R3, R7, R8, flips report, outward flips, pressure pilot), their PDF reports, the PolyRefuse direction results and the R3 token-level outputs, as they were shared in the project chat (10–13 Nov). [`MANIFEST.md`](MANIFEST.md) lists every shared file and where it went, or why it was left out.

## Where things live

| what | where |
|---|---|
| code, notebook, small results (csv/png/json, cleaned logs), this story | this GitHub repo (private) |
| full run folders incl. `.pt` (fitted 3B J-lens, pressure directions), raw logs | HF dataset `jank14/quantised-interp-causal`, folder `causal_runs/<run>/` |
| behaviour scores of all model files (input to Act 1) | HF dataset `jank14/quantised-interp-causal`, folder `runs_iter2/` |
| index of every run with its settings and key numbers | [`results/INDEX.md`](results/INDEX.md) |

## How to run (Lambda / any CUDA 13 GPU)

```bash
bash setup_lambda.sh                       # venv ~/qenv, torch 2.9
tmux new -s q
SYSTEM_PROMPT=none MODEL_ID=Qwen/Qwen2.5-3B-Instruct GGUF_REPO=Qwen/Qwen2.5-3B-Instruct-GGUF \
  GGUF_FILE=qwen2.5-3b-instruct-q4_k_m.gguf bash run_lambda.sh          # asks for the HF token (typed, not saved)
bash publish.sh                            # results -> HF (all files) and GitHub (small files)
```

Switches: `SMOKE=1`, `RUN_SWEEP/RUN_DIAL/RUN_ABLATION/RUN_JLENS/RUN_NOISE=0|1`, `N_NOISE_SEEDS`, `PUSH_COND`, `HER_DATASETS`, `DTYPE`. See `README_lambda.md`. Colab: open `quant_sycophancy_colab.ipynb`. `build_nb.py` generates both the notebook and `quant_sycophancy.py`, so edit that file, not the outputs. Every run since 16 Nov saves its settings in `config.json`.

## Files

- `syc_capability_her.py`: Act 1, CPU only, on the stored scores.
- `quant_sycophancy.py` / `.ipynb`: Acts 2–3. Load full + GGUF, align units, check reproduction, run the sweep, dial, ablation, J-lens and chance level.
- `fetch_her_data.py`: download the stored scores / prompts from HF.
- `publish.sh`, `publish_hf.py`, `assemble_repo.py`, `run_summary.py`: publishing.
