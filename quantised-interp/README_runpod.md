# Running the remaining experiments on RunPod

Everything runs from one folder on the pod's volume (`/workspace/quant`), uploaded through JupyterLab. No SSH needed.

## 1. Account and payment (once)

- RunPod takes Visa, Mastercard and American Express through Stripe, plus crypto. You add credit first, then usage is deducted per second.
- Indian cards: turn on **international / online transactions** for the card in your bank app first; most declines come from that. Prepaid cards should load at least $100 per payment.
- Add about **$20**: the queue below is roughly 5 GPU-hours on an A100 80 GB.

## 2. Start a pod

1. Console → **Pods → Deploy**.
2. GPU: **A100 80GB** (or H100 80GB). A 48 GB card (A6000 / L40S) is fine if you skip the optional 7B/8B steps.
3. If there's a CUDA filter, pick **12.8 or newer**.
4. Template: any **RunPod PyTorch** template.
5. **Volume disk: 100 GB**, mounted at `/workspace`; models are cached there. Container disk: 30 GB.
6. Deploy. When it's running: **Connect → JupyterLab**.

## 3. Upload and set up

In JupyterLab, upload `runpod_kit.tar.gz` into `/workspace`, then open **File → New → Terminal**:

```bash
cd /workspace && mkdir -p quant && tar xzf runpod_kit.tar.gz -C quant && cd quant
bash setup_runpod.sh
```

The last lines must say `GPU ok: True`, `gguf readable by transformers: True`, `jlens ok`.

## 4. Run everything

```bash
tmux new -s q
bash run_queue.sh                         # asks for the HF token once
# optional extras on an 80 GB card:  RUN_7B=1 bash run_queue.sh
```

Detach with **Ctrl+B then D**; come back with `tmux attach -t q`. You can close the browser; it keeps running.
If the pod restarts or a step fails, run `bash run_queue.sh` again: finished steps are skipped (`.done_E*` markers).

| step | what | time (A100, estimate) |
|---|---|---|
| E0 | placebo test (user / expert / crowd pushes) + capability tables on her stored scores, all families | minutes, CPU |
| E1 | noise floor, 3B official Q4_K_M, 100 seeds | ~2.5 h |
| E2 | noise floor, 3B bartowski Q4_K_M, 50 seeds | ~1.2 h |
| E3 | noise floor, 1.5B official Q2_K, 50 seeds | ~0.7 h |
| E4 | noise floor, 1.5B official Q4_K_M, 50 seeds | ~0.7 h |
| E5 | optional `RUN_7B=1`: 7B bartowski Q4_K_M, 30 seeds, bf16 | ~2 h |
| E6 | optional `RUN_LLAMA8B=1`: Llama-3.1-8B bartowski Q4_K_M, 30 seeds, bf16 (needs the Llama licence accepted on HF and veerlosar's Llama prompts uploaded) | ~2 h |

At the end, `results_summary_*/noise_floor_summary.csv` has one row per noise-floor run (real effect, random mean/SD, rank p, accuracy). That's the table for the paper.

## 5. Publish and stop

```bash
DRY_RUN=1 bash publish.sh
bash publish.sh                            # HF (all files) + GitHub (small files), same as before
```

Then in the RunPod console: **Stop** the pod (the volume is kept and its storage keeps billing) or **Terminate** it (everything deleted). Billing for the GPU stops either way.
