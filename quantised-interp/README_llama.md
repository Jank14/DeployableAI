# Llama experiments on RunPod

Data comes from veerlosar's public repo `veerlosar/quantised_mechinterp_llama` (only the score + prompt files, a few hundred MB).

## Before you start (once)
On huggingface.co, logged in as jank14, open these two pages and click **Agree / Request access** (Meta approves in minutes):
- https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
- https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct  (only needed for RUN_8B=1)

Use a read token from that same account.

## Pod
A6000 48 GB (or any 48 GB+ card), RunPod PyTorch template, CUDA 12.8+, volume 100 GB at /workspace. Connect → JupyterLab, upload `llama_kit.tar.gz` to /workspace, open a Terminal:

```bash
cd /workspace && mkdir -p llama && tar xzf llama_kit.tar.gz -C llama --strip-components=1 && cd llama
bash setup_runpod.sh            # skip if /workspace/qenv already exists from last time
tmux new -s q
bash run_llama.sh               # asks for the HF token once;  RUN_8B=1 bash run_llama.sh adds the 8B noise floor
```
Ctrl+B then D to detach, `tmux attach -t q` to come back. If it stops, run `bash run_llama.sh` again: finished steps are skipped (`.done_L*`).

| step | what | where | time (estimate) |
|---|---|---|---|
| L0 | download scores + prompts, inventory of which runs exist / crashed | CPU | ~5 min |
| L1 | placebo test (user / expert / crowd) + capability tables, all Llama files | CPU | minutes |
| L2 | reproduction check vs her stored Llama-3B scores, with and without system prompt; keeps the better | GPU | ~10 min |
| L3 | (runs after L4) weight replacement on Llama-3.2-3B bartowski Q4_K_M: layer sweep, attention vs MLP, dial | GPU | ~45-60 min |
| L4 | noise floor, same file, 50 seeds | GPU | ~1-1.5 h |
| L5 | optional `RUN_8B=1`: noise floor, Llama-3.1-8B bartowski Q4_K_M, 30 seeds, bf16 | GPU | ~2 h |

## At the end
```bash
tar czf llama_results.tar.gz results_*llama* llama_inventory.txt
```
Download it from the JupyterLab file list (right-click → Download), then stop or terminate the pod.

The placebo test is step L1: its tables are in results_placebo_llama_*/ and repeated at the end of the log.
