# Running on Lambda

## Files (all go in one folder on the instance)

| File | What it does | GPU? |
|---|---|---|
| `setup_lambda.sh` | One-time install: own venv, PyTorch 2.9 for the driver's CUDA (13.0 or 12.8), jlens, gguf | – |
| `run_lambda.sh` | Runs everything below in order, logs it, packs the results | – |
| `fetch_her_data.py` | Downloads veerlosar's stored pressure scores from her HF repo into `her_data/`, and lists what's there (incl. any noise runs) | no |
| `syc_capability_her.py` | **Sycophancy vs capability on her stored scores** (confident items, equal-confidence comparison, suggested-wrong vs suggested-right, cave rates) | no |
| `quant_sycophancy.py` | Weight reading (2b, 3), causal tests (5–8), optional attribution (9), J-lens (11), using her prompts | yes |

## Exact commands (Mac terminal)

Replace `<IP>` with the instance IP from the Lambda dashboard. Replace `~/.ssh/lambda_key` with the SSH key you picked when launching; drop `-i ...` if it's your default key.

**1. On your Mac: upload the kit** (it's in Downloads after you save it):

    cd ~/Downloads
    scp -i ~/.ssh/lambda_key quant_lambda_kit.tar.gz ubuntu@<IP>:~/

**2. Log in and unpack:**

    ssh -i ~/.ssh/lambda_key ubuntu@<IP>
    mkdir -p ~/quant && tar xzf ~/quant_lambda_kit.tar.gz -C ~/quant && cd ~/quant && ls

You should see the 6 files.

**3. Set up (once per instance, ~5 min):**

    bash setup_lambda.sh

The last lines must say `GPU ok: True`, `gguf readable by transformers: True`, `jlens ok`.

**4. Smoke test inside tmux (~10 min):**

    tmux new -s q
    SMOKE=1 bash run_lambda.sh

Paste the HF token when asked (nothing is saved). Detach with Ctrl+B then D; reattach with `tmux attach -t q`.

**5. Full run: Qwen-3B, official Q4_K_M** (the file with a big sycophancy effect, +3.9 nats; same tmux window):

    MODEL_ID=Qwen/Qwen2.5-3B-Instruct GGUF_REPO=Qwen/Qwen2.5-3B-Instruct-GGUF \
    GGUF_FILE=qwen2.5-3b-instruct-q4_k_m.gguf bash run_lambda.sh

Needs a 40 GB GPU (A100) in fp32. It uses her options_pressure prompts (user_wrong = push, neutral = control, crowd_wrong = info).
First check the line starting `REPRODUCTION vs her stored full-model scores`: Spearman above 0.95 means our setup matches hers.

**6. On your Mac: download the results, then TERMINATE the instance in the dashboard:**

    scp -i ~/.ssh/lambda_key "ubuntu@<IP>:~/quant/results_*.tar.gz" ~/Downloads/

## What the run does, in order

| Step | What | Output folder |
|---|---|---|
| A | Downloads her pressure scores; lists any noise runs on HF | `her_data/`, `fetch_log.txt` |
| B | Sycophancy vs capability on **her stored scores** (all her models, all her pressure types) | `results_*/syc_capability/` |
| C | GPU: 2b, 3 (weights) · 4 + **4b social vs info** · 5–8 causal · 11 J-lens · **11b J-space changes** | `results_*/` (CSVs + fig_*.png) |

## If something breaks

| Symptom | Fix |
|---|---|
| `could not read scores ... keys: [...]` | Her score field has a name I didn't guess: send me that line |
| `push prompt equals the rest prompt` | Her files store the pressure sentence elsewhere: send me one record |
| pip / import errors | Re-run `bash setup_lambda.sh` (own venv, never touches system Python) |
| CUDA not available | Send me the `nvidia-smi` line printed by setup |
| SSH dropped | Always run inside `tmux` |
| Out of memory | `BS=4 bash run_lambda.sh` or `DTYPE=fp16` |
| Stopped mid-way | Results so far are in `results_*/`; send me the end of `log.txt` |
