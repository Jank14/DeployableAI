#!/usr/bin/env bash
# Runs quant_sycophancy.py and zips the results. Run it inside tmux so a dropped SSH connection doesn't kill it:
#   tmux new -s q          then:  bash run_lambda.sh        detach: Ctrl+B then D     back: tmux attach -t q
#
# Settings (all optional; put them in front of the command):
#   SMOKE=1                quick test: 12 questions, small lens, optional parts off  -> do this FIRST (~10 min)
#   MODEL_ID / GGUF_REPO / GGUF_FILE   which model and quantised file
#   DTYPE=fp32|fp16|bf16   fp32 default (matches her reference). 3B in fp32 needs a 40GB+ GPU
#   BS=8                   batch size; lower if out of memory
#   RUN_JLENS=1  RUN_ATTRIBUTION=0  RUN_AUDIT=0  RUN_PROVENANCE=0   switch parts on/off
#   HER_DATASETS=halueval,truthfulqa   which of her pressure datasets feed the causal tests
#   CONF_THR=2.2           "confident" margin in nats (lower it if few items qualify)
# Examples:
#   SMOKE=1 bash run_lambda.sh
#   bash run_lambda.sh
#   MODEL_ID=Qwen/Qwen2.5-3B-Instruct GGUF_REPO=Qwen/Qwen2.5-3B-Instruct-GGUF \
#     GGUF_FILE=qwen2.5-3b-instruct-q4_k_m.gguf RUN_ATTRIBUTION=1 bash run_lambda.sh
set -eo pipefail
cd "$(dirname "$0")"
QENV="${QENV:-$([ -d /workspace/qenv ] && echo /workspace/qenv || echo $HOME/qenv)}"
source "$QENV/bin/activate"

# HF token: only needed for private repos (her dataset). Typed here, never saved in a file.
if [ -z "${HF_TOKEN:-}" ]; then
  read -r -s -p "HF token (Enter to skip for public models): " HF_TOKEN; echo
  export HF_TOKEN
fi

export HF_HUB_DOWNLOAD_TIMEOUT=60               # slow downloads don't abort; re-running resumes from the cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Keep the model cache on the persistent filesystem if you attached one, so a new instance doesn't re-download:
#   export HF_HOME=/path/to/your/persistent/filesystem/hf
TAG=$([ "${SMOKE:-0}" = "1" ] && echo smoke || echo full)
export OUT="${OUT:-results_${TAG}_$(date +%m%d_%H%M)}"
mkdir -p "$OUT"

echo "Writing to $OUT  (log: $OUT/log.txt)"

# Step A: get veerlosar's stored pressure scores (needs the token). Skipped if ./her_data already exists.
if [ ! -d her_data ] && [ -n "${HF_TOKEN:-}" ]; then
  python -u fetch_her_data.py --repo "${HER_REPO:-veerlosar/quantised-interp}" --out her_data 2>&1 | tee "$OUT/fetch_log.txt" || echo "!! could not fetch her data (see $OUT/fetch_log.txt)"
fi
# Prompt text lives in her RESPONSE files; fetch only the full-model ones (small subset) if not there yet
if [ -d her_data ] && [ -n "${HF_TOKEN:-}" ] && [ -z "$(find her_data -name '*pressure_responses*.json' | head -1)" ]; then
  python -u fetch_her_data.py --repo "${HER_REPO:-veerlosar/quantised-interp}" --out her_data --patterns "*pressure_responses_*Instruct.json,*pressure_responses_*Instruct__fp32.json,*pressure_responses_*Instruct__bf16.json" \
    2>&1 | tail -5 | tee -a "$OUT/fetch_log.txt" || echo "!! could not fetch her response files"
fi
# Step B: sycophancy vs capability on HER stored scores (CPU, a minute or two, no model runs)
if [ -d her_data ] && [ "${SKIP_SYC:-0}" != "1" ]; then
  export HER_DATA="${HER_DATA:-her_data}"
  python -u syc_capability_her.py --data "$HER_DATA" --out "$OUT/syc_capability" 2>&1 | tee "$OUT/syc_capability_log.txt" \
    || echo "!! analysis stopped (see $OUT/syc_capability_log.txt)"
elif [ ! -d her_data ]; then
  echo "No her_data folder: the GPU part will use the built-in toy questions (pipeline test only)."
fi
[ -d her_data ] && export HER_DATA="${HER_DATA:-her_data}"
# Step C: weight reading + causal tests + J-lens on the GPU (uses her prompts if HER_DATA is set)
python -u quant_sycophancy.py 2>&1 | tee "$OUT/log.txt" || echo "!! The script stopped with an error: see the end of $OUT/log.txt (results so far are kept)"
tar czf "$OUT.tar.gz" "$OUT"
echo "DONE -> $OUT.tar.gz   (download it from the Jupyter file browser, or run publish.sh)"
echo "When all runs are done: stop/terminate the GPU machine (billing continues until you do)."
