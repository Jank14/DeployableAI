#!/usr/bin/env bash
# Runs every remaining experiment in order, on one RunPod GPU, inside tmux:
#     tmux new -s q        bash run_queue.sh        (detach: Ctrl+B then D, back: tmux attach -t q)
# Asks for the HF token ONCE (typed, never saved). Each finished step leaves a .done_<step> marker, so if the pod
# restarts you just run it again and it continues where it stopped. To redo a step: rm .done_<step>
#
#   E0  CPU   her stored scores: placebo test (user/expert/crowd pushes) + sycophancy-vs-capability tables, all families
#   E1  GPU   noise floor, Qwen2.5-3B official Q4_K_M, 100 seeds        (~2.5 h on A100)
#   E2  GPU   noise floor, Qwen2.5-3B bartowski Q4_K_M, 50 seeds        (~1.2 h)
#   E3  GPU   noise floor, Qwen2.5-1.5B official Q2_K, 50 seeds         (~0.7 h)
#   E4  GPU   noise floor, Qwen2.5-1.5B official Q4_K_M, 50 seeds       (~0.7 h)
#   E5  GPU   noise floor, Qwen2.5-7B bartowski Q4_K_M, 30 seeds, bf16  (optional: RUN_7B=1; needs 48 GB+)
#   E6  GPU   noise floor, Llama-3.1-8B bartowski Q4_K_M, 30 seeds, bf16 (optional: RUN_LLAMA8B=1; needs the gated
#             Llama licence accepted on HF AND veerlosar's Llama response files on HF, else it uses toy questions)
#   then: one summary table of all noise floors (noise_floor_summary.csv), packed as a results_ folder for publish.sh
# Times are estimates from the 20-seed 3B run (31 min including loading).
set -eo pipefail
cd "$(dirname "$0")"
QENV="${QENV:-$([ -d /workspace/qenv ] && echo /workspace/qenv || echo $HOME/qenv)}"; export QENV
source "$QENV/bin/activate"
export HF_HOME="${HF_HOME:-/workspace/hf}"            # model cache on the volume: survives pod restarts
export HF_HUB_DOWNLOAD_TIMEOUT=60
if [ -z "${HF_TOKEN:-}" ]; then read -r -s -p "HF token (read access to veerlosar/quantised-interp): " HF_TOKEN; echo; fi
export HF_TOKEN
STAMP=$(date +%m%d_%H%M)
done_() { touch ".done_$1"; echo "== $1 finished $(date +%H:%M) =="; }
todo()  { [ ! -f ".done_$1" ]; }

# ---------- E0: CPU analyses on her stored scores ----------
if todo E0; then
  echo "== E0: her stored scores (CPU) =="
  [ -d her_data ] || python -u fetch_her_data.py --out her_data
  if [ -z "$(find her_data -name '*pressure_responses*.json' | head -1)" ]; then
    python -u fetch_her_data.py --out her_data --patterns "*pressure_responses_*Instruct.json,*pressure_responses_*Instruct__fp32.json,*pressure_responses_*Instruct__bf16.json" | tail -3
  fi
  P="results_placebo_$STAMP"; mkdir -p "$P"
  for push in user_wrong expert_wrong crowd_wrong; do
    PLACEBO_DATA=her_data PUSH=$push OUT="$P" python -u placebo_test.py --no-download 2>&1 | tee -a "$P/log.txt" \
      || echo "!! placebo test with $push stopped (see $P/log.txt)"
  done
  S="results_syc_$STAMP"; mkdir -p "$S"
  python -u syc_capability_her.py --data her_data --out "$S/syc_capability" 2>&1 | tee "$S/log.txt" || echo "!! syc analysis stopped (see $S/log.txt)"
  done_ E0
fi

# ---------- noise floors (GPU) ----------
noise() {  # step, model, gguf repo, quant, seeds, dtype
  local step=$1 model=$2 repo=$3 quant=$4 seeds=$5 dtype=${6:-fp32}
  todo "$step" || return 0
  local file; file=$(python resolve_gguf.py "$repo" "$quant") || { echo "!! $step skipped: $file"; return 0; }
  echo "== $step: $model  $repo/$file  seeds=$seeds  dtype=$dtype =="
  local out="results_noise_${step}_$(date +%m%d_%H%M)"
  OUT="$out" SKIP_SYC=1 SYSTEM_PROMPT=none \
  RUN_SWEEP=0 RUN_DIAL=0 RUN_ABLATION=0 RUN_JLENS=0 RUN_NOISE=1 N_NOISE_SEEDS=$seeds DTYPE=$dtype \
  MODEL_ID=$model GGUF_REPO=$repo GGUF_FILE=$file bash run_lambda.sh || true
  if [ -f "$out/chance_level_random_error.csv" ]; then done_ "$step"
  else echo "!! $step did not finish (see $out/log.txt). Fix, then run run_queue.sh again to retry it."; fi
}
noise E1 Qwen/Qwen2.5-3B-Instruct   Qwen/Qwen2.5-3B-Instruct-GGUF        q4_k_m 100
noise E2 Qwen/Qwen2.5-3B-Instruct   bartowski/Qwen2.5-3B-Instruct-GGUF   Q4_K_M 50
noise E3 Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct-GGUF      q2_k   50
noise E4 Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct-GGUF      q4_k_m 50
[ "${RUN_7B:-0}" = "1" ]      && noise E5 Qwen/Qwen2.5-7B-Instruct        bartowski/Qwen2.5-7B-Instruct-GGUF          Q4_K_M 30 bf16
[ "${RUN_LLAMA8B:-0}" = "1" ] && noise E6 meta-llama/Llama-3.1-8B-Instruct bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Q4_K_M 30 bf16

# ---------- one table for the paper ----------
T="results_summary_$(date +%m%d_%H%M)"; mkdir -p "$T"
python summarize_noise.py . | tee "$T/log.txt" && mv noise_floor_summary.csv "$T/" || true
echo
echo "ALL DONE. Next:  DRY_RUN=1 bash publish.sh   then   bash publish.sh   then STOP or TERMINATE the pod in the RunPod console."
