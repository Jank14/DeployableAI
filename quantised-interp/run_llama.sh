#!/usr/bin/env bash
# Llama experiments, one command (inside tmux):   tmux new -s q    bash run_llama.sh       (RUN_8B=1 bash run_llama.sh adds L5)
# Data: veerlosar's public Llama repo (scores + prompt files only, not the 217 GB of activations).
# Models: the HF token must have the Llama 3.2 and 3.1 licences accepted on huggingface.co (gated models).
# Each finished step leaves a .done_<step> marker; re-run the script to continue after a stop.
#
#   L0  CPU  download scores + prompts, print an inventory (which runs crashed)
#   L1  CPU  placebo test (user / expert / crowd pushes) + capability tables, Llama 1B / 3B / 8B
#   L2  GPU  reproduction check for Llama-3B with and without system prompt -> keeps the better one   (~10 min)
#   (order: L4 runs before L3, so the paper's main number comes first)
#   L3  GPU  weight replacement on Llama-3.2-3B bartowski Q4_K_M: layer sweep, attention vs MLP, dial (~45-60 min)
#   L4  GPU  noise floor, same file, 50 seeds                                                         (~1-1.5 h)
#   L5  GPU  optional (RUN_8B=1): noise floor, Llama-3.1-8B bartowski Q4_K_M, 30 seeds, bf16           (~2 h)
#   then a noise-floor summary table. Times are estimates for one 48 GB GPU.
set -eo pipefail
cd "$(dirname "$0")"
QENV="${QENV:-$([ -d /workspace/qenv ] && echo /workspace/qenv || echo $HOME/qenv)}"; export QENV
source "$QENV/bin/activate"
export HF_HOME="${HF_HOME:-$([ -d /workspace ] && echo /workspace/hf || echo $HOME/hf)}"
LREPO="${LREPO:-veerlosar/quantised_mechinterp_llama}"; export HER_REPO="$LREPO"
if [ -z "${HF_TOKEN:-}" ]; then read -r -s -p "HF token (with Llama 3.2 + 3.1 licence access): " HF_TOKEN; echo; fi
export HF_TOKEN
STAMP=$(date +%m%d_%H%M)
done_() { touch ".done_$1"; echo "== $1 finished $(date +%H:%M) =="; }
todo()  { [ ! -f ".done_$1" ]; }
MODEL3=meta-llama/Llama-3.2-3B-Instruct;  REPO3=bartowski/Llama-3.2-3B-Instruct-GGUF
MODEL8=meta-llama/Llama-3.1-8B-Instruct;  REPO8=bartowski/Meta-Llama-3.1-8B-Instruct-GGUF
GPU_OFF="RUN_SWEEP=0 RUN_DIAL=0 RUN_ABLATION=0 RUN_JLENS=0 RUN_NOISE=0"

# ---------- L0: data ----------
if todo L0; then
  if [ -d her_data ] && [ -n "$(find her_data -name '*Qwen*' | head -1)" ]; then mv her_data her_data_qwen; echo "(moved the Qwen data to her_data_qwen)"; fi
  python -u fetch_her_data.py --repo "$LREPO" --out her_data \
    --patterns "*pressure_scores_*options_pressure*.json,*pressure_responses_*options_pressure*.json" | tail -5
  n=$(find her_data -name 'pressure_scores_*options_pressure*.json' | wc -l)
  if [ "$n" -eq 0 ]; then echo "!! no score files downloaded from $LREPO - send me the output above"; exit 1; fi
  python -u llama_inventory.py her_data | tee llama_inventory.txt
  done_ L0
fi

# ---------- L1: CPU analyses ----------
if todo L1; then
  P="results_placebo_llama_$STAMP"; mkdir -p "$P"; cp llama_inventory.txt "$P/"
  for push in user_wrong expert_wrong crowd_wrong; do
    PLACEBO_DATA=her_data PUSH=$push OUT="$P" python -u placebo_test.py --no-download 2>&1 | tee -a "$P/log.txt" \
      || echo "!! placebo test with $push stopped (see $P/log.txt)"
  done
  S="results_syc_llama_$STAMP"; mkdir -p "$S"
  python -u syc_capability_her.py --data her_data --out "$S/syc_capability" 2>&1 | tee "$S/log.txt" || echo "!! syc analysis stopped"
  done_ L1
fi

F3=$(python resolve_gguf.py "$REPO3" Q4_K_M)
gpu() {  # out-folder, model, repo, file, extra env...
  local out=$1 model=$2 repo=$3 file=$4; shift 4
  env OUT="$out" SKIP_SYC=1 HER_DATA=her_data MODEL_ID="$model" GGUF_REPO="$repo" GGUF_FILE="$file" "$@" bash run_lambda.sh || true
}

# ---------- L2: which system-prompt setting reproduces her Llama scores ----------
if todo L2; then
  for sp in none default; do
    gpu "results_repro_llama3b_$sp" $MODEL3 $REPO3 "$F3" $GPU_OFF SYSTEM_PROMPT=$sp REPRO_ONLY=1
  done
  best=none; bs=-1
  for sp in none default; do
    r=$(grep -aho "Spearman [0-9.]*" results_repro_llama3b_$sp/log.txt 2>/dev/null | head -1 | awk '{print $2}')
    echo "SYSTEM_PROMPT=$sp -> Spearman ${r:-n/a}"
    if [ -n "$r" ] && awk "BEGIN{exit !($r > $bs)}"; then best=$sp; bs=$r; fi
  done
  echo "$best" > .llama_sysprompt; echo "using SYSTEM_PROMPT=$best"
  done_ L2
fi
SP=$(cat .llama_sysprompt 2>/dev/null || echo none)

# ---------- L4: noise floor, Llama-3B ----------
if todo L4; then
  out="results_noise_llama3b_q4km_$(date +%m%d_%H%M)"
  gpu "$out" $MODEL3 $REPO3 "$F3" RUN_SWEEP=0 RUN_DIAL=0 RUN_ABLATION=0 RUN_JLENS=0 RUN_NOISE=1 N_NOISE_SEEDS=50 SYSTEM_PROMPT=$SP
  [ -f "$out/chance_level_random_error.csv" ] && done_ L4 || echo "!! L4 did not finish (see $out/log.txt)"
fi

# ---------- L3: weight replacement (layer sweep, attention vs MLP, dial) ----------
if todo L3; then
  out="results_swap_llama3b_q4km_$(date +%m%d_%H%M)"
  gpu "$out" $MODEL3 $REPO3 "$F3" RUN_SWEEP=1 RUN_DIAL=1 RUN_ABLATION=0 RUN_JLENS=0 RUN_NOISE=0 SYSTEM_PROMPT=$SP
  [ -f "$out/block_sweep.csv" ] && done_ L3 || echo "!! L3 did not finish (see $out/log.txt); run the script again to retry"
fi

# ---------- L5: optional noise floor, Llama-8B ----------
if [ "${RUN_8B:-0}" = "1" ] && todo L5; then
  F8=$(python resolve_gguf.py "$REPO8" Q4_K_M) || { echo "!! L5 skipped: $F8"; F8=""; }
  if [ -n "$F8" ]; then
    out="results_noise_llama8b_q4km_$(date +%m%d_%H%M)"
    gpu "$out" $MODEL8 $REPO8 "$F8" RUN_SWEEP=0 RUN_DIAL=0 RUN_ABLATION=0 RUN_JLENS=0 RUN_NOISE=1 N_NOISE_SEEDS=30 DTYPE=bf16 SYSTEM_PROMPT=$SP
    [ -f "$out/chance_level_random_error.csv" ] && done_ L5 || echo "!! L5 did not finish (see $out/log.txt)"
  fi
fi

# ---------- summary ----------
T="results_summary_llama_$(date +%m%d_%H%M)"; mkdir -p "$T"
python summarize_noise.py . | tee "$T/log.txt" && mv noise_floor_summary.csv "$T/" || true
for f in results_swap_llama3b_*/block_sweep.csv results_swap_llama3b_*/block_sweep_components.csv results_swap_llama3b_*/mirror_dial.csv; do
  [ -f "$f" ] && { echo "== $f"; cat "$f"; } | tee -a "$T/log.txt"
done
for f in results_placebo_llama_*/placebo_test_*.csv; do
  [ -f "$f" ] && python -c "import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); d=d[d.placebo==d.placebo.iloc[0]]; print('== '+sys.argv[1]); print(d[['dataset','file','extra_push','extra_placebo','verdict']].round(2).to_string(index=False))" "$f" | tee -a "$T/log.txt"
done
echo
echo "ALL DONE. Pack:  tar czf llama_results.tar.gz results_*llama* llama_inventory.txt   then stop/terminate the pod."
