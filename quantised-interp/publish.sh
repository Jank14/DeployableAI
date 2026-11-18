#!/usr/bin/env bash
# Pushes EVERYTHING in one go:
#   1) Hugging Face dataset repo  <- every results_* folder, all files (incl. the big .pt lens files)
#   2) GitHub repo (private)      <- code + small results (csv/png/json, cleaned logs) + README with the story
# Run it in the folder that holds the scripts and the results_* folders (on Lambda: where you ran run_lambda.sh).
# Works on a laptop too: put the results_*.tar.gz files next to this script, they get unpacked.
#
#   bash publish.sh               asks for repos and tokens (typed, never saved)
#   DRY_RUN=1 bash publish.sh     shows what would go where, uploads nothing
#   SKIP_HF=1 / SKIP_GH=1         do only one of the two
set -eo pipefail
cd "$(dirname "$0")"
for v in "${QENV:-}" /workspace/qenv "$HOME/qenv"; do [ -n "$v" ] && [ -f "$v/bin/activate" ] && { source "$v/bin/activate"; break; }; done
python -c "import huggingface_hub" 2>/dev/null || pip install -q huggingface_hub

for t in results_*.tar.gz uploaded_runs/*.tar.gz; do   # unpack a run ONLY if its folder is not here yet
  [ -e "$t" ] || continue
  d=$(tar tzf "$t" | awk -F/ 'NR==1{print $1}')
  if [ -d "$d" ]; then echo "have $d (kept the copy here; skipped $t)"; else echo "unpacking $t -> $d"; tar xzf "$t"; fi
done

HF_REPO="${HF_REPO:-}"; HF_PREFIX="${HF_PREFIX:-causal_runs}"
[ -z "$HF_REPO" ] && read -r -p "Hugging Face dataset repo [veerlosar/quantised-interp]: " HF_REPO
HF_REPO="${HF_REPO:-veerlosar/quantised-interp}"

if [ "${DRY_RUN:-0}" = "1" ]; then
  python publish_hf.py --repo "$HF_REPO" --prefix "$HF_PREFIX" --dry-run
  python assemble_repo.py --out repo_build --hf-repo "$HF_REPO" --hf-prefix "$HF_PREFIX"
  echo "DRY RUN done. Look inside repo_build/quantised-interp/ to see exactly what GitHub would get."; exit 0
fi

# ---------- 1) Hugging Face ----------
if [ "${SKIP_HF:-0}" != "1" ]; then
  echo "== 1/2 Hugging Face: $HF_REPO -> $HF_PREFIX/ =="
  if [ -z "${HF_TOKEN:-}" ]; then read -r -s -p "HF WRITE token for $HF_REPO: " HF_TOKEN; echo; export HF_TOKEN; fi
  python publish_hf.py --repo "$HF_REPO" --prefix "$HF_PREFIX"
fi

# ---------- 2) GitHub ----------
[ "${SKIP_GH:-0}" = "1" ] && exit 0
echo "== 2/2 GitHub =="
GH_REPO="${GH_REPO:-}"
[ -z "$GH_REPO" ] && read -r -p "GitHub repo [Jank14/DeployableAI]: " GH_REPO
GH_REPO="${GH_REPO:-Jank14/DeployableAI}"
if [ -z "${GH_TOKEN:-}" ]; then read -r -s -p "GitHub token (fine-grained, Contents: read+write on that repo): " GH_TOKEN; echo; fi
if [ -z "$(git config --global user.name || true)" ] && [ -z "${GIT_NAME:-}" ]; then read -r -p "Name for commits: " GIT_NAME; fi
if [ -z "$(git config --global user.email || true)" ] && [ -z "${GIT_EMAIL:-}" ]; then read -r -p "Email for commits (GitHub noreply is fine): " GIT_EMAIL; fi

AUTH_URL="https://x-access-token:${GH_TOKEN}@github.com/${GH_REPO}.git"
# Safety: the results contain veerlosar's private scores and prompts -> refuse a PUBLIC repo unless told otherwise
VIS=$(curl -s -H "Authorization: Bearer $GH_TOKEN" "https://api.github.com/repos/${GH_REPO}" | python -c "import sys,json; d=json.load(sys.stdin); print({True:'private',False:'public'}.get(d.get('private'),'unknown'))" 2>/dev/null || echo unknown)
if [ "$VIS" = "unknown" ]; then   # bad/limited token: a public repo still answers without one
  VIS=$(curl -s "https://api.github.com/repos/${GH_REPO}" | python -c "import sys,json; d=json.load(sys.stdin); print({True:'private',False:'public'}.get(d.get('private'),'unknown'))" 2>/dev/null || echo unknown)
fi
echo "GitHub repo ${GH_REPO} is: $VIS"
if [ "$VIS" = "public" ] && [ "${ALLOW_PUBLIC:-0}" != "1" ]; then
  echo "!! STOP: ${GH_REPO} is PUBLIC. The results hold veerlosar's private data and unpublished findings."
  echo "   Make it private: github.com/${GH_REPO}/settings -> Danger Zone -> Change visibility -> Private, then re-run:"
  echo "   SKIP_HF=1 bash publish.sh        (or ALLOW_PUBLIC=1 if you both really want it public)"; exit 1
fi
if git ls-remote "$AUTH_URL" >/dev/null 2>&1; then
  if [ -d repo_build/.git ]; then git -C repo_build pull -q "$AUTH_URL" main 2>/dev/null || true
  else rm -rf repo_build; git clone -q "$AUTH_URL" repo_build; fi
  git -C repo_build checkout -q main 2>/dev/null || true
else
  echo "Repo not reachable -> trying to create it as PRIVATE under your account"
  code=$(curl -s -o /tmp/gh_create.json -w "%{http_code}" -H "Authorization: Bearer $GH_TOKEN" \
         -H "Accept: application/vnd.github+json" https://api.github.com/user/repos \
         -d "{\"name\":\"${GH_REPO#*/}\",\"private\":true}")
  if [ "$code" != "201" ]; then
    echo "!! Could not create it (HTTP $code). Create an EMPTY private repo named ${GH_REPO#*/} on github.com"
    echo "   (no README), give your token access to it, then run:  SKIP_HF=1 bash publish.sh"; exit 1
  fi
  rm -rf repo_build; mkdir repo_build; git -C repo_build init -q
fi
git -C repo_build remote remove origin 2>/dev/null || true
git -C repo_build remote add origin "https://github.com/${GH_REPO}.git"     # token NOT stored in the repo
[ -n "${GIT_NAME:-}" ] && git -C repo_build config user.name "$GIT_NAME"
[ -n "${GIT_EMAIL:-}" ] && git -C repo_build config user.email "$GIT_EMAIL"

python assemble_repo.py --out repo_build --hf-repo "$HF_REPO" --hf-prefix "$HF_PREFIX"
cd repo_build
git add -A
if git diff --cached --quiet; then echo "GitHub already up to date."; else
  git commit -q -m "quantised-interp: code and small results ($(ls -d quantised-interp/results/results_* | wc -l) runs), $(date +%Y-%m-%d)" \
    -m "Full run folders incl. .pt files: Hugging Face ${HF_REPO} (${HF_PREFIX}/)" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01RRS6F8bXgRScKNqhphgsRJ"
fi
git push -q "$AUTH_URL" HEAD:main
echo "done: https://github.com/${GH_REPO}/tree/main/quantised-interp  (add veerlosar under Settings -> Collaborators)"
