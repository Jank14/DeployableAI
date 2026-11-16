"""Uploads every results_* folder (ALL files, including the big .pt lens files) to a Hugging Face dataset repo.
Each run goes to <prefix>/<run name>/ with a RUN_INFO.md. Re-running is safe: unchanged files are skipped.
Token: HF_TOKEN environment variable (publish.sh asks for it; it is never written to a file)."""
import argparse, os, sys
from pathlib import Path
from run_summary import find_runs, write_run_info, human

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="e.g. veerlosar/quantised-interp")
ap.add_argument("--prefix", default="causal_runs")
ap.add_argument("--runs-dir", default=".")
ap.add_argument("--include-ckpt", action="store_true", help="also upload jlens_ckpt.pt (fitting checkpoint; the final lens is kept anyway)")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

runs = find_runs(Path(a.runs_dir))
if not runs:
    sys.exit(f"no results_* folders in {Path(a.runs_dir).resolve()}")
ignore = ["*.tar.gz", ".ipynb_checkpoints/*", "__pycache__/*"] + ([] if a.include_ckpt else ["jlens_ckpt.pt"])

print(f"Runs to upload to {a.repo} (dataset) under {a.prefix}/:")
for r in runs:
    s = write_run_info(r)
    total = sum(n for f, n in s["files"] if not f.endswith(".tar.gz") and (a.include_ckpt or not f.endswith("jlens_ckpt.pt")))
    print(f"  {r.name:28s} {s['kind']:10s} {s['arch']:14s} {human(total):>8s}  {s['status']}")
if a.dry_run:
    print("(dry run: nothing uploaded)"); sys.exit(0)

from huggingface_hub import HfApi
api = HfApi(token=os.environ.get("HF_TOKEN") or None)
try:
    me = api.whoami()
except Exception as e:
    sys.exit(f"!! token not accepted by Hugging Face: {e}")
role = (me.get("auth") or {}).get("accessToken", {}).get("role", "?")
orgs = [o.get("name") for o in me.get("orgs", [])]
print(f"token belongs to: {me.get('name')} | token type: {role} | orgs: {orgs or 'none'}")
if role == "read":
    sys.exit("!! this is a READ token. Make a WRITE token (huggingface.co/settings/tokens) for the account that owns the repo.")

owner = a.repo.split("/")[0]
if not api.repo_exists(a.repo, repo_type="dataset"):
    if owner not in [me.get("name")] + orgs:
        sys.exit(f"!! {a.repo} does not exist (or this token can't see it), and the token's account can't create repos under '{owner}'.")
    api.create_repo(a.repo, repo_type="dataset", private=True)
    print(f"created PRIVATE dataset repo {a.repo}")

for r in runs:
    try:
        info = api.upload_folder(folder_path=str(r), path_in_repo=f"{a.prefix}/{r.name}", repo_id=a.repo, repo_type="dataset",
                                 ignore_patterns=ignore, commit_message=f"{a.prefix}: add/update {r.name}")
        print(f"  uploaded {r.name}")
    except Exception as e:
        msg = str(e)
        hint = (" -> this token has no WRITE access to that repo. Use a write token of the repo owner, "
                "or a token of a member (write role) if the repo is in an organization.") if ("403" in msg or "401" in msg) else ""
        sys.exit(f"!! upload of {r.name} failed: {msg[:300]}{hint}")
print(f"done: https://huggingface.co/datasets/{a.repo}/tree/main/{a.prefix}")
