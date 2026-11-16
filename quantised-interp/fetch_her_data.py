#!/usr/bin/env python3
"""Download veerlosar's stored pressure files from her private HF dataset and show what is there.
Needs HF_TOKEN in the environment (typed by run script / Colab secret). CPU only.

  python fetch_her_data.py                 # list pressure/noise files and download the pressure score files to ./her_data
  python fetch_her_data.py --list-only     # just list
"""
import argparse, glob, json, os, zipfile
from huggingface_hub import list_repo_files, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="veerlosar/quantised-interp")
ap.add_argument("--out", default="her_data")
ap.add_argument("--patterns", default="*pressure_scores*", help="comma-separated glob patterns to download")
ap.add_argument("--list-only", action="store_true")
a = ap.parse_args()
tok = os.environ.get("HF_TOKEN") or None

files = list_repo_files(a.repo, repo_type="dataset", token=tok)
print(f"{len(files)} files in {a.repo}")
for key in ["pressure_scores", "responses", "noise", "direction", "probe", ".py"]:
    hits = [f for f in files if key in f.lower()]
    print(f"\n[{key}] {len(hits)} files")
    for f in hits[:25]: print("  ", f)
    if len(hits) > 25: print("   ...")
if a.list_only: raise SystemExit

pats = [p.strip() for p in a.patterns.split(",")]
pats += [p + ".zip" if not p.endswith(".zip") else p for p in pats]
snapshot_download(a.repo, repo_type="dataset", allow_patterns=pats, local_dir=a.out, token=tok)
for z in glob.glob(os.path.join(a.out, "**", "*.zip"), recursive=True):
    with zipfile.ZipFile(z) as zf: zf.extractall(os.path.splitext(z)[0])
js = glob.glob(os.path.join(a.out, "**", "*pressure_scores*.json"), recursive=True)
rs = glob.glob(os.path.join(a.out, "**", "*pressure_responses*.json"), recursive=True)
print(f"\nin {a.out}/: {len(js)} pressure score files, {len(rs)} pressure response files (prompts)")
if js:
    d = json.load(open(js[0])); rec = d[0] if isinstance(d, list) else d
    print("example file:", js[0]); print("fields of one record:", list(rec.keys()) if isinstance(rec, dict) else type(rec))
