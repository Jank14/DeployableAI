"""Builds the GitHub copy: code + small results (csv/png/json/md + cleaned logs). Big files stay on Hugging Face.
If --out is already a git clone, its .git folder is kept and everything else is replaced. Aborts if it finds a token."""
import argparse, re, shutil, sys
from pathlib import Path
from run_summary import find_runs, summarise, run_info_md, clean_log, human

CODE = ["quant_sycophancy.py", "quant_sycophancy_colab.ipynb", "build_nb.py", "syc_capability_her.py", "fetch_her_data.py",
        "setup_lambda.sh", "run_lambda.sh", "README_lambda.md", "run_summary.py", "publish_hf.py", "assemble_repo.py", "publish.sh",
        "setup_runpod.sh", "run_queue.sh", "README_runpod.md", "resolve_gguf.py", "summarize_noise.py", "placebo_test.py",
        "placebo_test_colab.ipynb"]
SMALL_EXT = {".csv", ".png", ".json", ".md", ".txt"}
MAX_BYTES = 10 * 1024 * 1024
SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}")

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="repo_build")
ap.add_argument("--runs-dir", default=".")
ap.add_argument("--code-dir", default=str(Path(__file__).parent))
ap.add_argument("--hf-repo", default="veerlosar/quantised-interp")
ap.add_argument("--hf-prefix", default="causal_runs")
ap.add_argument("--subdir", default="quantised-interp", help="everything goes in this folder; the rest of the repo is left alone")
a = ap.parse_args()

root, code_dir = Path(a.out), Path(a.code_dir)
root.mkdir(exist_ok=True)
out = root / a.subdir
if out.exists():                              # replace only our own folder
    shutil.rmtree(out)
out.mkdir(parents=True)
top = root / "README.md"                      # top-level README: write a pointer only if missing or just a title line
if not top.exists() or len([l for l in top.read_text(errors="ignore").splitlines() if l.strip()]) <= 2:
    title = top.read_text(errors="ignore").strip().splitlines()[0] if top.exists() and top.read_text(errors="ignore").strip() else f"# {root.resolve().name}"
    top.write_text(f"{title}\n\n- [`{a.subdir}/`]({a.subdir}/README.md): does quantisation make models cave to pressure, and where? "
                   "(code, small results, story)\n")

for f in CODE:
    if (code_dir / f).exists():
        shutil.copy2(code_dir / f, out / f)
    else:
        print(f"  (not found, skipped: {f})")
extras = code_dir / "extras"                 # earlier notebooks, reports and results uploaded to the chat
if extras.is_dir():
    shutil.copytree(extras, out, dirs_exist_ok=True)
if (code_dir / "MANIFEST.md").exists():
    shutil.copy2(code_dir / "MANIFEST.md", out / "MANIFEST.md")
readme = (code_dir / "README_repo.md").read_text().replace("{{HF_REPO}}", a.hf_repo).replace("{{HF_PREFIX}}", a.hf_prefix)
(out / "README.md").write_text(readme)
shutil.copy2(code_dir / "gitignore_repo", out / ".gitignore")

rows, skipped = [], []
for run in find_runs(Path(a.runs_dir)):
    s = summarise(run)
    dst = out / "results" / run.name
    for rel, n in s["files"]:
        src = run / rel
        if rel == "log.txt":
            (dst).mkdir(parents=True, exist_ok=True)
            (dst / "log.txt").write_text(clean_log(src.read_text(errors="replace")))
        elif src.suffix in SMALL_EXT and n <= MAX_BYTES and rel != "RUN_INFO.md":
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst / rel)
        elif rel != "RUN_INFO.md":
            skipped.append(f"{run.name}/{rel} ({human(n)})")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "RUN_INFO.md").write_text(run_info_md(s) + f"\nFull folder (incl. big files): Hugging Face `{a.hf_repo}` -> `{a.hf_prefix}/{run.name}/`\n")
    key = next((k for k in s["keys"] if "extra" in k), next((k for k in s["keys"] if "REPRODUCTION" in k), ""))
    rows.append(f"| [{run.name}]({run.name}/RUN_INFO.md) | {s['kind']} | {s['arch']} | {s['cfg'].get('note', '')} | {key.replace('|', '/')} |")

(out / "results").mkdir(exist_ok=True)
(out / "results" / "INDEX.md").write_text(
    "# All runs\n\nSmall files only. Every run's full folder (including the .pt files) is on Hugging Face: "
    f"`{a.hf_repo}` under `{a.hf_prefix}/`.\n\n| run | kind | model | what | key line |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")

bad = [str(p) for p in root.rglob("*") if p.is_file() and ".git" not in p.parts and SECRET.search(p.read_text(errors="ignore"))]
if bad:
    sys.exit(f"!! STOP: something that looks like a token is in: {bad}. Remove it before pushing.")
print(f"built {out}/ : {len(rows)} runs, code files: {sum((out / f).exists() for f in CODE)}")
if skipped:
    print("left out of GitHub (they go to Hugging Face):", *skipped, sep="\n  ")
