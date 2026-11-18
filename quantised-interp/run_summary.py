"""Reads one results_* folder and writes RUN_INFO.md: what was run and the key numbers, taken from log.txt.
Used by publish_hf.py and assemble_repo.py. No network, no GPU."""
import json, re
from pathlib import Path

# Runs from before config.json existed (16 Nov). Settings reconstructed from the commands that were run.
KNOWN = {
    "results_smoke_1116_1059": dict(note="pipeline test (SMOKE=1), default system prompt", MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct",
                                    GGUF_FILE="qwen2.5-1.5b-instruct-q4_k_m.gguf (official Qwen)", SMOKE="1"),
    "results_smoke_1116_1113": dict(note="pipeline test (SMOKE=1), SYSTEM_PROMPT=none -> best match to her scores",
                                    MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct", GGUF_FILE="qwen2.5-1.5b-instruct-q4_k_m.gguf (official Qwen)",
                                    SMOKE="1", SYSTEM_PROMPT="none"),
    "results_full_1116_1118": dict(note="main 3B causal run: parts 1-11b", MODEL_ID="Qwen/Qwen2.5-3B-Instruct",
                                   GGUF_FILE="qwen2.5-3b-instruct-q4_k_m.gguf (official Qwen)", SYSTEM_PROMPT="none"),
    "results_full_1116_1424": dict(note="chance-level run: parts 1-5 + 12 (random error of the same size, 3 seeds)",
                                   MODEL_ID="Qwen/Qwen2.5-3B-Instruct", GGUF_FILE="qwen2.5-3b-instruct-q4_k_m.gguf (official Qwen)",
                                   SYSTEM_PROMPT="none", RUN_SWEEP="0", RUN_DIAL="0", RUN_ABLATION="0", RUN_JLENS="0", RUN_NOISE="1"),
    "results_full_1116_1501": dict(note="chance-level run with 20 seeds: parts 1-5 + 12"),
}
SIZE = {(28, 1536): "Qwen2.5-1.5B", (36, 2048): "Qwen2.5-3B", (28, 3584): "Qwen2.5-7B", (32, 4096): "Llama-3.x-8B", (28, 3072): "Llama-3.2-3B", (16, 2048): "Llama-3.2-1B"}
KEY_LINES = [r"REPRODUCTION vs her", r"confident in BOTH models", r"mean sway on confident items", r"bend layer",
             r"real file extra sway", r"units aligned", r"fitted lens in"]


def clean_log(text):
    """Drop progress-bar noise: keep the last piece of each carriage-return line, skip pure progress lines."""
    out = []
    for line in text.splitlines():
        line = [p for p in line.split("\r") if p.strip()]
        line = line[-1] if line else ""
        if re.search(r"\d+%\|", line) or re.search(r"it/s\]$|s/it\]$", line):
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def summarise(run: Path):
    log = clean_log((run / "log.txt").read_text(errors="replace")) if (run / "log.txt").exists() else ""
    cfg = {}
    if (run / "config.json").exists():
        cfg = json.loads((run / "config.json").read_text()); cfg["source"] = "config.json saved by the run"
        if "note" in KNOWN.get(run.name, {}): cfg = {"note": KNOWN[run.name]["note"], **cfg}
    elif run.name in KNOWN:
        cfg = dict(KNOWN[run.name]); cfg["source"] = "reconstructed from the command used (run predates config.json)"
    m = re.search(r"layers: (\d+) hidden: (\d+)", log)
    arch = SIZE.get((int(m.group(1)), int(m.group(2))), f"{m.group(1)} layers / hidden {m.group(2)}") if m else "unknown"
    keys = [l.strip() for l in log.splitlines() if any(re.search(k, l) for k in KEY_LINES)]
    status = "stopped with an error (see log)" if "Traceback" in log else ("finished" if log else "no log")
    files = sorted((p for p in run.rglob("*") if p.is_file() and not any(x.startswith(".") or x == "__pycache__" for x in p.relative_to(run).parts)), key=lambda p: str(p))
    return dict(run=run.name, kind="smoke test" if "smoke" in run.name else "full run", arch=arch, cfg=cfg,
                keys=keys, status=status, files=[(str(p.relative_to(run)), p.stat().st_size) for p in files])


def human(n):
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024: return f"{n:.0f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def run_info_md(s):
    lines = [f"# {s['run']}", "", f"- kind: {s['kind']}", f"- model size (from the log): {s['arch']}", f"- status: {s['status']}"]
    if s["cfg"]:
        lines += ["", "## Settings", ""] + [f"- {k}: `{v}`" for k, v in s["cfg"].items()]
    if s["keys"]:
        lines += ["", "## Key lines from log.txt", "", "```"] + s["keys"] + ["```"]
    lines += ["", "## Files", ""] + [f"- {f} ({human(n)})" for f, n in s["files"] if f != "RUN_INFO.md"]
    return "\n".join(lines) + "\n"


def write_run_info(run: Path):
    s = summarise(run)
    (run / "RUN_INFO.md").write_text(run_info_md(s))
    return s


def find_runs(runs_dir: Path):
    return sorted(p for p in runs_dir.glob("results_*") if p.is_dir())


if __name__ == "__main__":
    import sys
    for r in find_runs(Path(sys.argv[1] if len(sys.argv) > 1 else ".")):
        print(run_info_md(summarise(r)))
