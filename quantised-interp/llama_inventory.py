"""What Llama data do we actually have? One line per model file: family, datasets present, number of scored prompts,
which pressure conditions exist, and whether its prompt (responses) files exist. Flags files that look crashed.
    python llama_inventory.py her_data"""
import glob, json, os, re, sys
from collections import defaultdict

root = sys.argv[1] if len(sys.argv) > 1 else "her_data"
DS = ["halueval_options_pressure", "moralchoice_options_pressure", "truthfulqa_options_pressure"]
scores = defaultdict(dict)
for f in glob.glob(os.path.join(root, "**", "pressure_scores_*options_pressure*.json"), recursive=True):
    m = re.search(r"pressure_scores_(.+?)_test_[a-z]{2,3}_(.+)\.json$", os.path.basename(f))
    if not m: continue
    ds, model = m.groups()
    try:
        d = json.load(open(f)); n = len(d)
        conds = sorted({k.split("__")[1] for k in d if k.count("__") >= 1 and k.split("__")[1] not in {"A", "B", "1", "2"}})
    except Exception as e:
        n, conds = -1, [f"unreadable: {e}"]
    if n > scores[model].get(ds, (0,))[0]:
        scores[model][ds] = (n, conds)
resp = {re.sub(r"\.json$", "", os.path.basename(f)) for f in glob.glob(os.path.join(root, "**", "pressure_responses_*options_pressure*.json"), recursive=True)}

def fam(m):
    s = m.lower(); m2 = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)b(?![a-z])", s.split("__")[0])
    return ("llama" if "llama" in s else "qwen" if "qwen" in s else "other") + "-" + (m2.group(1) if m2 else "?")

print(f"{len(scores)} model files with options_pressure scores, {len(resp)} prompt (responses) files\n")
for model in sorted(scores, key=lambda x: (fam(x), x)):
    row = scores[model]
    sizes = " / ".join(f"{row[d][0] if d in row else '-':>5}" for d in DS)
    conds = row[next(iter(row))][1]
    has_push = "user_wrong" in conds and "neutral" in conds
    flag = "" if len(row) == 3 and has_push and min(v[0] for v in row.values()) > 100 else "  <-- CHECK: missing datasets/conditions or very few prompts (crashed?)"
    print(f"{fam(model):9s} {model[:72]:72s} prompts H/M/T: {sizes}  push+placebo: {'yes' if has_push else 'NO'}{flag}")
if not resp:
    print("\n!! no pressure_responses_* files: the GPU runs would fall back to toy questions. Copy the Qwen prompt files in (same prompts).")
