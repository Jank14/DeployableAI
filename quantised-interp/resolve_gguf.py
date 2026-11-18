"""Print the exact single-file .gguf name in a Hugging Face repo for a quant type, e.g.
    python resolve_gguf.py bartowski/Qwen2.5-3B-Instruct-GGUF Q4_K_M
Refuses split files (…-00001-of-00002.gguf): transformers can't load those without merging first."""
import os, re, sys
from huggingface_hub import HfApi

repo, quant = sys.argv[1], sys.argv[2]
files = [f for f in HfApi(token=os.environ.get("HF_TOKEN") or None).list_repo_files(repo) if f.lower().endswith(".gguf")]
pat = re.compile(rf"(^|[-_.]){re.escape(quant.lower())}\.gguf$")
hits = [f for f in files if pat.search(f.lower()) and "/" not in f]
split = [f for f in files if re.search(rf"{re.escape(quant.lower())}-\d+-of-\d+\.gguf$", f.lower())]
if len(hits) == 1:
    print(hits[0])
elif split and not hits:
    sys.exit(f"!! {repo} has {quant} only as split files ({split[0]} ...); pick another repo (e.g. bartowski) for this quant")
else:
    sys.exit(f"!! expected exactly one {quant} file in {repo}, found {hits or 'none'}. All .gguf files: {files[:30]}")
