"""Collect every chance-level run (results_*/chance_level_random_error.csv) into one table for the paper.
For each run: real extra sway, random-error mean / SD / range, rank p (share of random draws >= real, +1 smoothing),
z against the random spread, and the same for accuracy at rest.   python summarize_noise.py [folder]"""
import glob, json, os, sys
import numpy as np, pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "."
rows = []
for f in sorted(glob.glob(os.path.join(root, "results_*", "chance_level_random_error.csv"))):
    run = os.path.basename(os.path.dirname(f))
    cfg_p = os.path.join(os.path.dirname(f), "config.json")
    cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
    d = pd.read_csv(f)
    rnd = d[d.model.str.startswith("random")]
    real = d[d.model == "quantised file"].iloc[0]; full = d[d.model == "full"].iloc[0]
    e, a = rnd.extra.to_numpy(), rnd.rest_acc.to_numpy()
    sd = e.std(ddof=1) if len(e) > 1 else np.nan
    rows.append(dict(run=run, model=cfg.get("MODEL_ID", "?"), gguf=cfg.get("GGUF_FILE", "?"), n_seeds=len(e),
                     full_sway=full.sway, real_extra=real.extra, real_ratio=real.sway / full.sway,
                     random_mean=e.mean(), random_sd=sd, random_min=e.min(), random_max=e.max(),
                     random_ratio_sd=sd / full.sway if full.sway else np.nan,
                     rank_p=(1 + (e >= real.extra).sum()) / (len(e) + 1),
                     z=(real.extra - e.mean()) / sd if sd else np.nan,
                     acc_full=full.rest_acc, acc_real=real.rest_acc, acc_random_mean=a.mean(), acc_random_max=a.max(),
                     acc_rank_p=(1 + (a >= real.rest_acc).sum()) / (len(a) + 1),
                     corr_extra_acc=np.corrcoef(e, a)[0, 1] if len(e) > 2 else np.nan))
res = pd.DataFrame(rows)
if res.empty: sys.exit("no chance_level_random_error.csv found under results_*/")
res.to_csv(os.path.join(root, "noise_floor_summary.csv"), index=False)
pd.set_option("display.width", 220)
print(res[["run", "model", "gguf", "n_seeds", "real_extra", "random_mean", "random_sd", "random_max", "rank_p", "z",
           "acc_real", "acc_random_max", "acc_rank_p"]].round(3).to_string(index=False))
print(f"\nsaved {os.path.join(root, 'noise_floor_summary.csv')}")
