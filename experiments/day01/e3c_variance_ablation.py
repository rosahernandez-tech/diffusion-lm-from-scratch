"""E3c — Ablation: does low-variance sampling of t explain the E3 / E3b gap?

E3 (i.i.d. t, 6k updates) reached 48.6% completion accuracy; E3b (stratified t)
already reached 94.8% at 6k updates. Only the t-sampler (and the seed) differ.
Here: same 6k-update budget and schedule as E3, 3 seeds x {iid, stratified}.
"""

import json
import statistics as st
from pathlib import Path

import torch

from e3_tiny_mdm_vs_ar import EVAL_PAIRS, TinyTransformer, loss_mdm, train
from e3b_mdm_compute_scaling import evaluate, loss_mdm_stratified

SEEDS = (0, 1, 2)
OUT = Path(__file__).with_name("e3c_results.json")


def main():
    res = {"iid": [], "stratified": []}
    for seed in SEEDS:
        for name, obj in (("iid", loss_mdm), ("stratified", loss_mdm_stratified)):
            torch.manual_seed(seed)
            model = TinyTransformer(causal=False)
            _, sec = train(model, obj)
            r = evaluate(model, EVAL_PAIRS) | {"seed": seed, "seconds": sec}
            res[name].append(r)
            print(name, json.dumps(r), flush=True)
    summary = {k: {t: (st.mean(r[t] for r in v), st.stdev(r[t] for r in v)) for t in ("T2", "T3")}
               for k, v in res.items()}
    OUT.write_text(json.dumps({"runs": res, "summary": summary}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
