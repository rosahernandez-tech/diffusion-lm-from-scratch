"""E3d — AR baseline over the same 3 seeds as E3c (for mean ± sd comparison)."""

import json
import statistics as st
from pathlib import Path

import torch

from e3_tiny_mdm_vs_ar import (EVAL_PAIRS, TinyTransformer, acc, ar_generate, ar_loglik, encode, fmt, loss_ar,
                               train)

SEEDS = (0, 1, 2)
OUT = Path(__file__).with_name("e3d_results.json")


def evaluate_ar(model):
    X = torch.tensor([encode(fmt(a, b)) for a, b in EVAL_PAIRS])
    t2 = acc(ar_generate(model, X[:, :6]), X)
    best = []
    for row in X:
        c = row.repeat(100, 1)
        c[:, 0], c[:, 1] = torch.arange(100) // 10, torch.arange(100) % 10
        best.append(c[ar_loglik(model, c).argmax()])
    return {"T2": t2, "T3": acc(torch.stack(best), X)}


def main():
    runs = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = TinyTransformer(causal=True)
        _, sec = train(m, loss_ar)
        r = evaluate_ar(m) | {"seed": seed, "seconds": sec}
        runs.append(r)
        print("ar", json.dumps(r), flush=True)
    summary = {t: (st.mean(r[t] for r in runs), st.stdev(r[t] for r in runs)) for t in ("T2", "T3")}
    OUT.write_text(json.dumps({"runs": runs, "summary": summary}, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
