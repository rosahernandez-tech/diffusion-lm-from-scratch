"""E3b — Is the MDM gap in E3 a compute gap?

Trains the same MDM 4x longer (24k updates, stratified t for lower-variance
gradients, as in MDLM) and evaluates completion (T2) and infilling (T3) on
train and held-out pairs at several checkpoints. The AR reference comes from E3
(6k updates).
"""

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from e3_tiny_mdm_vs_ar import (DEVICE, EVAL_PAIRS, L, MASK, VOCAB, TinyTransformer, X_train, acc, encode, fmt,
                               mdm_sample, train_pairs)
from style import BLUE, BLUE_D, CORAL, FIG_DIR, GREEN, plt

STEPS, BS, LR = 24_000, 256, 1e-3
CHECKPOINTS = {1500, 3000, 6000, 12000, 24000}


def loss_mdm_stratified(model, x0, eps=1e-3):
    B = x0.size(0)
    u = (torch.rand(1, device=x0.device) + torch.arange(B, device=x0.device) / B) % 1  # stratified t
    t = (u * (1 - eps) + eps)[:, None]
    m = torch.rand(B, L, device=x0.device) < t
    xt = torch.where(m, torch.full_like(x0, MASK), x0)
    ce = F.cross_entropy(model(xt).reshape(-1, VOCAB), x0.reshape(-1), reduction="none").view(B, L)
    return ((ce * m) / t).sum() / (B * L)


def evaluate(model, pairs):
    X = torch.tensor([encode(fmt(a, b)) for a, b in pairs])
    Xc = X.clone(); Xc[:, 6:] = MASK
    Xi = X.clone(); Xi[:, :2] = MASK
    return {"T2": acc(mdm_sample(model, Xc, steps=3), X), "T3": acc(mdm_sample(model, Xi, steps=2), X)}


def main():
    torch.manual_seed(1)
    model = TinyTransformer(causal=False).to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)
    X = X_train.to(DEVICE)
    log, t0 = [], time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, X.size(0), (BS,), device=DEVICE)
        loss = loss_mdm_stratified(model, X[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in CHECKPOINTS:
            model.eval()
            row = {"updates": step, "seconds": time.time() - t0,
                   "heldout": evaluate(model, EVAL_PAIRS), "train": evaluate(model, train_pairs[:1000])}
            model.train()
            log.append(row)
            print(json.dumps(row), flush=True)
    # note: OneCycle anneals to 0 only at 24k, so intermediate checkpoints are mid-schedule
    Path(__file__).with_name("e3b_results.json").write_text(json.dumps(log, indent=2))

    plot(log)


def plot(log):
    ar = json.loads(Path(__file__).with_name("e3_results.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
    u = [r["updates"] for r in log]
    for k, (task, title) in enumerate((("T2", "(a) Completion  aa+bb=???"), ("T3", "(b) Infilling  ??+bb=ccc"))):
        a = ax[k]
        a.axvspan(u[0] * 0.85, 6000, color="0.94", lw=0, zorder=0)
        a.text(5600, 0.04, "E3 budget", ha="right", va="bottom", fontsize=7, color="0.45")
        ref = ar["T2_ar"] if task == "T2" else ar["T3_ar_scoring"]
        a.axhline(ref, color=BLUE, ls=(0, (4, 3)), lw=0.8, zorder=1)
        a.text(u[0], ref + 0.02, "AR (6k updates)", fontsize=7, color=BLUE_D, va="bottom")
        a.plot(u, [r["train"][task] for r in log], color=GREEN, lw=0.9, alpha=0.8, zorder=2, label="MDM, train pairs")
        a.plot(u, [r["heldout"][task] for r in log], "o-", color=CORAL, lw=1.4, ms=3.5, zorder=3,
               label="MDM, held-out pairs")
        a.set(xscale="log", xlabel="MDM training updates", title=title, ylim=(0, 1.12),
              xlim=(u[0] * 0.85, u[-1] * 1.15))
        a.set_xticks(u, [f"{x / 1000:g}k" for x in u])
        a.minorticks_off()
        a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax[0].set_ylabel("exact-match accuracy")
    ax[0].legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.42))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "e3b_mdm_compute.pdf")

if __name__ == "__main__":
    import sys

    if "--report-only" in sys.argv:
        plot(json.loads(Path(__file__).with_name("e3b_results.json").read_text()))
    else:
        main()
