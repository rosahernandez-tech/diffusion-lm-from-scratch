"""E3 — Tiny masked diffusion LM vs. autoregressive LM on verifiable arithmetic.

Data: fixed-format strings "aa+bb=ccc" (zero-padded, e.g. "07+45=052"), a, b in [0, 99].
20% of (a, b) pairs are held out for testing generalisation.

Both models share the same Transformer backbone (same size, same optimiser,
same number of updates). The only differences are the attention mask
(causal vs. bidirectional) and the training objective:
  AR : next-token cross-entropy.
  MDM: masked diffusion NELBO with linear schedule (LLaDA / MDLM),
       L = E_t[ (1/t) * sum_i 1[x_t^i = M] * -log p(x_0^i | x_t) ] / L.

Tasks (every output is machine-checked, so results are exact, not judged):
  T1 unconditional generation   -> fraction of valid equations (a+b == c)
  T2 completion   "aa+bb=???"   -> accuracy of c on held-out pairs
  T3 infilling    "??+bb=ccc"   -> accuracy of a on held-out pairs
       MDM: native (mask the span).  AR: must score all 100 candidates.
Also: MDM accuracy vs. number of sampling steps, low-confidence vs. random remasking.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from style import BLUE, CORAL, FIG_DIR, GREY, plt

SEED = 0
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------------------------------------------------------------- data
CHARS = list("0123456789+=")
MASK, BOS = len(CHARS), len(CHARS) + 1
VOCAB = len(CHARS) + 2
L = 9  # "aa+bb=ccc"
stoi = {c: i for i, c in enumerate(CHARS)}


def fmt(a: int, b: int) -> str:
    return f"{a:02d}+{b:02d}={a + b:03d}"


def encode(s: str) -> list[int]:
    return [stoi[c] for c in s]


def decode(ids) -> str:
    return "".join(CHARS[i] if i < len(CHARS) else "_" for i in ids)


def is_valid(s: str) -> bool:
    if len(s) != L or s[2] != "+" or s[5] != "=":
        return False
    parts = (s[:2], s[3:5], s[6:])
    if not all(p.isdigit() for p in parts):
        return False
    return int(parts[0]) + int(parts[1]) == int(parts[2])


pairs = [(a, b) for a in range(100) for b in range(100)]
random.shuffle(pairs)
n_test = len(pairs) // 5
test_pairs, train_pairs = pairs[:n_test], pairs[n_test:]
train_set = {fmt(a, b) for a, b in train_pairs}
X_train = torch.tensor([encode(fmt(a, b)) for a, b in train_pairs])
EVAL_PAIRS = test_pairs[:1000]


# ---------------------------------------------------------------- model
class TinyTransformer(nn.Module):
    def __init__(self, d=128, layers=4, heads=4, causal=False):
        super().__init__()
        self.causal = causal
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB)

    def forward(self, x):
        h = self.tok(x) + self.pos[: x.size(1)]
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), device=x.device) if self.causal else None
        return self.head(self.ln(self.enc(h, mask=mask, is_causal=self.causal)))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- objectives
def loss_ar(model, x0):
    inp = torch.cat([torch.full((x0.size(0), 1), BOS, device=x0.device), x0[:, :-1]], 1)
    logits = model(inp)
    return F.cross_entropy(logits.reshape(-1, VOCAB), x0.reshape(-1))


def loss_mdm(model, x0, eps=1e-3):
    B = x0.size(0)
    t = torch.rand(B, 1, device=x0.device) * (1 - eps) + eps
    is_masked = torch.rand(B, L, device=x0.device) < t
    xt = torch.where(is_masked, torch.full_like(x0, MASK), x0)
    logits = model(xt)
    ce = F.cross_entropy(logits.reshape(-1, VOCAB), x0.reshape(-1), reduction="none").view(B, L)
    return ((ce * is_masked) / t).sum() / (B * L)


def train(model, objective, steps=6000, bs=256, lr=1e-3):
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    X = X_train.to(DEVICE)
    hist = []
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, X.size(0), (bs,), device=DEVICE)
        loss = objective(model, X[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0:
            hist.append((step, loss.item()))
    model.eval()
    return hist, time.time() - t0


# ---------------------------------------------------------------- samplers
@torch.no_grad()
def mdm_sample(model, x, steps, remasking="low_confidence", greedy=True, temperature=1.0):
    """Iterative unmasking. `x` contains MASK at the positions to generate.
    Every row must have the same number of masked positions."""
    x = x.clone().to(DEVICE)
    n0 = (x[0] == MASK).sum().item()
    for k in range(steps):
        still = x == MASK
        n_now = still[0].sum().item()
        n_after = math.floor(n0 * (1 - (k + 1) / steps))
        n_commit = n_now - n_after
        if n_commit <= 0:
            continue
        logits = model(x)
        logits[..., MASK] = -float("inf")
        logits[..., BOS] = -float("inf")
        probs = F.softmax(logits / temperature, -1)
        pred = probs.argmax(-1) if greedy else torch.distributions.Categorical(probs).sample()
        if remasking == "low_confidence":
            score = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        else:  # random remasking = the exact reverse process (up to greedy decoding)
            score = torch.rand(x.shape, device=x.device)
        score = score.masked_fill(~still, -float("inf"))
        chosen = score.topk(n_commit, dim=-1).indices
        x.scatter_(1, chosen, pred.gather(1, chosen))
    return x.cpu()


@torch.no_grad()
def ar_generate(model, prefix: torch.Tensor, greedy=True):
    x = torch.cat([torch.full((prefix.size(0), 1), BOS), prefix], 1).to(DEVICE)
    while x.size(1) < L + 1:
        logits = model(x)[:, -1]
        logits[:, MASK] = -float("inf")
        logits[:, BOS] = -float("inf")
        nxt = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        x = torch.cat([x, nxt[:, None]], 1)
    return x[:, 1:].cpu()


@torch.no_grad()
def ar_loglik(model, X):
    X = X.to(DEVICE)
    inp = torch.cat([torch.full((X.size(0), 1), BOS, device=DEVICE), X[:, :-1]], 1)
    logp = F.log_softmax(model(inp), -1)
    return logp.gather(-1, X.unsqueeze(-1)).squeeze(-1).sum(1).cpu()


# ---------------------------------------------------------------- tasks
def task_unconditional(gen_fn, n=2000):
    samples = [decode(r) for r in gen_fn(n)]
    valid = [s for s in samples if is_valid(s)]
    return {
        "valid": len(valid) / n,
        "novel_valid": sum(s not in train_set for s in valid) / n,  # valid and never seen in training
        "unique": len(set(samples)) / n,
    }


def completion_inputs():
    X = torch.tensor([encode(fmt(a, b)) for a, b in EVAL_PAIRS])
    return X


def acc(out, X):
    return (out == X).all(1).float().mean().item()


def run():
    mdm = TinyTransformer(causal=False)
    ar = TinyTransformer(causal=True)
    print(f"device={DEVICE}  params per model={n_params(mdm):,}  train={len(train_pairs)}  test={len(test_pairs)}")

    hist_ar, sec_ar = train(ar, loss_ar)
    print(f"AR  trained in {sec_ar:.0f}s, final loss {hist_ar[-1][1]:.4f}")
    hist_mdm, sec_mdm = train(mdm, loss_mdm)
    print(f"MDM trained in {sec_mdm:.0f}s, final loss {hist_mdm[-1][1]:.4f}")

    X = completion_inputs()
    R: dict = {"params": n_params(mdm), "train_seconds": {"ar": sec_ar, "mdm": sec_mdm},
               "hist_ar": hist_ar, "hist_mdm": hist_mdm}

    # T1 unconditional (stochastic sampling)
    R["T1_ar"] = task_unconditional(lambda n: ar_generate(ar, torch.empty(n, 0, dtype=torch.long), greedy=False))
    R["T1_mdm"] = task_unconditional(
        lambda n: mdm_sample(mdm, torch.full((n, L), MASK), steps=L, greedy=False, remasking="random"))

    # T2 completion: aa+bb= -> ccc
    out_ar = ar_generate(ar, X[:, :6])
    R["T2_ar"] = acc(out_ar, X)
    Xm = X.clone(); Xm[:, 6:] = MASK
    R["T2_mdm"] = acc(mdm_sample(mdm, Xm, steps=3), X)

    # T3 infilling: ??+bb=ccc -> aa
    Xi = X.clone(); Xi[:, :2] = MASK
    t0 = time.time()
    R["T3_mdm"] = acc(mdm_sample(mdm, Xi, steps=2), X)
    R["T3_mdm_seconds"] = time.time() - t0
    t0 = time.time()
    best = []
    for row in X:  # AR: score all 100 candidates for the missing prefix
        cands = row.repeat(100, 1)
        cands[:, 0] = torch.arange(100) // 10
        cands[:, 1] = torch.arange(100) % 10
        best.append(cands[ar_loglik(ar, cands).argmax()])
    R["T3_ar_scoring"] = acc(torch.stack(best), X)
    R["T3_ar_seconds"] = time.time() - t0

    # Steps sweep on the full sequence-level infilling of the answer (T2) and both operands
    sweep = {}
    for remask in ("low_confidence", "random"):
        sweep[remask] = {}
        for steps in (1, 2, 3):
            Xm = X.clone(); Xm[:, 6:] = MASK
            sweep[remask][steps] = acc(mdm_sample(mdm, Xm, steps=steps, remasking=remask), X)
    R["T2_steps_sweep"] = sweep

    RESULTS.write_text(json.dumps(R, indent=2))
    report(R)


RESULTS = Path(__file__).with_name("e3_results.json")
TEX_DIR = FIG_DIR.parent / "generated"


def report(R):
    """Figure + LaTeX macros for the primer (re-run with --report-only)."""
    sweep = R["T2_steps_sweep"]
    fig, ax = plt.subplots(figsize=(3.6, 2.3))

    def ema(v, k=0.85):
        out, m = [], v[0]
        for x in v:
            m = k * m + (1 - k) * x
            out.append(m)
        return out

    for key, c, lab in (("hist_ar", BLUE, "AR (next-token cross-entropy)"), ("hist_mdm", CORAL, "MDM (masked diffusion NELBO)")):
        s_, l_ = zip(*R[key])
        ax.plot(s_, l_, color=c, lw=0.6, alpha=0.25)
        ax.plot(s_, ema(l_), color=c, lw=1.4, label=lab)
    ax.set(xlabel="training updates", ylabel="training loss", ylim=(0.8, 2.2), xlim=(0, 6000))
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e3_mdm_vs_ar.pdf")

    pct = lambda v: f"{100 * v:.1f}"
    g = lambda d, k: d[str(k)] if str(k) in d else d[k]
    macros = {
        "EparamsM": f"{R['params'] / 1e6:.2f}",
        "EtOneAR": pct(R["T1_ar"]["valid"]), "EtOneMDM": pct(R["T1_mdm"]["valid"]),
        "EtOneNovAR": pct(R["T1_ar"]["novel_valid"]), "EtOneNovMDM": pct(R["T1_mdm"]["novel_valid"]),
        "EtTwoAR": pct(R["T2_ar"]), "EtTwoMDM": pct(R["T2_mdm"]),
        "EtThreeAR": pct(R["T3_ar_scoring"]), "EtThreeMDM": pct(R["T3_mdm"]),
        "EtThreeSecAR": f"{R['T3_ar_seconds']:.2f}", "EtThreeSecMDM": f"{R['T3_mdm_seconds']:.2f}",
        "EtThreeSpeedup": f"{R['T3_ar_seconds'] / R['T3_mdm_seconds']:.0f}",
        "EstepOne": pct(g(sweep["low_confidence"], 1)),
        "EstepTwoLC": pct(g(sweep["low_confidence"], 2)), "EstepTwoRand": pct(g(sweep["random"], 2)),
    }
    TEX_DIR.mkdir(exist_ok=True)
    (TEX_DIR / "e3_numbers.tex").write_text(
        "% generated by experiments/day01/e3_tiny_mdm_vs_ar.py -- do not edit\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print({k: v for k, v in macros.items()})

if __name__ == "__main__":
    import sys

    report(json.loads(RESULTS.read_text())) if "--report-only" in sys.argv else run()
