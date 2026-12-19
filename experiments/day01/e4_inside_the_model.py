"""E4 — Looking inside a trained masked diffusion model.

Trains (or loads) the E3 MDM and produces four figures for the primer:
  e4_token_embeddings.pdf   PCA of the learned token-embedding matrix E (token space -> R^d)
  e4_latent_space.pdf       PCA of last-layer hidden states (latent embeddings) at answer positions
  e4_trajectory.pdf         step-by-step sampling: deterministic (greedy + low-confidence) vs stochastic
  e4_diversity.pdf          infilling '??+??=100': greedy (one answer) vs temperature sampling (many answers)

Run:  caffeinate -i uv run python e4_inside_the_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from e3_tiny_mdm_vs_ar import (CHARS, DEVICE, L, MASK, TinyTransformer, decode, encode, fmt, is_valid,
                               mdm_sample, train)
from e3b_mdm_compute_scaling import loss_mdm_stratified
from style import BLUE, BLUE_D, CORAL, FIG_DIR, GREEN, GREY, GREY_D, MINT_D, PASTEL10_CMAP, PASTEL_BLUES, PINK_D, plt

CKPT = Path(__file__).resolve().parents[2] / "checkpoints" / "e4_mdm.pt"
TOKENS = CHARS + ["[M]"]


def get_model():
    model = TinyTransformer(causal=False)
    if CKPT.exists():
        model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    else:
        torch.manual_seed(0)
        train(model, loss_mdm_stratified)
        CKPT.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), CKPT)
    return model.to(DEVICE).eval()


def pca2(X):
    X = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:2].T, (S[:2] ** 2) / (S ** 2).sum()


@torch.no_grad()
def hidden(model, x):
    """Last-layer hidden states (after final LayerNorm), shape (B, L, d)."""
    h = model.tok(x) + model.pos[: x.size(1)]
    return model.ln(model.enc(h))


def fig_token_embeddings(model):
    E = model.tok.weight.detach().cpu().numpy()[: len(TOKENS)]
    Z, var = pca2(E)
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for i, tok in enumerate(TOKENS):
        c = BLUE if tok.isdigit() else (CORAL if tok == "[M]" else GREEN)
        ax.scatter(*Z[i], color=c, s=22, zorder=3)
        ax.annotate(tok, Z[i], xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set(xlabel=f"PC 1 ({100 * var[0]:.0f}% var.)", ylabel=f"PC 2 ({100 * var[1]:.0f}% var.)",
           title=r"Token embeddings: rows of $E\in\mathbb{R}^{14\times 128}$")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e4_token_embeddings.pdf")


def fig_latent(model):
    pairs = [(a, b) for a in range(100) for b in range(100)]
    X = torch.tensor([encode(fmt(a, b)) for a, b in pairs])
    X[:, 6:] = MASK  # answer fully masked: the model must "compute" it
    H = torch.cat([hidden(model, X[i:i + 2000].to(DEVICE)).cpu() for i in range(0, len(X), 2000)])
    s = np.array([a + b for a, b in pairs])

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
    Z, var = pca2(H[:, 8].numpy())  # position of the units digit
    sc = ax[0].scatter(Z[:, 0], Z[:, 1], c=s % 10, cmap=PASTEL10_CMAP, vmin=-0.5, vmax=9.5, s=4, alpha=0.95, rasterized=True)
    ax[0].set(title="(a) Units position, coloured by $(a+b)\\,\\mathrm{mod}\\,10$",
              xlabel=f"PC 1 ({100 * var[0]:.0f}%)", ylabel=f"PC 2 ({100 * var[1]:.0f}%)")
    cb = fig.colorbar(sc, ax=ax[0], ticks=range(10), fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=7)

    Z, var = pca2(H[:, 6].numpy())  # position of the hundreds digit
    carry = s >= 100
    ax[1].scatter(Z[~carry, 0], Z[~carry, 1], s=3, color=BLUE, alpha=0.9, label="$a+b<100$", rasterized=True)
    ax[1].scatter(Z[carry, 0], Z[carry, 1], s=3, color=CORAL, alpha=0.9, label=r"$a+b\geq 100$", rasterized=True)
    ax[1].set(title="(b) Hundreds position, coloured by carry",
              xlabel=f"PC 1 ({100 * var[0]:.0f}%)", ylabel=f"PC 2 ({100 * var[1]:.0f}%)")
    ax[1].legend(frameon=False, markerscale=3, loc="best")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e4_latent_space.pdf")


@torch.no_grad()
def trace(model, x, steps, remasking, greedy, temperature=1.0, seed=0):
    """Re-implementation of mdm_sample that records every intermediate state and confidence."""
    torch.manual_seed(seed)
    x = x.clone().to(DEVICE)
    n0 = (x[0] == MASK).sum().item()
    states, confs, order = [x[0].cpu().tolist()], [], np.full(L, -1)
    for k in range(steps):
        still = x == MASK
        n_commit = still[0].sum().item() - int(n0 * (1 - (k + 1) / steps))
        logits = model(x)
        logits[..., MASK] = -float("inf")
        logits[..., MASK + 1] = -float("inf")
        probs = F.softmax(logits / temperature, -1)
        pred = probs.argmax(-1) if greedy else torch.distributions.Categorical(probs).sample()
        conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        score = conf if remasking == "low_confidence" else torch.rand(x.shape, device=x.device)
        score = score.masked_fill(~still, -float("inf"))
        chosen = score.topk(n_commit, dim=-1).indices
        x.scatter_(1, chosen, pred.gather(1, chosen))
        for i in chosen[0].tolist():
            order[i] = k
        confs.append(conf[0].cpu().numpy())
        states.append(x[0].cpu().tolist())
    return states, confs, order


def fig_trajectory(model):
    start = torch.full((1, L), MASK)
    panels = [("(a) Deterministic: greedy + low-confidence", dict(remasking="low_confidence", greedy=True)),
              ("(b) Stochastic: sampling + random remasking", dict(remasking="random", greedy=False, seed=3))]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    cmap = PASTEL_BLUES
    for ax, (title, kw) in zip(axes, panels):
        states, confs, order = trace(model, start, steps=L, **kw)
        for r, st in enumerate(states):
            for c, tok in enumerate(st):
                masked = tok == MASK
                committed_now = r > 0 and order[c] == r - 1
                face = "white" if masked else (cmap(0.3 + 0.7 * confs[r - 1][c]) if committed_now else "0.93")
                ax.add_patch(plt.Rectangle((c, -r), 1, -1, facecolor=face, edgecolor="0.8", lw=0.4))
                ax.text(c + 0.5, -r - 0.5, "·" if masked else TOKENS[tok], ha="center", va="center",
                        fontsize=7, color="0.6" if masked else ("#1F2A3A" if committed_now else "0.35"))
        ax.set(xlim=(0, L), ylim=(-len(states), 0), title=title)
        ax.set_yticks([-r - 0.5 for r in range(len(states))], [f"$t={1 - r / L:.2f}$" for r in range(len(states))])
        ax.set_xticks([c + 0.5 for c in range(L)], range(1, L + 1))
        ax.set_xlabel("position")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, labelsize=6.5)
        print(title, "->", decode(states[-1]), "valid:", is_valid(decode(states[-1])))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e4_trajectory.pdf")


def fig_diversity(model, n=3000):
    X = torch.tensor([encode("00+00=100")] * n)
    X[:, :5] = torch.tensor(encode("00+00"))
    X[:, [0, 1, 3, 4]] = MASK  # ??+??=100
    greedy = decode(mdm_sample(model, X[:1], steps=4)[0])
    res = {}
    for T in (0.5, 1.0, 1.5):
        torch.manual_seed(0)
        out = [decode(r) for r in mdm_sample(model, X, steps=4, remasking="random", greedy=False, temperature=T)]
        a = [int(s[:2]) for s in out if is_valid(s)]
        res[T] = {"valid": len(a) / n, "distinct_valid": len(set(a)), "a": a}
        print(f"T={T}: valid {len(a) / n:.3f}, distinct valid answers {len(set(a))} / 99")
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.7, 1]})
    # (a) where the samples fall: valid answers a = 1..99 grouped in decades, as % of valid samples
    a = np.array(res[1.0]["a"])
    edges = np.arange(0, 101, 10)
    share = 100 * np.histogram(a, bins=edges)[0] / len(a)
    uniform = 100 * np.array([len(range(max(lo, 1), min(lo + 10, 100))) for lo in edges[:-1]]) / 99
    centres = edges[:-1] + 5
    ax[0].bar(centres, share, width=8.6, color=CORAL, label=r"sampling, $T=1$")
    ax[0].step(edges, np.r_[uniform, uniform[-1]], where="post", color=GREY_D, lw=1.0, ls="--",
               label="uniform over the 99 answers")
    g = int(greedy[:2])
    top = share[g // 10]
    ax[0].annotate(f"greedy decoding:\nalways {greedy}", xy=(g, top + 0.3), xytext=(g, top + 4.2), ha="center",
                   fontsize=7.5, color=BLUE_D, arrowprops=dict(arrowstyle="-|>", color=BLUE_D, lw=1.0))
    ax[0].set(xlabel="first operand $a$ (decade)", ylabel="valid samples (%)", xlim=(0, 100), ylim=(0, 19),
              xticks=edges)
    ax[0].set_title("(a) Which answer to ??+??=100 is produced?", fontsize=9)
    ax[0].legend(frameon=False, loc="upper right", fontsize=7.5, handlelength=1.6)
    # (b) validity falls with temperature while diversity is already saturated
    Ts = list(res)
    vals = [100 * res[T]["valid"] for T in Ts]
    ax[1].plot(Ts, vals, color=BLUE_D, lw=1.4, marker="o", ms=5, mfc=BLUE, mec=BLUE_D)
    for T, v in zip(Ts, vals):
        ax[1].annotate(f"{v:.1f}%", (T, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    d = {res[T]["distinct_valid"] for T in Ts}
    note = f"{d.pop()}/99 distinct valid\nanswers at every $T$" if len(d) == 1 else ""
    ax[1].text(0.05, 0.08, note, transform=ax[1].transAxes, fontsize=7.5, color=MINT_D)
    ax[1].set(xlabel="temperature $T$", ylabel="valid samples (%)", xticks=Ts, xlim=(0.3, 1.7), ylim=(80, 101))
    ax[1].set_title("(b) Validity vs. temperature", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e4_diversity.pdf")
    return {str(T): {k: v for k, v in r.items() if k != "a"} for T, r in res.items()} | {"greedy": greedy}


if __name__ == "__main__":
    import sys
    m = get_model()
    if "--diversity-only" in sys.argv:
        div = fig_diversity(m)
        Path(__file__).with_name("e4_results.json").write_text(json.dumps(div, indent=2))
        raise SystemExit
    fig_token_embeddings(m)
    fig_latent(m)
    fig_trajectory(m)
    div = fig_diversity(m)
    Path(__file__).with_name("e4_results.json").write_text(json.dumps(div, indent=2))
