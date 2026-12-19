"""E1 — Forward process of masked diffusion.

(a) Masking schedules alpha_t (probability a token is still clean at time t).
(b) Monte Carlo check: E[#masked tokens] = (1 - alpha_t) L, and with the linear
    schedule the 1/t-weighted count is constant (= L): every noise level
    contributes equally to the training signal in expectation.
"""

import numpy as np

from style import BLUE, CORAL, GREEN, GREY_D, FIG_DIR, plt

rng = np.random.default_rng(0)
L, N = 64, 20_000
ts = np.linspace(0.02, 1.0, 50)

schedules = {
    r"linear  $\alpha_t = 1-t$": lambda t: 1 - t,
    r"cosine  $\alpha_t = \cos(\pi t/2)$": lambda t: np.cos(np.pi * t / 2),
    r"geometric  $\alpha_t = \exp(-5t)$": lambda t: np.exp(-5 * t),
}

masked_mean, weighted_mean = [], []
for t in ts:
    masks = rng.random((N, L)) < t  # linear schedule: mask prob = t
    k = masks.sum(1)
    masked_mean.append(k.mean())
    weighted_mean.append((k / t).mean())

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
for (name, f), c in zip(schedules.items(), [BLUE, CORAL, GREEN]):
    ax[0].plot(ts, f(ts), color=c, label=name)
ax[0].set(xlabel="$t$", ylabel=r"$\alpha_t$", title="(a) Masking schedules")
ax[0].legend(frameon=False, loc="lower left")

ax[1].plot(ts, masked_mean, color=BLUE, label=r"$\mathbb{E}[\#\mathrm{masked}]$ (MC)")
ax[1].plot(ts, ts * L, "--", color=GREY_D, lw=0.9, label=r"$tL$ (theory)")
ax[1].plot(ts, weighted_mean, color=CORAL, label=r"$\mathbb{E}[\#\mathrm{masked}]/t$")
ax[1].set(xlabel="$t$", ylabel="tokens", title=f"(b) Linear schedule, $L={L}$")
ax[1].legend(frameon=False)
fig.savefig(FIG_DIR / "e1_forward_process.pdf")

err = np.max(np.abs(np.array(masked_mean) - ts * L)) / L
print(f"max relative deviation of E[#masked] from tL: {err:.4f}")
print(f"weighted count: mean {np.mean(weighted_mean):.2f} (L = {L}), std across t {np.std(weighted_mean):.2f}")

sentence = "Compute the definite integral of x times e to the x from 0 to 1".split()
r = np.random.default_rng(3)
for t in (0.25, 0.5, 0.75, 1.0):
    print(f"t={t:.2f}: " + " ".join("[M]" if r.random() < t else w for w in sentence))

# Check of the identity used in Proposition (masked diffusion = AO-ARM):
#   C(L,k) * \int_0^1 t^(k-1) (1-t)^(L-k) dt = 1/k   for k = 1..L
from math import comb

from scipy.integrate import quad  # noqa: E402

Lb = 9
errs = [abs(comb(Lb, k) * quad(lambda t: t ** (k - 1) * (1 - t) ** (Lb - k), 0, 1)[0] - 1 / k) for k in range(1, Lb + 1)]
print(f"AO-ARM identity, L={Lb}: max |C(L,k) B(k,L-k+1) - 1/k| = {max(errs):.1e}")
