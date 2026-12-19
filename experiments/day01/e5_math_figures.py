"""E5 — Purely mathematical figures (no training).

e5_simplex_temperature.pdf  token space as vertices of the probability simplex; softmax(z/T) as T varies
e5_schedule_weights.pdf     NELBO weight w(t) = -alpha'_t / (1 - alpha_t) for several schedules
"""

import numpy as np

from style import BLUE, CORAL, FIG_DIR, GREEN, GREY, GREY_D, PINK_D, YELLOW, plt


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# ------------------------------------------------------------------ simplex + temperature
V = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # vertices = one-hot tokens
to_xy = lambda p: p @ V
z = np.array([1.0, 2.0, 0.2])  # logits of the worked example in Section 2
names = ["0", "7", "+"]

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
a = ax[0]
a.add_patch(plt.Polygon(V, closed=True, facecolor="#EEF5FC", edgecolor=BLUE, lw=0.8))
for v, n, off in zip(V, names, [(-14, -10), (4, -10), (-6, 5)]):
    a.scatter(*v, color=BLUE, s=22, zorder=4)
    a.annotate(f"$e_{{\\mathtt{{{n}}}}}$", v, xytext=off, textcoords="offset points", fontsize=9)
a.scatter(*to_xy(np.ones(3) / 3), color=GREY, s=14, zorder=4)
a.annotate("uniform\n($T\\to\\infty$)", to_xy(np.ones(3) / 3), xytext=(-44, -2), textcoords="offset points",
           fontsize=7, color=GREY_D)
Ts = np.geomspace(0.15, 30, 200)
path = np.array([to_xy(softmax(z / T)) for T in Ts])
a.plot(path[:, 0], path[:, 1], color=CORAL, lw=1.4)
for T, mk, off in ((0.5, "o", (-12, -12)), (1.0, "s", (-22, -11)), (2.0, "^", (-26, -4))):
    p = to_xy(softmax(z / T))
    a.scatter(*p, color=CORAL, marker=mk, s=20, zorder=5)
    a.annotate(f"$T={T:g}$", p, xytext=off, textcoords="offset points", fontsize=7, color=PINK_D)
a.annotate("$T\\to 0$: one-hot", V[1], xytext=(-48, -22), textcoords="offset points", fontsize=7, color=PINK_D)
a.set(aspect="equal", xlim=(-0.12, 1.12), ylim=(-0.2, 0.98), title="(a) Token space and the simplex $\\Delta^{K-1}$")
a.axis("off")

b = ax[1]
w = 0.25
for j, (T, c) in enumerate(((0.5, BLUE), (1.0, CORAL), (2.0, YELLOW))):
    b.bar(np.arange(3) + (j - 1) * w, softmax(z / T), width=w, color=c, edgecolor="white", label=f"$T={T:g}$")
b.set_xticks(range(3), names)
b.set(ylabel="$p_\\theta(v)$", title="(b) softmax$(z/T)$, $z=(1.0,\\,2.0,\\,0.2)$", ylim=(0, 1))
b.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG_DIR / "e5_simplex_temperature.pdf")

# ------------------------------------------------------------------ schedule weights
t = np.linspace(0.01, 1, 400)
schedules = {
    r"linear $\alpha_t=1-t$: $w=1/t$": 1 / t,
    r"cosine $\alpha_t=\cos(\pi t/2)$": (np.pi / 2) * np.sin(np.pi * t / 2) / (1 - np.cos(np.pi * t / 2)),
    r"quadratic $\alpha_t=1-t^2$: $w=2/t$": 2 / t,
}
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for (lab, wt), c in zip(schedules.items(), (BLUE, CORAL, GREEN)):
    ax.plot(t, wt, color=c, lw=1.3, label=lab)
ax.set(yscale="log", xlabel="$t$", ylabel=r"$w(t)=-\alpha_t'/(1-\alpha_t)$", title="NELBO weight per noise level")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG_DIR / "e5_schedule_weights.pdf")
print("ok")
