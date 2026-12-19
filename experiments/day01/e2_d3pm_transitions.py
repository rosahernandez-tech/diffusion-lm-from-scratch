"""E2 — D3PM transition matrices (Austin et al., 2021).

Builds uniform and absorbing-state transition matrices Q_t, computes the
cumulative product Qbar_t, and checks numerically that the closed-form posterior
    q(x_{t-1} | x_t, x_0) = (x_t Q_t^T  ⊙  x_0 Qbar_{t-1}) / (x_0 Qbar_t x_t^T)
matches brute-force Bayes' rule.
"""

import numpy as np

from style import FIG_DIR, PASTEL_BLUES, plt

K, T = 6, 10  # K = 5 real tokens + 1 mask token (index K-1) for the absorbing case
betas = 1.0 / (T - np.arange(1, T + 1) + 1)  # beta_t = 1/(T-t+1): reaches full noise at t=T


def Q_uniform(b):
    return (1 - b) * np.eye(K) + b * np.ones((K, K)) / K


def Q_absorbing(b):
    Q = (1 - b) * np.eye(K)
    Q[:, K - 1] += b
    return Q


def cumulative(Qfun):
    out, acc = [np.eye(K)], np.eye(K)
    for b in betas:
        acc = acc @ Qfun(b)
        out.append(acc)
    return out  # out[t] = Qbar_t, t = 0..T


def posterior_closed(Qfun, Qbar, t, x0, xt):
    e0, et = np.eye(K)[x0], np.eye(K)[xt]
    num = (et @ Qfun(betas[t - 1]).T) * (e0 @ Qbar[t - 1])
    return num / (e0 @ Qbar[t] @ et)


def posterior_bayes(Qfun, Qbar, t, x0, xt):
    # p(x_{t-1}=j | x_t, x_0) ∝ q(x_t | x_{t-1}=j) q(x_{t-1}=j | x_0)
    p = np.array([Qfun(betas[t - 1])[j, xt] * Qbar[t - 1][x0, j] for j in range(K)])
    return p / p.sum()


results = {}
for name, Qf in [("uniform", Q_uniform), ("absorbing", Q_absorbing)]:
    Qbar = cumulative(Qf)
    max_err = 0.0
    for t in range(1, T + 1):
        for x0 in range(K - 1):
            for xt in range(K):
                if (np.eye(K)[x0] @ Qbar[t])[xt] < 1e-12:
                    continue  # impossible observation
                max_err = max(max_err, np.abs(posterior_closed(Qf, Qbar, t, x0, xt)
                                              - posterior_bayes(Qf, Qbar, t, x0, xt)).max())
    results[name] = Qbar
    print(f"{name:9s}: max |closed-form - Bayes| = {max_err:.2e};  row of Qbar_T = {np.round(Qbar[T][0], 3)}")

# absorbing posterior when x_t = MASK: either still masked or already x_0
Qbar = results["absorbing"]
t = 5
p = posterior_closed(Q_absorbing, Qbar, t, x0=2, xt=K - 1)
print(f"absorbing, t={t}, x_t=MASK, x_0=2 -> q(x_{{t-1}}) = {np.round(p, 3)}  (mass only on x_0 and MASK)")

fig, axes = plt.subplots(2, 3, figsize=(6.4, 4.0))
labels = [str(i) for i in range(K - 1)] + ["M"]
for r, name in enumerate(["uniform", "absorbing"]):
    for c, t in enumerate([1, T // 2, T]):
        ax = axes[r, c]
        ax.imshow(results[name][t], cmap=PASTEL_BLUES, vmin=0, vmax=1)
        ax.set_xticks(range(K), labels if name == "absorbing" else range(K))
        ax.set_yticks(range(K), labels if name == "absorbing" else range(K))
        ax.grid(False)
        ax.set_title(rf"{name}, $\bar Q_{{{t}}}$")
        if c == 0:
            ax.set_ylabel("$x_0$")
        if r == 1:
            ax.set_xlabel("$x_t$")
fig.tight_layout()
fig.savefig(FIG_DIR / "e2_d3pm_qbar.pdf")
