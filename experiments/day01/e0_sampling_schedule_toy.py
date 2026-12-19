"""Toy illustration of masked-diffusion sampling (no neural network).

The "denoiser" is an oracle that knows the target sentence but returns a random
confidence for each position. This shows only the *sampling schedule*:
start fully masked, and at each step commit the most confident predictions
and re-mask the rest. Replace `oracle` with a trained model to make it real.

Run:  uv run python experiments/day01/e0_sampling_schedule_toy.py
"""

import random

TARGET = "Calcula la integral definida de x por e elevado a x entre 0 y 1".split()
MASK = "[M]"
STEPS = 5


def oracle(seq):
    """Return (prediction, confidence) for every position."""
    return [(TARGET[i], random.random()) for i in range(len(seq))]


def sample(steps=STEPS, seed=0):
    random.seed(seed)
    L = len(TARGET)
    seq = [MASK] * L
    print(f"t=1.00  {' '.join(seq)}")
    for k in range(steps, 0, -1):
        t_next = (k - 1) / steps
        preds = oracle(seq)
        masked = [i for i in range(L) if seq[i] == MASK]
        n_keep_masked = round(t_next * L)  # expected masked tokens at t_next
        # commit the most confident masked positions, leave the rest masked
        masked.sort(key=lambda i: preds[i][1], reverse=True)
        for i in masked[: len(masked) - n_keep_masked]:
            seq[i] = preds[i][0]
        print(f"t={t_next:.2f}  {' '.join(seq)}")


if __name__ == "__main__":
    sample()
