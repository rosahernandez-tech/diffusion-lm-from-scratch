"""Shared matplotlib style for publication-quality figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Pastel palette (baby blue, baby pink, mint, baby yellow, lavender).
# Line/fill colours are pastel; *_D variants are deeper tones of the same hue, used only for text.
BLUE = "#8EB8E5"     # baby blue
CORAL = "#F2A7B8"    # baby pink (name kept for compatibility)
GREEN = "#8FD5B5"    # mint
YELLOW = "#F5D77A"   # baby yellow
LAVENDER = "#C3B1E1"
GREY = "#B8B8C2"
BLUE_D, PINK_D, MINT_D, GREY_D = "#4F7FB0", "#C25C78", "#3F9A73", "#6E6E7A"
PASTEL10 = ["#8EB8E5", "#F2A7B8", "#8FD5B5", "#F5D77A", "#C3B1E1",
            "#F7C59F", "#9ED9E0", "#E3B5D3", "#C9E4A6", "#D4C4B0"]

from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

PASTEL_BLUES = LinearSegmentedColormap.from_list("pastel_blues", ["#FFFFFF", "#DCEAF7", "#8EB8E5", "#5E8FC4"])
PASTEL10_CMAP = ListedColormap(PASTEL10, name="pastel10")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 1.8,
    "axes.edgecolor": "#9A9AA5",
    "xtick.color": "#55555F",
    "ytick.color": "#55555F",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

FIG_DIR = __import__("pathlib").Path(__file__).resolve().parents[2] / "primer" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
