"""Table of the source parameters of our training and test sets next to the paper's, in the style of its Table I.

    python src/plots/plot_param_table.py    # writes results/figures/parameter_table.{png,pdf,svg}
Our values are the priors in src/generate/dataset.py (random_source and the window-end draw).
The paper's are from Houba et al., arXiv:2405.11340, Sec. III.B and Table I ("n/s" = not stated).
"""
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

AS = "as training"
ROWS = [
    (r"Masses $m_1 \geq m_2$, ratio $q$", r"log-uniform, $10^5$ to $10^7\ \mathrm{M}_\odot$", AS,
     r"$10^5$ to $10^7\ \mathrm{M}_\odot$ (shape n/s)", r"$m_1 = 3\cdot10^5,\ 3\cdot10^6,\ 3\cdot10^7\ \mathrm{M}_\odot$; $q = 1/3$"),
    (r"Spins $\chi_1,\ \chi_2$", "uniform, $-0.9$ to $0.9$ (aligned)", AS, "n/s", "0.5, 0.7"),
    (r"Luminosity distance $D$", "uniform, 1 to 100 Gpc", "uniform, 15 to 20 Gpc", "up to 100 Gpc (shape n/s)",
     "15 Gpc; 2nd set 15 to 20 Gpc, rest as Table I"),
    (r"Angles and phase", r"isotropic; phase uniform, $0$ to $2\pi$", AS, "n/s", r"$\phi_{\mathrm{ref}} = 0.6$; others n/s"),
    ("Window end before merger", "uniform, 5 min to 30 days", AS, "a few minutes to 1 month", "n/s"),
    ("Merger events", "250,000", "5,000", "250,000", "20,000 + 20,000 (15 to 20 Gpc)"),
    ("Windows: signal / merger-free", "2.5 million each", "50,000 each", "2.5 million each", "n/s / 20,000"),
]
HEAD = ("Parameter", "Our training set", "Our test set", "Paper: training", "Paper: test (Table I)")
X = (0.005, 0.215, 0.43, 0.575, 0.74)


def main():
    fig, ax = plt.subplots(figsize=(17, 4.9))
    ax.axis("off")
    n = len(ROWS)
    top, row_h = 0.93, 0.095
    for x, h in zip(X, HEAD):
        ax.text(x, top, h, fontsize=15, fontweight="bold", va="center", transform=ax.transAxes)
    ax.plot([0, 1], [top + 0.062, top + 0.062], color="black", lw=1.2, transform=ax.transAxes)
    ax.plot([0, 1], [top + 0.05, top + 0.05], color="black", lw=1.2, transform=ax.transAxes)
    ax.plot([0, 1], [top - 0.05, top - 0.05], color="black", lw=1.2, transform=ax.transAxes)
    for i, row in enumerate(ROWS):
        y = top - 0.13 - i * row_h
        for x, t in zip(X, row):
            ax.text(x, y, t, fontsize=13, va="center", transform=ax.transAxes)
    yb = top - 0.13 - (n - 1) * row_h - 0.055
    for y in (yb, yb - 0.012):
        ax.plot([0, 1], [y, y], color="black", lw=1.2, transform=ax.transAxes)
    ax.text(0.005, yb - 0.075, "n/s: not stated in the paper", fontsize=12, va="center", transform=ax.transAxes)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"results/figures/parameter_table.{ext}", dpi=200, facecolor="white", bbox_inches="tight")
    print("wrote results/figures/parameter_table.png")


if __name__ == "__main__":
    main()
