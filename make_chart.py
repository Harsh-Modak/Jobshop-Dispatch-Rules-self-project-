import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = pd.read_csv("table_F1.csv")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
sweep = ["SPT", "AGE0.02", "AGE0.05", "AGE0.1", "AGE0.2", "AGE0.5", "AGE1.0", "AGE2.0"]
titles = {"none": "No breakdowns", "mtbf40": "Breakdowns, MTBF 40 h", "mtbf20": "Breakdowns, MTBF 20 h"}
# label offsets (dx, dy in points) per panel to avoid collisions
lab = {
 "none":   {"SPT": (6, 0, "SPT"), "AGE0.1": (8, 3, "SPT + aging 0.1"), "EDD": (4, 9, "EDD"), "CR": (-4, 9, "CR"),
            "FIFO": (6, -10, "FIFO"), "LIN_mix": (-8, -12, "learned (balanced)"), "LIN_mean": (-6, 8, "learned (mean only)")},
 "mtbf40": {"SPT": (-8, 4, "SPT"), "AGE0.1": (-8, -3, "SPT + aging 0.1"), "EDD": (-6, 14, "EDD, FIFO"), "CR": (6, 4, "CR"),
            "LIN_mix": (-8, -14, "learned (balanced)"), "LIN_mean": (-8, 6, "learned (mean only)")},
 "mtbf20": {"SPT": (-8, 4, "SPT"), "AGE0.1": (-8, -3, "SPT + aging 0.1"), "EDD": (-4, 14, "EDD, FIFO"), "CR": (6, 4, "CR"),
            "LIN_mix": (-8, -14, "learned (balanced)"), "LIN_mean": (-8, 6, "learned (mean only)")},
}
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=150)
for ax, b in zip(axes, ["none", "mtbf40", "mtbf20"]):
    s = t[t.breakdown == b].set_index("rule")
    ax.plot(s.loc[sweep, "mean_tard"], s.loc[sweep, "max_tard"], "-", color=BLUE, lw=2, zorder=2)
    ax.scatter(s.loc[sweep, "mean_tard"], s.loc[sweep, "max_tard"], s=46, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    for r in ("LIN_mix", "LIN_mean"):
        ax.scatter(s.loc[r, "mean_tard"], s.loc[r, "max_tard"], s=70, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=4)
    for r in ("EDD", "CR", "FIFO"):
        ax.scatter(s.loc[r, "mean_tard"], s.loc[r, "max_tard"], s=46, color=GRAY, edgecolor="white", linewidth=1.5, zorder=3)
    for r, (dx, dy, text) in lab[b].items():
        ax.annotate(text, (s.loc[r, "mean_tard"], s.loc[r, "max_tard"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, color=INK, ha="right" if dx < 0 else "left", va="center")
    ax.set_title(titles[b], fontsize=11, color=INK, loc="left", pad=8)
    ax.set_xlabel("Mean tardiness (h)", fontsize=9.5, color=MUTED); ax.set_ylim(0, 200)
    ax.grid(color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#cfcfcf")
    ax.tick_params(colors=MUTED, labelsize=9)
    xmax = s.mean_tard.max(); ax.set_xlim(0, xmax * 1.22)
axes[0].set_ylabel("Worst-case tardiness (h), mean of per-run maxima", fontsize=9.5, color=MUTED)
fig.suptitle("Aging buys back SPT's worst case at a cost in mean tardiness; the learned rule sits slightly below the aging curve",
             fontsize=12.5, color=INK, x=0.01, ha="left", y=0.995)
fig.text(0.01, 0.01, "30 held-out synthetic shops, 10 seeds each, 10% rush orders, estimate noise 0.25. Lower left is better. "
         "Blue: SPT with aging, rate 0 to 2. Orange: learned linear rule. Gray: baselines.", fontsize=8.5, color=MUTED, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig("frontier.png", facecolor="white"); print("saved")
