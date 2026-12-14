import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
t = pd.read_csv(src, index_col=0)
t.columns = t.columns.astype(int)
INK, BODY, FAINT, GRID = "#1F2933", "#52606D", "#9AA5B1", "#E4E7EB"
COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
NAME = {"dollow": "Dollow", "luuq": "Luuq", "bardheere": "Bardheere", "bualle": "Bualle",
        "belet_weyne": "Belet Weyne", "bulo_burti": "Bulo Burti", "jowhar": "Jowhar"}
panels = [("Juba", ["dollow", "luuq", "bardheere", "bualle"]), ("Shabelle", ["belet_weyne", "bulo_burti", "jowhar"])]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
for ax, (river, sts) in zip(axes, panels):
    ax.axhline(100, color=FAINT, lw=1, ls=(0, (4, 3)))
    for x in (7.5, 12.5):
        ax.axvline(x, color=GRID, lw=1)
    ends = []
    for c, st in zip(COL, sts):
        y = t.loc[st] * 100
        ax.plot(y.index, y.values, color=c, lw=2, marker="o", ms=4, label=NAME[st])
        ends.append([y.iloc[-1], NAME[st], c])
    ax.set_xlim(0.5, 15.1); ax.set_ylim(60, 110)
    ax.set_xticks(range(1, 16))
    ax.set_yticks(range(60, 111, 10)); ax.set_yticklabels([f"{v}%" for v in range(60, 111, 10)])
    ax.set_title(river, loc="left", color=INK, fontsize=12, fontweight="bold", pad=22)
    ax.text(4, 111.2, "activation: days 1 to 7", color=BODY, ha="center", fontsize=8.5)
    ax.text(10, 111.2, "readiness: days 8 to 12", color=BODY, ha="center", fontsize=8.5)
    ax.set_xlabel("days ahead", color=BODY)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(FAINT); ax.tick_params(colors=BODY, length=0)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
axes[0].set_ylabel("forecast as % of the reanalysis, same day", color=BODY)
fig.suptitle("GloFAS v5 forecast against the v5 reanalysis, by days ahead", x=0.012, ha="left", color=INK, fontsize=13.5, fontweight="bold", y=0.985)
fig.text(0.012, 0.915, "Deyr (October to December), 2005 to 2023. Median over the days when the reanalysis was at or over half the station's trigger level. Forecast = ensemble median of the reforecast.",
         color=BODY, fontsize=8.8, ha="left")
fig.subplots_adjust(left=0.07, right=0.985, top=0.78, bottom=0.11, wspace=0.22)
fig.savefig(out, dpi=170, facecolor="white")
print("saved", out)
