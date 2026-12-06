"""
Chart for the inflation slide: test period 2020-2025, actual vs "no change" vs no-fit rule vs Lasso.
Uses the same data and walk-forward as model_draft.py (snapshot data up to 2025-12).
Run:  E:\\Claude\\.venv\\Scripts\\python.exe make_slide_chart.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "model_draft.py"
g = {"__file__": str(SRC), "__name__": "head"}
exec(SRC.read_text(encoding="utf-8").split("# ------------------------------------------------------------------ run")[0], g)
F, ALL, TASKS, wf, scaled = g["F"], g["ALL"], g["TASKS"], g["walk_forward"], g["scaled"]

df = F.copy()
df["y"] = TASKS["T1_inflation"]["y"]
df = df.dropna(subset=ALL + ["y"])
p_lasso = wf(df, ALL, lambda: scaled(Lasso(alpha=0.1468, max_iter=50000)), 1, "2020-01-01", "2025-12-31", "persistence")
y = df.loc[p_lasso.index, "y"]
rule = df.loc[y.index, "rule_pred"]

PURPLE, GREEN, GREY = "#57068C", "#2E8B57", "#9A9A9A"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=95)
ax.plot(y.index, y, color="black", lw=2.2, label="Actual")
ax.axhline(0, color=GREY, ls="--", lw=1.5, label='"No change" baseline')
ax.plot(y.index, rule, color=GREEN, lw=1.6, alpha=0.9, label="No-fit base-effect rule")
ax.plot(y.index, p_lasso, color=PURPLE, lw=2.0, label="Lasso (base effect + oil)")
ax.set_ylabel("Change in inflation (points)")
ax.set_title("Next-month inflation change, test period 2020-2025", fontsize=14, loc="left")
ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
out = HERE / "slide_inflation_test.png"
plt.savefig(out)
print(out, out.stat().st_size, "bytes")
