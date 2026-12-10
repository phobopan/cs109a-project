"""Regenerate the Milestone 4 report figures from the same pipeline as the notebook."""
import time, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from src.data import load_panel, add_lags
from src.evaluate import add_baselines, per_beach_split_three, metrics
from src.features import (build_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
                          COMPOSITION_FEATURES)
from src.model import MODELS, make_pipeline, tune_on_validation, mae_ci

start = time.time()

# --- validated categorical palette (dataviz reference instance, light mode) ---
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#d8d8d8"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white",
})

# ---------------------------------------------------------------- data
panel = load_panel()
features = build_features(add_baselines(add_lags(load_panel(min_surveys=8))))

required = ["prev_log_total_1", "beach_log_median_to_date", "log_total", "median_all"]
usable = features[required].notna().all(axis=1)
train_all, validate_all, test_all = per_beach_split_three(features)
train, validate, test = train_all & usable, validate_all & usable, test_all & usable
y = features["log_total"]
truth = features["total"]

feature_sets = {"Milestone 3 features": NUMERIC_FEATURES,
                "+ composition": NUMERIC_FEATURES + COMPOSITION_FEATURES}

def search(tr, va):
    rows = []
    for set_name, numeric in feature_sets.items():
        X = features[numeric + CATEGORICAL_FEATURES]
        for model_name, (factory, grid) in MODELS.items():
            res = tune_on_validation(factory, grid, X, y, truth, tr, va, numeric=numeric)
            top = res.iloc[0]
            rows.append({"features": set_name, "model": model_name,
                         "val_MAE": top["val_MAE"], "params": top["params"],
                         "numeric": numeric})
    return pd.DataFrame(rows)

selection_table = search(train, validate)
best = selection_table.loc[selection_table["val_MAE"].idxmin()]
print("per-beach best:", best["model"], best["features"], round(best["val_MAE"], 1))

final_numeric = best["numeric"]
final_X = features[final_numeric + CATEGORICAL_FEATURES]
final_model = make_pipeline(MODELS[best["model"]][0](**best["params"]), final_numeric)
final_model.fit(final_X[train | validate], y[train | validate])
final_prediction = pd.Series(np.expm1(final_model.predict(final_X[test])),
                             index=features.index[test])

ms3_X = features[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
ms3_model = make_pipeline(None, NUMERIC_FEATURES)
ms3_model.fit(ms3_X[train | validate], y[train | validate])
ms3_prediction = pd.Series(np.expm1(ms3_model.predict(ms3_X[test])),
                           index=features.index[test])

# ---------------------------------------------------------------- temporal design
year = features["date"].dt.year
t_train = (year <= 2018) & usable
seen = features["Beach ID"].isin(set(features.loc[t_train, "Beach ID"]))
t_validate = year.between(2019, 2020) & usable & seen
t_test = (year >= 2021) & usable & seen

temporal_table = search(t_train, t_validate)
t_best = temporal_table.loc[temporal_table["val_MAE"].idxmin()]
t_numeric = t_best["numeric"]
t_X = features[t_numeric + CATEGORICAL_FEATURES]
t_fit = t_train | t_validate
t_model = make_pipeline(MODELS[t_best["model"]][0](**t_best["params"]), t_numeric)
t_model.fit(t_X[t_fit], y[t_fit])
t_prediction = pd.Series(np.expm1(t_model.predict(t_X[t_test])), index=features.index[t_test])

t_ms3 = make_pipeline(None, NUMERIC_FEATURES)
t_ms3.fit(ms3_X[t_fit], y[t_fit])
t_ms3_prediction = pd.Series(np.expm1(t_ms3.predict(ms3_X[t_test])), index=features.index[t_test])

# validation-set predictions for the slopegraph (fit on train only)
def val_mae(model_name, params, numeric, tr, va):
    X = features[numeric + CATEGORICAL_FEATURES]
    m = make_pipeline(MODELS[model_name][0](**params), numeric)
    m.fit(X[tr], y[tr])
    return float(np.abs(truth[va] - np.expm1(m.predict(X[va]))).mean())

t_gbm_row = temporal_table[temporal_table["model"] == "gradient boosting"].sort_values("val_MAE").iloc[0]
t_lin_row = temporal_table[temporal_table["model"] == "linear regression"].sort_values("val_MAE").iloc[0]
gbm_val = t_gbm_row["val_MAE"]
lin_val = t_lin_row["val_MAE"]
gbm_test = float(np.abs(truth[t_test] - t_prediction).mean())
lin_test = float(np.abs(truth[t_test] - t_ms3_prediction).mean())

# ---------------------------------------------------------------- numbers for captions
numbers = {}
pb = {"final": metrics(truth[test], final_prediction)["MAE"],
      "ms3": metrics(truth[test], ms3_prediction)["MAE"],
      "bench": metrics(truth[test], features.loc[test, "median_all"])["MAE"],
      "prev": metrics(truth[test], features.loc[test, "median_w1"])["MAE"]}
tp = {"final": metrics(truth[t_test], t_prediction)["MAE"],
      "ms3": metrics(truth[t_test], t_ms3_prediction)["MAE"],
      "bench": metrics(truth[t_test], features.loc[t_test, "median_all"])["MAE"],
      "prev": metrics(truth[t_test], features.loc[t_test, "median_w1"])["MAE"]}
numbers["per_beach"] = pb
numbers["temporal"] = tp
numbers["ci"] = {
    "pb_final_vs_bench": mae_ci(truth[test], final_prediction, features.loc[test, "median_all"]),
    "pb_ms3_vs_bench": mae_ci(truth[test], ms3_prediction, features.loc[test, "median_all"]),
    "t_final_vs_bench": mae_ci(truth[t_test], t_prediction, features.loc[t_test, "median_all"]),
    "t_ms3_vs_bench": mae_ci(truth[t_test], t_ms3_prediction, features.loc[t_test, "median_all"]),
}
numbers["slope"] = {"gbm_val": gbm_val, "gbm_test": gbm_test,
                    "lin_val": lin_val, "lin_test": lin_test}
numbers["n"] = {"pb_test": int(test.sum()), "t_test": int(t_test.sum())}

# ================================================================ FIGURE 1
pooled = features[["log_total", "prev_log_total_1", "Beach ID"]].dropna()
r_pooled = pooled["log_total"].corr(pooled["prev_log_total_1"])
dm = pooled.copy()
for col in ["log_total", "prev_log_total_1"]:
    dm[col] = dm[col] - dm.groupby("Beach ID")[col].transform("mean")
r_within = dm["log_total"].corr(dm["prev_log_total_1"])
numbers["corr"] = {"pooled": float(r_pooled), "within": float(r_within),
                   "skew": float(panel["total"].skew()),
                   "median": float(panel["total"].median()),
                   "max": float(panel["total"].max())}

fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.3))

totals = panel["total"][panel["total"] > 0]
ax[0].hist(np.log10(totals), bins=45, color=C1, edgecolor="white", linewidth=0.3)
top = ax[0].get_ylim()[1]
ax[0].set_ylim(0, top * 1.22)
# The reference lines are annotations, not a second data series, so they wear the text
# ink rather than a series colour: legible in print and in greyscale.
overall_median = panel["total"].median()
numbers["n_zero_surveys"] = int((panel["total"] == 0).sum())
for value, label, height in [(overall_median, f"median {overall_median:,.0f}", 1.10),
                             (totals.max(), f"max {totals.max():,.0f}", 0.93)]:
    ax[0].axvline(np.log10(value), color=INK, lw=1.1, ls=(0, (4, 2)))
    ax[0].annotate(label, (np.log10(value) - 0.25, top * height), color=INK,
                   fontsize=7.5, ha="right",
                   bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
ax[0].set_xticks([0, 1, 2, 3, 4, 5])
ax[0].set_xticklabels(["1", "10", "100", "1k", "10k", "100k"])
ax[0].set_xlabel("items per survey (log scale)")
ax[0].set_ylabel("surveys")
ax[0].set_title("(a) Distribution of the target", loc="left")

for axis, frame, r, title in [
        (ax[1], pooled, r_pooled, "(b) Across all beaches"),
        (ax[2], dm, r_within, "(c) Within beaches")]:
    axis.scatter(frame["prev_log_total_1"], frame["log_total"], s=3, alpha=0.18,
                 color=C1, linewidths=0)
    axis.set_title(title, loc="left")
    axis.annotate(f"r = {r:+.2f}", xy=(0.05, 0.88), xycoords="axes fraction",
                  fontsize=9, color=INK, weight="bold",
                  bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))
ax[1].set_xlabel("previous survey, log1p")
ax[1].set_ylabel("this survey, log1p")
ax[2].set_xlabel("previous survey, centered")
ax[2].set_ylabel("this survey, centered")
fig.tight_layout(w_pad=1.5)
fig.savefig("figures/ms4_fig1_target_and_structure.png")
plt.close(fig)

# ================================================================ FIGURE 2
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))

labels = ["Previous survey", "Benchmark:\nbeach running median",
          "Milestone 3\nlinear model", "Final model"]
keys = ["prev", "bench", "ms3", "final"]
ypos = np.arange(len(labels)); h = 0.38
ax[0].barh(ypos + h/2, [pb[k] for k in keys], h, color=C1)
ax[0].barh(ypos - h/2, [tp[k] for k in keys], h, color=C2)
toprow = len(keys) - 1
for yi, k in zip(ypos, keys):
    a = f"{pb[k]:,.0f}" + ("   per-beach split" if yi == toprow else "")
    b = f"{tp[k]:,.0f}" + ("   temporal split" if yi == toprow else "")
    ax[0].annotate(a, (pb[k] + 22, yi + h/2), va="center", fontsize=7,
                   color=C1 if yi == toprow else INK2,
                   weight="bold" if yi == toprow else "normal")
    ax[0].annotate(b, (tp[k] + 22, yi - h/2), va="center", fontsize=7,
                   color=C2 if yi == toprow else INK2,
                   weight="bold" if yi == toprow else "normal")
ax[0].set_yticks(ypos); ax[0].set_yticklabels(labels, fontsize=7.5)
ax[0].set_xlabel("test MAE (items); lower is better")
ax[0].set_xlim(0, 1850); ax[0].set_xticks([0, 500, 1000, 1500])
ax[0].set_title("(a) Test MAE, scored once per design", loc="left")
ax[0].grid(axis="y", visible=False)

ci_rows = [("Final model,\nper-beach split", numbers["ci"]["pb_final_vs_bench"], C1),
           ("MS3 linear,\nper-beach split", numbers["ci"]["pb_ms3_vs_bench"], C1),
           ("Final model,\ntemporal split", numbers["ci"]["t_final_vs_bench"], C2),
           ("MS3 linear,\ntemporal split", numbers["ci"]["t_ms3_vs_bench"], C2)]
yp = np.arange(len(ci_rows))[::-1]
ax[1].axvline(0, color=INK2, lw=1.0)
for yi, (label, c, colour) in zip(yp, ci_rows):
    ax[1].plot([c["ci_low"], c["ci_high"]], [yi, yi], color=colour, lw=2.0,
               solid_capstyle="round")
    ax[1].plot([c["difference"]], [yi], "o", color=colour, ms=6,
               markeredgecolor="white", markeredgewidth=1.0)
    ax[1].annotate(c["verdict"], (c["ci_high"] + 6, yi), va="center", fontsize=7.5, color=INK2)
ax[1].set_yticks(yp); ax[1].set_yticklabels([r[0] for r in ci_rows], fontsize=7.5)
ax[1].set_xlabel("MAE minus benchmark MAE (items); negative is better")
ax[1].set_title("(b) Difference vs benchmark, 95% paired bootstrap", loc="left")
ax[1].set_xlim(-130, 70)
ax[1].grid(axis="y", visible=False)
fig.tight_layout(w_pad=1.8)
fig.savefig("figures/ms4_fig2_results.png")
plt.close(fig)

# ================================================================ FIGURE 3
PRETTY = {"beach_log_median_to_date": "beach running median",
          "prev_log_total_1": "previous survey",
          "Period": "season (OSPAR period)",
          "prev_log_total_2": "two surveys back",
          "longitude": "longitude", "latitude": "latitude",
          "days_since_prev": "days since previous",
          "beach_log_std_to_date": "beach history SD",
          "share_metal_to_date": "share metal (composition)",
          "share_plastic_to_date": "share plastic (composition)",
          "share_paper_to_date": "share paper (composition)",
          "share_wood_to_date": "share wood (composition)",
          "share_glass_to_date": "share glass (composition)",
          "share_san_to_date": "share sanitary (composition)",
          "surveys_to_date": "surveys so far",
          "share_estimated_to_date": "history of transect estimation",
          "prev_estimated": "previous survey estimated",
          "code_era": "coding era", "Region": "region"}
importance = permutation_importance(final_model, final_X[test], y[test], n_repeats=10,
                                    random_state=0, scoring="neg_mean_absolute_error", n_jobs=-1)
imp = (pd.DataFrame({"feature": final_numeric + CATEGORICAL_FEATURES,
                     "importance": importance.importances_mean,
                     "sd": importance.importances_std})
       .sort_values("importance", ascending=False).head(10).reset_index(drop=True))
numbers["importance"] = imp.round(4).to_dict("records")

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))

for label, vals, colour, dy in [("Gradient boosting", (gbm_val, gbm_test), C1, 16),
                                ("Linear regression", (lin_val, lin_test), C2, -22)]:
    ax[0].plot([0, 1], vals, "-o", color=colour, lw=2.0, ms=6,
               markeredgecolor="white", markeredgewidth=1.0, label=label)
    ax[0].annotate(f"{vals[0]:,.0f}", (-0.05, vals[0]), ha="right", va="center",
                   fontsize=7.5, color=colour)
    ax[0].annotate(f"{vals[1]:,.0f}", (1.05, vals[1] + dy), ha="left", va="center",
                   fontsize=7.5, color=colour)
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["validation", "test"])
ax[0].set_xlim(-0.34, 1.34)
# Zero baseline: the axis must not exaggerate the gap between the two models.
ax[0].set_ylim(0, 900)
ax[0].set_ylabel("MAE (items)")
ax[0].set_title("(a) Validation to test, temporal split", loc="left")
ax[0].legend(loc="lower left", fontsize=7.5)
ax[0].grid(axis="x", visible=False)

order = imp.iloc[::-1]
ax[1].barh(np.arange(len(order)), order["importance"], xerr=order["sd"],
           color=C1, height=0.7, error_kw={"ecolor": INK2, "elinewidth": 0.7, "capsize": 1.5})
ax[1].set_yticks(np.arange(len(order)))
ax[1].set_yticklabels([PRETTY.get(f, f) for f in order["feature"]], fontsize=7.5)
ax[1].set_xlabel("rise in MAE (log1p target) when shuffled")
ax[1].set_title("(b) Permutation importance, test set", loc="left")
ax[1].grid(axis="y", visible=False)
fig.tight_layout(w_pad=1.4)
fig.savefig("figures/ms4_fig3_model_behaviour.png")
plt.close(fig)

# ================================================================ FIGURE 4
detail = features.loc[test].copy()
detail["prediction"] = final_prediction
detail["error"] = (detail["total"] - detail["prediction"]).abs()
detail["benchmark_error"] = (detail["total"] - detail["median_all"]).abs()
detail["measurement"] = np.where(detail["total"] % 1 != 0, "transect-estimated", "counted")
numbers["measurement"] = (detail.groupby("measurement")
                          .agg(n=("error", "size"), model_MAE=("error", "mean"),
                               bench_MAE=("benchmark_error", "mean")).round(1)
                          .to_dict("index"))

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
for label, colour in [("counted", C1), ("transect-estimated", C2)]:
    sub = detail[detail["measurement"] == label]
    ax[0].scatter(sub["total"], sub["prediction"], s=9, alpha=0.4, color=colour,
                  linewidths=0, label=label)
lim = [1, max(detail["total"].max(), detail["prediction"].max()) * 1.4]
ax[0].plot(lim, lim, color=INK2, lw=1.0, ls="--", label="perfect prediction")
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel("actual items (log scale)"); ax[0].set_ylabel("predicted items (log scale)")
ax[0].set_title("(a) Predicted against actual, test set", loc="left")
ax[0].legend(loc="upper left", fontsize=7)

for label, colour in [("counted", C1), ("transect-estimated", C2)]:
    sub = detail.loc[detail["measurement"] == label, "error"]
    ax[1].hist(np.log10(sub + 1), bins=28, alpha=0.75, label=f"{label} (n={len(sub)})",
               color=colour, edgecolor="white", linewidth=0.3)
ax[1].set_xticks([0, 1, 2, 3, 4, 5])
ax[1].set_xticklabels(["0", "10", "100", "1k", "10k", "100k"])
ax[1].set_xlabel("absolute error (items, log scale)")
ax[1].set_ylabel("surveys")
ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.22)
ax[1].set_title("(b) Error by how the survey was measured", loc="left")
ax[1].legend(loc="upper right", fontsize=7.5)
fig.tight_layout(w_pad=1.4)
fig.savefig("figures/ms4_fig4_diagnostics.png")
plt.close(fig)

with open("figures/ms4_numbers.json", "w") as handle:
    json.dump(numbers, handle, indent=2, default=float)
print(json.dumps(numbers, indent=2, default=float))
print(f"done in {time.time() - start:.0f}s")
