"""Analysis exactly as pre-registered (PREREGISTRATION.md, 5-8 and 10).

Reads results/raw/test_outputs.jsonl and writes results/analysis/:
  summary.json, RESULTS.md, per_criterion.csv, error_by_band.csv, error_by_length.csv,
  largest_disagreements.csv, figures (fig_*.png), and a blinded manual-review sheet.

Usage: python -m src.analyze [--outputs results/raw/test_outputs.jsonl]
"""
import argparse
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src import config as C

K = 9  # 1.0-5.0 in steps of 0.5
W = np.subtract.outer(np.arange(K), np.arange(K)) ** 2 / (K - 1) ** 2
CONDS = ["A", "B"]
COLORS = {"A": "#257de0", "B": "#f47230"}
LABELS = {"A": "A · evidence-first", "B": "B · score-first"}
OUT = C.RESULTS / "analysis"


def to_cat(scores):
    return np.rint((np.asarray(scores, float) - 1) * 2).astype(int)


def qwk(a, b):
    """Quadratic weighted kappa on categories 0..8 (same as sklearn, ~50x faster)."""
    o = np.bincount(a * K + b, minlength=K * K).reshape(K, K).astype(float)
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    den = (W * e).sum()
    return 1 - (W * o).sum() / den if den > 0 else np.nan


def norm_text(t):
    t = t.lower().translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "…": "..."}))
    return re.sub(r"\s+", " ", t).strip()


def quote_found(quote, essay_norm):
    """Verbatim after normalising case, whitespace and quote marks; '...' may join segments.
    A prompt-v2 evidence item is a dict; its "quote" is what is checked."""
    quote = quote["quote"] if isinstance(quote, dict) else quote
    parts = [p.strip(" .,;:\"'") for p in norm_text(quote).split("...")]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in essay_norm for p in parts)


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def rank_biserial(x, y):
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    r = pd.Series(np.abs(d)).rank().to_numpy()
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum()) if len(d) else 0.0


def load(paths, essays, max_runs=None):
    recs = {}
    for line in (l for p in paths for l in open(p, encoding="utf-8")):
        r = json.loads(line)
        if max_runs and r["run"] > max_runs:
            continue
        recs[(r["essay_id"], r["condition"], r["run"])] = r  # last record wins
    calls = pd.DataFrame([{k: r.get(k) for k in
                           ["essay_id", "condition", "run", "status", "attempts", "output_tokens", "seconds"]}
                          for r in recs.values()])
    rows = [{"essay_id": r["essay_id"], "condition": r["condition"], "run": r["run"], "criterion": c, **v}
            for r in recs.values() if r["status"] == "ok" for c, v in r["criteria"].items()]
    long = pd.DataFrame(rows)
    n_runs = int(calls.run.max())  # 5 in the main run; fewer in a smaller follow-up run
    ok = calls[calls.status == "ok"].groupby("essay_id").size()
    complete = [e for e in essays.text_id_kaggle if ok.get(e, 0) == 2 * n_runs]
    return calls, long, complete, n_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", default=[str(C.RESULTS / "raw" / "test_outputs.jsonl")])
    ap.add_argument("--essays", nargs="+", default=["test_sample.csv"], help="sample files in data/processed")
    ap.add_argument("--runs", type=int, default=None, help="use only runs 1..N")
    ap.add_argument("--name", default="", help="suffix for the output folder, e.g. reasoning")
    args = ap.parse_args()
    global OUT
    OUT = C.RESULTS / (f"analysis_{args.name}" if args.name else "analysis")
    OUT.mkdir(parents=True, exist_ok=True)

    essays = pd.concat([pd.read_csv(C.DATA_PROCESSED / f, dtype={"text_id_kaggle": str}) for f in args.essays],
                       ignore_index=True)
    split_info = json.loads((C.DATA_PROCESSED / "split_info.json").read_text())
    calls, long, complete, R = load(args.outputs, essays, args.runs)
    essays = essays[essays.text_id_kaggle.isin(calls.essay_id)]  # essays this run scored
    ess = essays.set_index("text_id_kaggle").loc[complete]
    n = len(complete)

    # tensors: pred[cond, criterion, run, essay] (scores) and human[criterion, essay]
    piv = long[long.essay_id.isin(complete)].pivot_table(
        index=["condition", "criterion", "run"], columns="essay_id", values="score")[complete]
    pred = np.stack([[[piv.loc[(cd, cr, r)].to_numpy() for r in range(1, R + 1)]
                      for cr in C.CRITERIA] for cd in CONDS])
    human = ess[C.CRITERIA].to_numpy().T
    pred_cat, human_cat = to_cat(pred), to_cat(human)

    def qwk_table(idx):  # [cond, criterion, run]
        return np.array([[[qwk(human_cat[c, idx], pred_cat[d, c, r, idx]) for r in range(R)]
                          for c in range(6)] for d in range(2)])

    # --- H1: agreement --------------------------------------------------------
    q = qwk_table(np.arange(n))
    q_crit = q.mean(2)                      # [cond, criterion]
    q_mean = q_crit.mean(1)                 # [cond]
    delta = q_mean[0] - q_mean[1]
    rng = np.random.default_rng(C.SEED)
    boot_crit = np.empty((C.N_BOOTSTRAP, 2, 6))
    for b in range(C.N_BOOTSTRAP):
        boot_crit[b] = qwk_table(rng.integers(0, n, n)).mean(2)
    boot_delta = boot_crit[:, 0].mean(1) - boot_crit[:, 1].mean(1)
    ci = np.percentile(boot_delta, [2.5, 97.5])
    p_h1 = max(1 / C.N_BOOTSTRAP, min(1.0, 2 * min((boot_delta <= 0).mean(), (boot_delta >= 0).mean())))
    mae_essay = np.abs(pred - human[None, :, None, :]).mean((1, 2))   # [cond, essay]
    d_mae = mae_essay[0] - mae_essay[1]
    dz = float(d_mae.mean() / d_mae.std(ddof=1)) if d_mae.std(ddof=1) > 0 else 0.0

    # --- H2: consistency ------------------------------------------------------
    if R > 1:
        sd_essay = pred.std(axis=2, ddof=1).mean(1)                    # [cond, essay]
        p_h2 = float(wilcoxon(sd_essay[0], sd_essay[1]).pvalue) if np.any(sd_essay[0] != sd_essay[1]) else 1.0
        all_same = (pred == pred[:, :, :1, :]).all(2).mean((1, 2))     # [cond]
        p_adj = holm(np.array([p_h1, p_h2]))
    else:  # one run per condition: consistency cannot be measured, only agreement
        sd_essay, p_h2, all_same = np.zeros((2, n)), float("nan"), np.full(2, np.nan)
        p_adj = np.array([p_h1, np.nan])

    def verdict(p, sign_ok):
        return ("supported" if sign_ok else "opposite direction") if p < C.ALPHA else "not supported"

    med_sd = np.median(sd_essay, axis=1)
    h1 = {"mean_qwk": dict(zip(CONDS, q_mean.round(4))), "delta_qwk_A_minus_B": round(delta, 4),
          "ci95": ci.round(4).tolist(), "p_bootstrap": p_h1, "p_holm": float(p_adj[0]),
          "cohens_dz_mae_A_minus_B": round(dz, 3),
          "mean_essay_mae": dict(zip(CONDS, mae_essay.mean(1).round(4))),
          "verdict": verdict(p_adj[0], delta > 0)}
    h2 = {"median_sd": dict(zip(CONDS, med_sd.round(4))), "mean_sd": dict(zip(CONDS, sd_essay.mean(1).round(4))),
          "p_wilcoxon": p_h2, "p_holm": float(p_adj[1]),
          "rank_biserial_A_minus_B": round(rank_biserial(sd_essay[0], sd_essay[1]), 3),
          "share_all_runs_identical": dict(zip(CONDS, all_same.round(4))),
          "verdict": verdict(p_adj[1], med_sd[0] < med_sd[1])} if R > 1 else None

    # --- per criterion, baseline, ceiling ------------------------------------
    base = {c: round(split_info["baseline_train_means"][c] * 2) / 2 for c in C.CRITERIA}
    crit_rows = []
    for i, c in enumerate(C.CRITERIA):
        dci = np.percentile(boot_crit[:, 0, i] - boot_crit[:, 1, i], [2.5, 97.5])
        crit_rows.append({
            "criterion": c,
            "qwk_A": q_crit[0, i], "qwk_A_ci": np.percentile(boot_crit[:, 0, i], [2.5, 97.5]).round(3).tolist(),
            "qwk_B": q_crit[1, i], "qwk_B_ci": np.percentile(boot_crit[:, 1, i], [2.5, 97.5]).round(3).tolist(),
            "delta_qwk": q_crit[0, i] - q_crit[1, i], "delta_ci": dci.round(3).tolist(),
            "mae_A": np.abs(pred[0, i] - human[i]).mean(), "mae_B": np.abs(pred[1, i] - human[i]).mean(),
            "mae_baseline": np.abs(base[c] - human[i]).mean(),
            "human_mean": human[i].mean(), "pred_mean_A": pred[0, i].mean(), "pred_mean_B": pred[1, i].mean(),
            "ceiling_human_kappa_paper": C.PAPER_CEILING_KAPPA[c]})
    per_crit = pd.DataFrame(crit_rows)
    per_crit.round(4).to_csv(OUT / "per_criterion.csv", index=False)

    # --- run quality: failures, order check, length, quotes ------------------
    calls["needed_retry"] = calls.attempts > 1
    quality = {cd: {"calls": int((calls.condition == cd).sum()),
                    "missing": int(((calls.condition == cd) & (calls.status != "ok")).sum()),
                    "share_needing_retry": round(calls[calls.condition == cd].needed_retry.mean(), 4),
                    "mean_output_tokens": round(calls[(calls.condition == cd) & (calls.status == "ok")].output_tokens.mean(), 1),
                    "order_ok_rate": round(long[long.condition == cd].order_ok.mean(), 4)}
               for cd in CONDS}
    essay_norm = {e: norm_text(t) for e, t in zip(essays.text_id_kaggle, essays.full_text)}
    long["n_quotes"] = long.evidence.str.len()
    long["quotes_found"] = [sum(quote_found(qt, essay_norm[e]) for qt in ev) for e, ev in zip(long.essay_id, long.evidence)]
    for cd in CONDS:
        sub = long[long.condition == cd]
        quality[cd].update({"quote_validity": round(sub.quotes_found.sum() / max(1, sub.n_quotes.sum()), 4),
                            "mean_quotes_per_criterion": round(sub.n_quotes.mean(), 2),
                            "share_1_to_3_quotes": round(sub.n_quotes.between(C.MIN_QUOTES, C.MAX_QUOTES).mean(), 4)})

    # sensitivity (exploratory): only essays whose outputs all passed the order check
    ord_ok = long[long.essay_id.isin(complete)].groupby("essay_id").order_ok.all()
    keep = np.array([ord_ok.get(e, False) for e in complete])
    sens = {"n_essays": int(keep.sum())}
    if keep.sum() > 10:
        qs = qwk_table(np.where(keep)[0]).mean((1, 2))
        sens["delta_qwk_A_minus_B"] = round(float(qs[0] - qs[1]), 4)

    # --- error analysis (exploratory) ----------------------------------------
    err = pd.DataFrame([{"essay_id": e, "condition": cd, "criterion": c, "human": human[i, j],
                         "pred_mean": pred[d, i, :, j].mean(), "num_words": ess.num_words.iloc[j]}
                        for d, cd in enumerate(CONDS) for i, c in enumerate(C.CRITERIA)
                        for j, e in enumerate(complete)])
    err["error"] = err.pred_mean - err.human
    err["band"] = pd.cut(err.human, [0, 2, 3.5, 5], labels=["1-2", "2.5-3.5", "4-5"])
    err["length"] = pd.qcut(err.num_words, 3, labels=["short", "medium", "long"])
    by_band = err.groupby(["band", "condition"], observed=True).agg(
        n=("error", "size"), bias=("error", "mean"), mae=("error", lambda x: x.abs().mean())).reset_index()
    by_len = err.groupby(["length", "condition"], observed=True).agg(
        mae=("error", lambda x: x.abs().mean())).reset_index()
    by_band.round(4).to_csv(OUT / "error_by_band.csv", index=False)
    by_len.round(4).to_csv(OUT / "error_by_length.csv", index=False)
    worst = err.assign(abs_error=err.error.abs()).sort_values("abs_error", ascending=False) \
        .groupby("condition").head(10)
    worst.round(3).to_csv(OUT / "largest_disagreements.csv", index=False)

    # --- blinded manual review sheet (written once, never overwritten) --------
    sheet = OUT / "manual_review_sheet.csv"
    key = OUT / "manual_review_key.csv"
    pool = long[long.essay_id.isin(complete)]
    if not sheet.exists():
        picks = pd.concat([pool[pool.condition == cd].sample(C.N_MANUAL_REVIEW_PER_CONDITION, random_state=C.SEED)
                           for cd in CONDS]).sample(frac=1, random_state=C.SEED).reset_index(drop=True)
        picks["item_id"] = [f"R{i + 1:02d}" for i in range(len(picks))]
        text = essays.set_index("text_id_kaggle").full_text
        pd.DataFrame({"item_id": picks.item_id, "criterion": picks.criterion, "score": picks.score,
                      "quotes": picks.evidence.map(lambda v: " || ".join(
                          f"{q['quote']} [{q['shows']}]" if isinstance(q, dict) else q for q in v)),
                      "justification": picks.justification, "essay": picks.essay_id.map(text),
                      "supports_score (yes/partly/no)": "", "note": ""}).to_csv(sheet, index=False)
        picks[["item_id", "condition", "essay_id", "run", "criterion"]].to_csv(key, index=False)
    manual = None
    rated = pd.read_csv(sheet).merge(pd.read_csv(key, dtype={"essay_id": str}), on=["item_id", "criterion"])
    col = "supports_score (yes/partly/no)"
    if rated[col].notna().any():
        manual = rated.dropna(subset=[col]).groupby("condition")[col].value_counts(normalize=True).round(3).unstack().to_dict("index")

    # --- figures ----------------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#888", "axes.labelcolor": "#333",
                         "xtick.color": "#333", "ytick.color": "#333"})
    y = np.arange(6)
    fig, ax = plt.subplots(figsize=(7, 4.0))
    for k, cd in enumerate(CONDS):
        lo = per_crit[f"qwk_{cd}_ci"].str[0]; hi = per_crit[f"qwk_{cd}_ci"].str[1]
        v = per_crit[f"qwk_{cd}"]
        ax.errorbar(v, y + (k - .5) * .28, xerr=[v - lo, hi - v], fmt="o", ms=8, color=COLORS[cd],
                    ecolor=COLORS[cd], elinewidth=2, capsize=0, label=LABELS[cd])
    ax.scatter(per_crit.ceiling_human_kappa_paper, y, marker="|", s=300, color="#333",
               label="Human–human κ (paper, unweighted)")
    ax.set_yticks(y, C.CRITERIA); ax.invert_yaxis(); ax.set_xlabel("QWK with human scores (95% CI)")
    ax.grid(axis="x", color="#e5e5e5")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3)
    fig.tight_layout(); fig.savefig(OUT / "fig_qwk_by_criterion.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    d, lo, hi = per_crit.delta_qwk, per_crit.delta_ci.str[0], per_crit.delta_ci.str[1]
    ax.errorbar(d, y, xerr=[d - lo, hi - d], fmt="o", ms=8, color="#333", elinewidth=2, capsize=0)
    ax.axvline(0, color="#999", lw=1)
    ax.set_yticks(y, C.CRITERIA); ax.invert_yaxis()
    ax.set_xlabel("ΔQWK, evidence-first − score-first (95% CI)")
    ax.grid(axis="x", color="#e5e5e5")
    fig.tight_layout(); fig.savefig(OUT / "fig_delta_by_criterion.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 2.6))
    bp = None if R < 2 else ax.boxplot([sd_essay[0], sd_essay[1]], orientation="horizontal", widths=.5, patch_artist=True,
                    tick_labels=[LABELS["A"], LABELS["B"]], medianprops={"color": "#111", "lw": 2})
    for patch, cd in zip(bp["boxes"] if bp else [], CONDS):
        patch.set_facecolor(COLORS[cd]); patch.set_alpha(.35); patch.set_edgecolor(COLORS[cd])
    ax.invert_yaxis(); ax.set_xlabel(f"Per-essay SD of scores across {R} runs (lower = more consistent)")
    ax.grid(axis="x", color="#e5e5e5")
    fig.tight_layout(); fig.savefig(OUT / "fig_consistency.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3))
    bands = ["1-2", "2.5-3.5", "4-5"]
    for k, cd in enumerate(CONDS):
        b = by_band[by_band.condition == cd].set_index("band").reindex(bands)
        ax.bar(np.arange(3) + (k - .5) * .36, b.bias, width=.34, color=COLORS[cd], label=LABELS[cd])
    ax.axhline(0, color="#999", lw=1); ax.set_xticks(np.arange(3), [f"Human score {s}" for s in bands])
    ax.set_ylabel("Mean (model − human)"); ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e5e5e5")
    fig.tight_layout(); fig.savefig(OUT / "fig_bias_by_band.png", dpi=200); plt.close(fig)

    # --- write summary ---------------------------------------------------------
    summary = {"n_essays_sampled": len(essays), "n_essays_complete": n, "H1_agreement": h1,
               "H2_consistency": h2, "run_quality": quality, "sensitivity_order_check": sens,
               "manual_review": manual, "baseline_mae": {c: round(per_crit.set_index("criterion").mae_baseline[c], 4)
                                                       for c in C.CRITERIA}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    pc = per_crit.copy()
    for col in ["qwk_A", "qwk_B", "delta_qwk", "mae_A", "mae_B", "mae_baseline"]:
        pc[col] = pc[col].round(3)
    md = ["# Results", "", f"Essays: {n} complete of {len(essays)} sampled.", "",
          "## Co-primary hypotheses", "", "```json", json.dumps({"H1": h1, "H2": h2}, indent=2, default=float), "```",
          "", "## Per criterion", "",
          pc[["criterion", "qwk_A", "qwk_A_ci", "qwk_B", "qwk_B_ci", "delta_qwk", "delta_ci",
              "mae_A", "mae_B", "mae_baseline", "ceiling_human_kappa_paper"]].to_markdown(index=False),
          "", "## Run quality and quotes", "", "```json", json.dumps(quality, indent=2, default=float), "```",
          "", "## Error by human score band (exploratory)", "", by_band.round(3).to_markdown(index=False),
          "", "## Error by essay length (exploratory)", "", by_len.round(3).to_markdown(index=False),
          "", f"Sensitivity (order check passed everywhere): {sens}", "", f"Manual review: {manual}"]
    (OUT / "RESULTS.md").write_text("\n".join(md))
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
