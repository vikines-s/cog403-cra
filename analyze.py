import pandas as pd
import numpy as np
import json
import argparse
import os
import sys
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import statsmodels.api as sm
    HAS_SM = True
except ImportError:
    HAS_SM = False


def load_data(norms_path, bedrock_path, chatgpt_path=None, claude_path=None):
    norms = pd.read_csv(norms_path)
    norms["delta"] = norms["h30"] - norms["h2"]
    norms["answer_len"] = norms["answer"].str.len()
    norms = norms.dropna(subset=["delta"])

    bedrock = pd.read_csv(bedrock_path)

    browser = None
    if chatgpt_path and claude_path and os.path.exists(chatgpt_path) and os.path.exists(claude_path):
        cg = pd.read_csv(chatgpt_path)
        cl = pd.read_csv(claude_path)
        browser = norms.copy()
        cg_map = cg.set_index("item_id")["accuracy"].to_dict()
        cl_map = cl.set_index("item_id")["accuracy"].to_dict()
        browser["acc_chatgpt"] = browser["bjb_rank"].map(cg_map)
        browser["acc_claude"] = browser["bjb_rank"].map(cl_map)

    return norms, bedrock, browser


def steiger_z(r12, r13, r23, n):
    det = 1 - r12**2 - r13**2 - r23**2 + 2*r12*r13*r23
    num = (r12 - r13) * np.sqrt((n - 1) * (1 + r23))
    den = np.sqrt(2 * ((n-1)/(n-3)) * det + ((r12+r13)**2 / 4) * (1 - r23)**3)
    z = num / den if den > 0 else 0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p


def commonality(y, x1, x2):
    if not HAS_SM:
        return {}
    mask = y.notna() & x1.notna() & x2.notna()
    y, x1, x2 = y[mask], x1[mask], x2[mask]
    r2_full = sm.OLS(y, sm.add_constant(pd.DataFrame({"a": x1, "b": x2}))).fit().rsquared
    r2_x1 = sm.OLS(y, sm.add_constant(x1)).fit().rsquared
    r2_x2 = sm.OLS(y, sm.add_constant(x2)).fit().rsquared
    u1 = r2_full - r2_x2
    u2 = r2_full - r2_x1
    sh = r2_full - u1 - u2
    return {"R2_full": round(r2_full, 4), "unique_h2": round(u1, 4),
            "unique_h30": round(u2, 4), "shared": round(sh, 4)}


def run_stats(norms, bedrock):
    all_results = {}

    for model in sorted(bedrock["model"].unique()):
        for prompt in sorted(bedrock["prompt"].unique()):
            label = f"{model}_{prompt}"
            sub = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == prompt)]
            sub = sub.drop(columns=["answer"], errors="ignore")
            merged = sub.merge(norms[["bjb_rank", "h2", "h7", "h15", "h30", "delta", "answer_len", "answer"]],
                               on="bjb_rank", how="inner")
            n = len(merged)
            if n == 0:
                continue

            r_h2 = merged["accuracy"].corr(merged["h2"])
            r_h30 = merged["accuracy"].corr(merged["h30"])
            r_h2_h30 = merged["h2"].corr(merged["h30"])
            z, p = steiger_z(r_h2, r_h30, r_h2_h30, n)

            median_delta = merged["delta"].median()
            insight = merged[merged["delta"] > median_delta]
            retrieval = merged[merged["delta"] <= median_delta]
            ie = (insight["accuracy"] < 1.0).sum()
            ic = (insight["accuracy"] == 1.0).sum()
            re_ = (retrieval["accuracy"] < 1.0).sum()
            rc = (retrieval["accuracy"] == 1.0).sum()
            table = np.array([[ie, ic], [re_, rc]])
            if table.min() >= 0 and table.sum() > 0:
                odds, fp = stats.fisher_exact(table)
            else:
                odds, fp = np.nan, np.nan

            ca = commonality(merged["accuracy"], merged["h2"], merged["h30"])

            perfect = (merged["accuracy"] == 1.0).sum()

            res = {
                "n": n,
                "mean_acc": round(merged["accuracy"].mean(), 4),
                "n_perfect": int(perfect),
                "pct_perfect": round(perfect / n * 100, 1),
                "r_h2": round(r_h2, 4),
                "r_h30": round(r_h30, 4),
                "steiger_z": round(z, 4),
                "steiger_p": round(p, 4),
                "insight_err": round(ie / max(len(insight), 1), 3),
                "retrieval_err": round(re_ / max(len(retrieval), 1), 3),
                "fisher_or": round(odds, 3) if not np.isnan(odds) else None,
                "fisher_p": round(fp, 4) if not np.isnan(fp) else None,
                "commonality": ca,
            }
            all_results[label] = res

            print(f"{label}  (n={n}, acc={res['mean_acc']})")
            print(f"  steiger: r(h2)={res['r_h2']}  r(h30)={res['r_h30']}  Z={res['steiger_z']}  p={res['steiger_p']}")
            print(f"  errors: insight={res['insight_err']}  retrieval={res['retrieval_err']}  fisher p={res['fisher_p']}")
            print(f"  perfect: {res['n_perfect']}/{n} ({res['pct_perfect']}%)")
            if ca:
                print(f"  commonality: R2={ca['R2_full']}  u_h2={ca['unique_h2']}  u_h30={ca['unique_h30']}  shared={ca['shared']}")
            print()

    print("--- cot crossover ---")
    for model in sorted(bedrock["model"].unique()):
        zs = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == "zero_shot")].set_index("bjb_rank")
        ct = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == "cot")].set_index("bjb_rank")
        if len(zs) == 0 or len(ct) == 0:
            continue
        common = zs.index.intersection(ct.index)
        valid = set(norms["bjb_rank"].values)
        common = common[common.isin(valid)]
        diff = ct.loc[common, "accuracy"] - zs.loc[common, "accuracy"]
        h2_vals = norms.set_index("bjb_rank").loc[common, "h2"]

        mean_diff = diff.mean()
        t_stat, t_p = stats.ttest_1samp(diff, 0)
        r_cot = h2_vals.corr(diff)

        print(f"  {model}: mean={mean_diff:+.4f}  t={t_stat:.3f}  p={t_p:.4f}  r(h2,gain)={r_cot:.4f}")
        print(f"    helps: {(diff > 0).sum()}  hurts: {(diff < 0).sum()}  same: {(diff == 0).sum()}")

        all_results[f"{model}_cot_crossover"] = {
            "mean_diff": round(mean_diff, 4), "t": round(t_stat, 4),
            "p": round(t_p, 4), "r_h2_gain": round(r_cot, 4),
        }

    return all_results


def make_figures(norms, bedrock, browser=None):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight"})

    models = sorted(bedrock["model"].unique())
    prompts = sorted(bedrock["prompt"].unique())

    # fig 1: accuracy distributions
    fig, axes = plt.subplots(len(models), len(prompts),
                             figsize=(6 * len(prompts), 4 * len(models)), squeeze=False)
    for i, model in enumerate(models):
        for j, prompt in enumerate(prompts):
            ax = axes[i][j]
            sub = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == prompt)]
            ax.hist(sub["accuracy"], bins=np.linspace(0, 1, 21), alpha=0.75, edgecolor="white")
            ax.set_title(f"{model} / {prompt} (M={sub['accuracy'].mean():.3f})")
            ax.set_xlabel("Accuracy")
            ax.set_ylabel("Items")
    fig.tight_layout()
    fig.savefig("fig_accuracy_distributions.png")
    plt.close(fig)

    # fig 2: correlation scatter (zero-shot only)
    fig, axes = plt.subplots(len(models), 2, figsize=(12, 4 * len(models)), squeeze=False)
    for i, model in enumerate(models):
        sub = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == "zero_shot")]
        merged = sub.merge(norms[["bjb_rank", "h2", "h30"]], on="bjb_rank")
        for j, (col, label) in enumerate([("h2", "Human h2 (2s)"), ("h30", "Human h30 (30s)")]):
            ax = axes[i][j]
            ax.scatter(merged[col], merged["accuracy"], alpha=0.4, s=25, edgecolors="white", linewidth=0.3)
            r = merged["accuracy"].corr(merged[col])
            ax.annotate(f"r = {r:.3f}", xy=(0.05, 0.9), xycoords="axes fraction", fontsize=11)
            ax.set_xlabel(label)
            ax.set_ylabel(f"{model} Accuracy")
    fig.tight_layout()
    fig.savefig("fig_correlation_scatter.png")
    plt.close(fig)

    # fig 3: error profile on h2-h30 plane
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), squeeze=False)
    for i, model in enumerate(models):
        ax = axes[0][i]
        sub = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == "zero_shot")]
        sub = sub.drop(columns=["answer"], errors="ignore")
        merged = sub.merge(norms[["bjb_rank", "h2", "h30", "answer"]], on="bjb_rank")
        correct = merged[merged["accuracy"] == 1.0]
        errors = merged[merged["accuracy"] < 1.0]
        ax.scatter(correct["h2"], correct["h30"], c="lightgrey", s=20, alpha=0.5)
        ax.scatter(errors["h2"], errors["h30"], c="coral", s=50, alpha=0.8,
                   edgecolors="black", linewidth=0.5, label=f"Errors ({len(errors)})")
        for _, row in errors.iterrows():
            if row["accuracy"] < 0.5:
                ax.annotate(row["answer"], (row["h2"] + 0.5, row["h30"] + 1.5), fontsize=6)
        ax.plot([0, 100], [0, 100], "k--", alpha=0.2)
        ax.set_xlabel("h2 (retrieval)")
        ax.set_ylabel("h30 (insight)")
        ax.set_title(f"{model} ({sub['accuracy'].mean():.3f})")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("fig_error_profile.png")
    plt.close(fig)

    # fig 4: cot crossover
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), squeeze=False)
    for i, model in enumerate(models):
        ax = axes[0][i]
        zs = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == "zero_shot")].set_index("bjb_rank")
        ct = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == "cot")].set_index("bjb_rank")
        common = zs.index.intersection(ct.index)
        valid = set(norms["bjb_rank"].values)
        common = common[common.isin(valid)]
        diff = ct.loc[common, "accuracy"] - zs.loc[common, "accuracy"]
        h2_vals = norms.set_index("bjb_rank").loc[common, "h2"]
        ax.scatter(h2_vals, diff, alpha=0.4, s=25, edgecolors="white", linewidth=0.3)
        ax.axhline(0, color="black", ls="--", lw=0.8, alpha=0.5)
        ax.set_xlabel("h2 (retrieval strength)")
        ax.set_ylabel("CoT - ZeroShot")
        ax.set_title(model)
        r = h2_vals.corr(diff)
        ax.annotate(f"r = {r:.3f}", xy=(0.05, 0.05), xycoords="axes fraction", fontsize=10)
    fig.tight_layout()
    fig.savefig("fig_cot_crossover.png")
    plt.close(fig)

    # fig 5: bar summary
    fig, ax = plt.subplots(figsize=(14, 5))
    bar_data = []
    bar_data.append(("Human h30", norms["h30"].mean() / 100, "#424242"))
    if browser is not None:
        for name, col in [("ChatGPT", "acc_chatgpt"), ("Claude", "acc_claude")]:
            if col in browser.columns:
                bar_data.append((name, browser[col].mean(), "#FF5722" if "GPT" in name else "#2196F3"))
    for model in models:
        for prompt in prompts:
            sub = bedrock[(bedrock["model"] == model) & (bedrock["prompt"] == prompt)]
            bar_data.append((f"{model}\n({prompt})", sub["accuracy"].mean(), "#666"))
    labels, vals, cols = zip(*bar_data)
    bars = ax.bar(labels, vals, color=cols, edgecolor="white", alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{val:.3f}", ha="center", fontsize=8)
    ax.set_ylabel("Mean Accuracy")
    ax.set_ylim(0, 1.1)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig("fig_bar_summary.png")
    plt.close(fig)

    print("figures saved")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bedrock", default="data/bedrock_results.csv")
    parser.add_argument("--norms", default="data/bjb_norms.csv")
    parser.add_argument("--chatgpt", default="data/cra_chatgpt.csv")
    parser.add_argument("--claude", default="data/cra_claude.csv")
    args = parser.parse_args()

    if not os.path.exists(args.bedrock):
        print(f"error: {args.bedrock} not found")
        sys.exit(1)

    norms, bedrock, browser = load_data(args.norms, args.bedrock, args.chatgpt, args.claude)
    print(f"loaded {len(norms)} norms, {len(bedrock)} bedrock results\n")

    results = run_stats(norms, bedrock)

    with open("stats.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("stats saved to stats.json")

    make_figures(norms, bedrock, browser)


if __name__ == "__main__":
    main()
