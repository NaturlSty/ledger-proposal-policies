"""Plot matched results from the archived data."""


import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((PROJECT / "configs/postreview_controls_v1.json").read_text())
DATA = PROJECT / "data/records"
FIG = PROJECT / "figures"
SUCCESS = "finalized_block_success_rate"
ENTRIES = "canonical_tx_per_round"
STYLE = {"p1": ("Symmetric rule", "#737979", "x"),
         "role_low": ("Priority rule", "#146956", "D"),
         "ippo": ("IPPO", "#ac5224", "o"), "mappo": ("MAPPO", "#225da0", "s")}


def render_round():
    roles = [
        ("Node", "Observe local pool and replica; submit an action."),
        ("Environment", "Deliver new entries; apply forcing and eligibility.\nTest congestion and select at most one proposer."),
        ("Selected node", "Supply the pending candidate, or build one\non the local tip with up to ten pool entries."),
        ("Environment", "Check parent and transaction conflicts.\nAppend an accepted block to the canonical chain."),
        ("Replicas", "Receive the canonical broadcast probabilistically.\nSynchronize on receipt; execute local actions."),
        ("Environment", "Record round-end admission and disagreement.\nDeliver rewards for the next learning transition."),
    ]
    fig, ax = plt.subplots(figsize=(3.42, 2.53))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    ax.set(xlim=(0, 1), ylim=(len(roles)-.5, -.5))
    ax.axis("off")
    for i, (role, operation) in enumerate(roles):
        ax.plot([.027, .027], [max(i-.5, 0), min(i+.5, len(roles)-1)], c="#839498", lw=1)
        ax.plot(.027, i, "o", ms=3.7, color="#225b66")
        ax.text(.06, i, role, va="center", fontsize=7.1, fontweight="bold", color="#225b66")
        ax.text(.328, i, operation, va="center", fontsize=7.2, linespacing=1.17)
    fig.savefig(FIG / "01-ledger-round.pdf", bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def render_stationary(data):
    measures = [(SUCCESS, "Admission\n(% of rounds)", 100), ("occupancy", "Occupancy\n(entries/block)", 1),
                (ENTRIES, "Throughput\n(entries/round)", 1),
                ("tip_disagreement_prevalence", "Tip disagreement\n(% of node-rounds)", 100),
                ("normalized_replica_divergence", "Whole-chain\nNRD", 1)]
    fig, axes = plt.subplots(2, 5, figsize=(7.22, 2.75), sharey="col")
    seeds = list(map(str, CONFIG["evaluation_seeds"]))
    idx = np.random.default_rng(CONFIG["bootstrap_seed"]).integers(
        len(seeds), size=(CONFIG["bootstrap_samples"], len(seeds)))
    for row, n in enumerate(CONFIG["stationary_n"]):
        assert data["selection"][str(n)]["winner"] == "role_low"
        for col, (key, title, scale) in enumerate(measures):
            ax = axes[row, col]
            for x, (method, (_, color, marker)) in enumerate(STYLE.items()):
                records = data["seed_values"][f"A/{n}/{method}"]
                numer = np.array([records[s][ENTRIES if key == "occupancy" else key] for s in seeds])
                denom = np.array([records[s][SUCCESS] for s in seeds]) if key == "occupancy" else np.ones(len(seeds))
                mean = scale * numer.sum() / denom.sum()
                samples = scale * numer[idx].sum(axis=1) / denom[idx].sum(axis=1)
                low, high = np.quantile(samples, [.025, .975])
                ax.errorbar(x, mean, yerr=[[mean-low], [high-mean]], fmt=marker, color=color,
                            capsize=2.1, markersize=4.1, lw=1.15)
            if row == 0:
                ax.set_title(title, fontsize=7.8)
            if col == 0:
                ax.set_ylabel(f"{n} nodes", fontsize=8, weight="bold")
            ax.set_xlim(-.55, 3.55)
            ax.set_xticks([])
            ax.grid(axis="y", alpha=.22)
            ax.tick_params(axis="y", labelsize=6.9)
    for ax in axes[0]:
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    legend = [Line2D([], [], marker=m, color=c, linestyle="", label=label, ms=4.5)
              for label,c,m in STYLE.values()]
    fig.legend(handles=legend, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.083, right=.99, bottom=.04, top=.73, wspace=.48, hspace=.18)
    fig.savefig(FIG / "03-stationary-policies.pdf", bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def render_checkpoint(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 3.65), sharey="row",
                             gridspec_kw={"height_ratios": [1.5, 1]})
    split = CONFIG["warmup_episodes"]
    for col, method in enumerate(CONFIG["learners"]):
        ax, diffs = axes[:, col]
        trials = [json.loads((DATA / "checkpoint/n20" / f"seed{s}" / method / "run.json").read_text())
                  for s in CONFIG["evaluation_seeds"]]
        pre = np.mean([[r[SUCCESS] for r in t["prefix"]["rows"]] for t in trials], axis=0)*100
        ax.plot(np.arange(1,split+1), pre, color="#333333", lw=1.6, label="Shared training")
        for cond, color, prob in [("unchanged","#985729",".95"), ("shift","#1a6896",".50")]:
            for treat, style in [("continue","-"), ("freeze","--")]:
                vals = [[r[SUCCESS] for r in t["branches"][f"{cond}_{treat}"]["rows"]] for t in trials]
                ax.plot(np.arange(split,CONFIG["episodes"]+1), np.r_[pre[-1],100*np.mean(vals,axis=0)],
                        color=color, ls=style, lw=1.3, label=f"{prob} {treat}")
        ax.axvline(split+.5, color="#555555", ls=":", lw=1)
        ax.axvspan(25.5,30.5,color="0.92",zorder=-3)
        ax.set(title=method.upper(), xlabel="Episode", xlim=(.7,30.5), xticks=[1,5,10,15,20,25,30])
        for y, cond in enumerate(("unchanged","shift","interaction")):
            st = data["effects"][f"B/{method}/{cond}"][SUCCESS]
            lo, hi = np.array(st["ci95"])*100
            mean = st["mean"]*100
            diffs.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt="o",color=["#985729","#1a6896","#343434"][y],
                           capsize=2.6,ms=4)
        diffs.axvline(0, color="0.45", lw=.8)
        diffs.set(xlim=(-5,5), xticks=[-4,-2,0,2,4], ylim=(2.5,-.5), yticks=[0,1,2],
                  yticklabels=["Unchanged", "Drop", "Interaction"], xlabel="Admission difference (percentage points)")
        ax.grid(axis="y",alpha=.2)
    axes[0,0].set_ylabel("Admission (% of rounds)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=5,frameon=False,fontsize=7.4,
               columnspacing=1.0, handlelength=1.6)
    fig.subplots_adjust(left=.115,right=.99,bottom=.11,top=.84,hspace=.7,wspace=.18)
    fig.savefig(FIG/"04-checkpoint-comparison.pdf",bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titlesize": 9})
    analysis = json.loads((DATA / "analysis.json").read_text(encoding="utf-8"))
    render_round()
    render_stationary(analysis)
    render_checkpoint(analysis)


if __name__ == "__main__":
    main()
