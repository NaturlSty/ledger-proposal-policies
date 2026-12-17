"""Seed-paired analysis of the preregistered controls; all windows use episode indices."""

import json
from collections import defaultdict

import numpy as np

from src.experiments.analyze_phase10 import sign_flip_p
from src.experiments.postreview_controls import CFG, FIELDS, ROOT, inputs_signature, put, read_run, sha


PRIMARY = "finalized_block_success_rate"
SEEDS = CFG["evaluation_seeds"]
WINDOW = CFG["window"]
METRICS = (*FIELDS[:-1], "proposer_gini")


def summarize(rows):
    counts = np.sum([r["node_selected_counts"] for r in rows], axis=0, dtype=float)
    result = {k: float(np.mean([r[k] for r in rows])) for k in FIELDS[:-1]}
    result["proposer_gini"] = (float(abs(counts[:, None] - counts).sum() / (2 * len(counts) * counts.sum()))
                               if counts.sum() else None)
    return result


def recovery_time(values, baseline):
    if baseline <= 0:
        return None
    streak = 0
    for i, v in enumerate(values, 1):
        streak = streak + 1 if v >= baseline * CFG["recovery_fraction"] else 0
        if streak == CFG["recovery_streak"]:
            return i
    return None


def stats(observations, test=False):
    values = np.array([x for x in observations if x is not None], dtype=float)
    result = dict(n=len(values), mean=None, sd=None, ci95=None)
    if not len(values):
        return result
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    means = rng.choice(values, (CFG["bootstrap_samples"], len(values)), replace=True).mean(axis=1)
    result.update(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                  ci95=np.quantile(means, [.025, .975]).tolist())
    if test:
        result.update(dz=result["mean"] / result["sd"] if result["sd"] else None,
                      p=sign_flip_p(values))
    return result


def holm(rows):
    ordered = sorted(rows, key=lambda r: r["p"])
    prev = 0.
    for i, r in enumerate(ordered):
        prev = min(1., max(prev, (len(rows) - i) * r["p"]))
        r["p_holm"] = prev


def delta(a, b, key):
    return a[key] - b[key] if a[key] is not None and b[key] is not None else None


def calculate():
    lock = ROOT / "freeze.json"
    assert json.loads(lock.read_text()) == inputs_signature()
    locked_hash = sha(lock)
    selected = json.loads((ROOT / "selection.json").read_text())
    units, contrasts, censored = defaultdict(dict), defaultdict(dict), defaultdict(list)
    checkpoint_hashes = {}
    full_tapes = {}
    prefix_tapes = {}
    for n in CFG["stationary_n"]:
        winner = selected[str(n)]["winner"]
        for seed in SEEDS:
            methods = list(dict.fromkeys([winner, "p1", *CFG["learners"]]))
            arms = {}
            tapes = set()
            for m in methods:
                r = read_run("stationary", n, seed, m)
                assert r["manifest"]["config"]["freeze_sha256"] == locked_hash
                assert len(r["rows"]) == CFG["episodes"] and r["canonical_continuity_violations"] == 0
                tapes.add(r["input_digest"])
                arms[m] = summarize(r["rows"][-WINDOW:])
                units[f"A/{n}/{m}"][seed] = arms[m]
            assert len(tapes) == 1
            full_tapes[n, seed] = tapes.pop()
            for m in CFG["learners"]:
                contrasts[f"A/{n}/{m}"][seed] = {k: delta(arms[m], arms[winner], k) for k in METRICS}
    n = CFG["shift_n"]
    for m in CFG["learners"]:
        for seed in SEEDS:
            r = read_run("checkpoint", n, seed, m)
            assert r["manifest"]["config"]["freeze_sha256"] == locked_hash
            checkpoint = ROOT / "checkpoint" / f"n{n}" / f"seed{seed}" / m / "checkpoint.pt"
            actual_hash = sha(checkpoint)
            assert actual_hash == r["checkpoint_sha256"]
            checkpoint_hashes[f"{m}/{seed}"] = actual_hash
            prefix = r["prefix"]["rows"]
            assert len(prefix) == CFG["warmup_episodes"]
            tape = r["prefix"]["input_digest"]
            assert prefix_tapes.setdefault(seed, tape) == tape
            pre = summarize(prefix[-WINDOW:])
            units[f"B/{m}/pre"][seed] = pre
            arms = {}
            tapes = set()
            for branch, data in r["branches"].items():
                assert data["checkpoint_sha256"] == actual_hash
                assert data["controller_updates"] == 0 and data["canonical_continuity_violations"] == 0
                assert len(data["rows"]) == CFG["episodes"] - CFG["warmup_episodes"]
                if branch.endswith("freeze"):
                    assert data["start_weights"] == data["end_weights"]
                tapes.add(data["input_digest"])
                ep = data["rows"]
                vals = [row[PRIMARY] for row in ep]
                summary = summarize(ep[-WINDOW:])
                time = recovery_time(vals, pre[PRIMARY])
                summary.update(first_change=vals[0] - pre[PRIMARY],
                               average_gap=float(np.mean(vals)) - pre[PRIMARY],
                               recovered=(int(time is not None) if pre[PRIMARY] > 0 else None),
                               recovery_episode_if_recovered=time)
                key = f"B/{m}/{branch}"
                if pre[PRIMARY] > 0 and time is None:
                    censored[key].append(seed)
                units[key][seed] = arms[branch] = summary
            assert tapes == {full_tapes[n, seed]}
            for k in METRICS:
                effects = {}
                for condition in ("shift", "unchanged"):
                    effects[condition] = delta(arms[condition+"_continue"], arms[condition+"_freeze"], k)
                effects["interaction"] = (effects["shift"] - effects["unchanged"]
                                          if None not in effects.values() else None)
                for label, value in effects.items():
                    contrasts[f"B/{m}/{label}"].setdefault(seed, {})[k] = value
    summaries = {label: {k: stats([v[k] for v in rows.values()]) for k in next(iter(rows.values()))}
                 for label, rows in units.items()}
    effects = {label: {k: stats([v[k] for v in rows.values()], test=(k == PRIMARY)) for k in METRICS}
               for label, rows in contrasts.items()}
    for labels in ([x for x in effects if x.startswith("A/")],
                   [x for x in effects if x.endswith("/interaction")]):
        holm([effects[k][PRIMARY] for k in labels])
    return dict(selection=selected, summary=summaries, effects=effects, checkpoint_hashes=checkpoint_hashes,
                input_lock_sha256=locked_hash,
                censored=censored, seed_values=units, paired_differences=contrasts)


def show(v, digits=3):
    return "—" if v is None else f"{v:.{digits}f}"


def interval(row, scale=1):
    return "，".join(show(x * scale, 2) for x in row["ci95"])


def plot_trajectories():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex="col", sharey="row",
                             gridspec_kw={"height_ratios": [1.45, 1]})
    boundary = CFG["warmup_episodes"]
    x = np.arange(boundary + 1, CFG["episodes"] + 1)
    for j, method in enumerate(CFG["learners"]):
        ax, diffs = axes[:, j]
        trials = [read_run("checkpoint", CFG["shift_n"], s, method) for s in SEEDS]
        pre = np.array([[ep[PRIMARY] for ep in r["prefix"]["rows"]] for r in trials]).mean(axis=0)
        ax.plot(np.arange(1, boundary + 1), pre, color="#171717", label="Shared training prefix")
        contrasts = {}
        for condition, color, reception in (("unchanged", "#9a5329", "0.95"), ("shift", "#17699a", "0.50")):
            arms = {}
            for treatment, style in (("continue", "-"), ("freeze", "--")):
                arms[treatment] = np.array([[ep[PRIMARY] for ep in r["branches"][
                    condition+"_"+treatment]["rows"]] for r in trials])
                ax.plot(np.r_[boundary, x], np.r_[pre[-1], arms[treatment].mean(axis=0)],
                        color=color, ls=style, lw=1.6, label=f"{reception}, {treatment}")
            contrasts[condition] = arms["continue"] - arms["freeze"]
        interaction = 100 * (contrasts["shift"] - contrasts["unchanged"])
        rng = np.random.default_rng(CFG["bootstrap_seed"])
        indices = rng.integers(0, len(SEEDS), size=(CFG["bootstrap_samples"], len(SEEDS)))
        lo, hi = np.quantile(interaction[indices].mean(axis=1), [.025, .975], axis=0)
        diffs.axhline(0, lw=0.8, color="#444444")
        diffs.fill_between(x, lo, hi, color="#b6d4e3", alpha=.75)
        diffs.plot(x, interaction.mean(axis=0), color="#15577a", lw=1.8)
        for a in (ax, diffs):
            a.axvline(boundary+.5, color="#666666", ls=":", lw=1)
            a.axvspan(CFG["episodes"]-WINDOW+.5, CFG["episodes"]+.45, color="#eeeeee", zorder=-3)
            a.spines[["right", "top"]].set_visible(False)
            a.grid(axis="y", alpha=.18)
            a.set_xlim(.7, CFG["episodes"]+.45)
        ax.set_title(method.upper(), weight="bold")
        diffs.set_xlabel("Episode")
    axes[0, 0].set_ylabel("Finalized blocks / round")
    axes[1, 0].set_ylabel("Update × reception\ninteraction (pp)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False,
               fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(ROOT / "checkpoint_trajectories.png", dpi=180)
    plt.close(fig)


def report(res):
    lines = ["# 补充对照实验结果", "", "两组各使用十个匹配正式种子。正文的终块效应以百分点计，表内 tx/round 为每轮进入 canonical 块的交易条目数。完整逐种子数据、95% 配对区间和其他预设次指标见同目录 analysis.json。", "",
             "## 平稳条件下的局部规则", "",
             "|节点数|开发集选出的规则|开发集终块数 / 1250|", "|---:|---|---:|"]
    for n, rec in res["selection"].items():
        w = rec["winner"]
        lines.append(f"|{n}|{w}|{rec['finalized_blocks'][w]}|")
    lines += ["", "p1 对每个非空节点使用 1/n。role_low 随机预置一个优先节点，该节点池非空时必提议，其余非空节点以 0.5/n 提议。一次运行中角色固定，计算 Gini 使用末段各节点入选总次数。开发集选择与正式评估使用不同种子。", "",
              "|节点数|方法|终块率，均值 ± SD|tx/round|NRD|tip 分歧|提议者 Gini|",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for label, val in res["summary"].items():
        if label.startswith("A/"):
            _, n, m = label.split("/")
            lines.append("|" + "|".join([n, m, show(val[PRIMARY]["mean"])+" ± "+show(val[PRIMARY]["sd"])] +
                [show(val[k]["mean"]) for k in ("canonical_tx_per_round","normalized_replica_divergence",
                                                "tip_disagreement_prevalence","proposer_gini")]) + "|")
    lines += ["", "## 同检查点的接收率对照", "",
              "|算法|分支|末段终块率 ± SD|tx/round|NRD|tip 分歧|首集变化，百分点|15 集均差，百分点|恢复数 / 有效种子|恢复者平均集数|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, val in res["summary"].items():
        if label.startswith("B/"):
            _, m, branch = label.split("/")
            rec = val.get("recovered", {})
            recovery = f"{round(rec['mean'] * rec['n'])}/{rec['n']}" if rec.get("n") else "—"
            lines.append("|" + "|".join([m,branch,show(val[PRIMARY]["mean"])+" ± "+show(val[PRIMARY]["sd"]),
                *[show(val[k]["mean"]) for k in ("canonical_tx_per_round","normalized_replica_divergence","tip_disagreement_prevalence")],
                *[show(val[k]["mean"]*100,2) if k in val else "—" for k in ("first_change","average_gap")],
                recovery, show(val.get("recovery_episode_if_recovered", {}).get("mean"),1)])+"|")
    lines += ["", "![同一检查点分叉后的逐集终块率与交互效应](checkpoint_trajectories.png)", "",
              "上图各线为十个种子的均值。虚线为冻结策略，灰底为预设的末五集窗口。下图为逐集交互效应和逐点 95% 配对 bootstrap 区间，正式检验使用整个末段窗口。", "",
              "## 配对终块率效应", "", "A 为学习方法减去开发集选定规则。B 中 shift 和 unchanged 分别为该接收条件下继续更新减去冻结，interaction 为 shift 差值减去 unchanged 差值。",
              "", "|比较|均差，百分点|差值 SD，百分点|95% 区间，百分点|dz|双侧 p|Holm p|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for label, vals in res["effects"].items():
        v = vals[PRIMARY]
        lines.append("|"+"|".join([label,show(100*v["mean"],2),show(100*v["sd"],2),interval(v,100),
                                   show(v["dz"]),show(v["p"],4),show(v.get("p_holm"),4)])+"|")
    lines += ["", "## 预设判据", ""]
    for n in CFG["stationary_n"]:
        for m in CFG["learners"]:
            v=res["effects"][f"A/{n}/{m}"][PRIMARY]
            direction = "学习方法终块率更高" if v["mean"]>0 else "局部规则终块率更高"
            verdict = direction if v["p_holm"]<.05 and v["ci95"][0]*v["ci95"][1]>0 else "证据不足以判定两者有差异"
            lines.append(f"- {n} 节点 {m.upper()}，{verdict}。")
    for m in CFG["learners"]:
        v=res["effects"][f"B/{m}/interaction"][PRIMARY]
        shift=res["effects"][f"B/{m}/shift"][PRIMARY]
        passed=v["p_holm"]<.05 and min(v["ci95"][0],shift["ci95"][0])>0
        lines.append(f"- {m.upper()} "+("达到" if passed else "未达到")+"预设的在线适应收益判据。")
    lines += ["", "20 个独立前缀分别生成 4 条分支。分析已核对每个检查点文件的 SHA-256、冻结臂权重与优化步数、实际接收率和 canonical 连续性。外生输入在每个匹配比较内一致。末段结果覆盖第 26–30 集，恢复者平均用时仅描述达到恢复阈值的种子。", "",
              "## 复核", "", "工作区根目录的 POSTREVIEW_CONTROL_PROTOCOL.md 和 configs/postreview_controls_v1.json 给出冻结的方案和参数。freeze.json 保存方案、配置及仿真代码的 SHA-256，selection.json 保存开发集逐规则评分。运行模块使用 CPU 单线程学习器，区块标识采用逐轮、逐节点的逻辑时间，以便精确重放。", "",
              "从项目根目录运行以下命令可分别复核完整实验与分析。实验命令会复用完整的逐种子结果。", "",
              "```powershell", ".venv/Scripts/python -B -m src.experiments.postreview_controls --workers 5",
              ".venv/Scripts/python -B -m src.experiments.analyze_postreview_controls", "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    result = calculate()
    put(ROOT / "analysis.json", result)
    plot_trajectories()
    (ROOT / "REPORT.md").write_text(report(result), encoding="utf-8")
