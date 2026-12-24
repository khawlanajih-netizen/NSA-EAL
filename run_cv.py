"""K-fold (over LEARNERS) experiments: ablations, independent-graph PVR and filter diagnostics.

It does NOT replace run_experiments.py (the paper's numbers still come from that script).

    python run_cv.py --data assist2012_slim.csv --folds 5 --seeds 3 --out results_cv
    python run_cv.py --data assist2012_slim.csv --eval-graph test          # PVR vs a graph inferred on the TEST learners
    python run_cv.py --data junyi_slim.csv --graph junyi_prereq.csv        # expert graph (columns prereq,concept)
    python run_cv.py --smoke                                               # tiny run on synthetic data

For every fold: the prerequisite graph is inferred from the fold's TRAINING learners only (unless --graph is given).
For every (fold, seed, config) the trained network is evaluated twice:
    mode A = neural mastery, no filter                (Model A style)
    mode C = fused mastery + Eq.(2) score + filter    (Model C style)
so the effect of the training terms and the effect of the inference filter are separated.
Configs: plain (lam=0, gamma=0) | constraint (lam) | align (gamma) | full (lam, gamma).
The rule-based system (B) is evaluated once per fold.
"""
import argparse
import dataclasses
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

from infer_graph import infer_graph
from nsa_eal.baselines import evaluate_baseline, train_baseline
from nsa_eal.config import Cfg
from nsa_eal.data import load_assistments, make_loader, make_synthetic
from nsa_eal.evaluate import evaluate
from nsa_eal.symbolic import KnowledgeGraph
from nsa_eal.train import train_model

METRICS = ["auc", "cold_auc", "pvr", "pvr_eval", "fallback_rate", "share_prereq_targets", "pvr_prereq_targets"]


def edge_set(kg):
    return set(zip(kg.p_idx.cpu().tolist(), kg.c_idx.cpu().tolist()))


def summarize(df, out, ref="plain|A"):
    per_fold = df.groupby(["config", "mode", "fold"])[METRICS].mean().reset_index()   # average the seeds first
    per_fold["model"] = per_fold["config"] + "|" + per_fold["mode"]
    rows = []
    for name, g in per_fold.groupby("model", sort=False):
        row = {"model": name}
        for m in METRICS:
            x = g[m].dropna().to_numpy()
            if len(x) == 0:
                continue
            ci = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
            row[m] = f"{x.mean():.4f} +- {ci:.4f}" if "auc" in m else f"{x.mean():.2f} +- {ci:.2f}"
        rows.append(row)
    tab = pd.DataFrame(rows)
    print("\n=== mean over folds +- 95% CI (t, df = folds-1) ===\n" + tab.to_string(index=False))
    tab.to_csv(os.path.join(out, "summary.csv"), index=False)

    tests = []
    for m in ("auc", "cold_auc", "pvr", "pvr_prereq_targets"):
        piv = per_fold.pivot(index="fold", columns="model", values=m)
        if ref not in piv.columns:
            continue
        for other in piv.columns:
            if other == ref:
                continue
            d = (piv[other] - piv[ref]).dropna()
            if len(d) > 1 and d.std() > 0:
                t, p = stats.ttest_rel(piv.loc[d.index, other], piv.loc[d.index, ref])
                tests.append(dict(metric=m, model=other, vs=ref, mean_diff=d.mean(), t=t, p=p, n_folds=len(d)))
    if tests:
        tt = pd.DataFrame(tests)
        print("\n=== paired t-tests across folds (model - plain|A) ===\n" + tt.round(5).to_string(index=False))
        tt.to_csv(os.path.join(out, "paired_tests.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--graph", help="expert graph CSV (prereq,concept in original ids); default: infer per fold")
    ap.add_argument("--eval-graph", help="CSV, or 'test' = graph inferred from the test learners of the fold")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lam", type=float, default=0.1); ap.add_argument("--gamma", type=float, default=0.05)
    ap.add_argument("--configs", default="plain,constraint,align,full",
                    help="any of plain,constraint,align,full,gate,full_gate (gate = learned alpha, A1)")
    ap.add_argument("--loss-mode", default="order", choices=["order", "threshold"],
                    help="order: Eq.(1) of the paper | threshold: threshold-aware loss (A2)")
    ap.add_argument("--n0", type=int, default=20, help="fixed fusion schedule alpha = min(1, n / n0)")
    ap.add_argument("--n0-sweep", default="", help="comma-separated extra n0 values, evaluated without retraining")
    ap.add_argument("--n-min", type=int, default=200); ap.add_argument("--n-both", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-learners", type=int, default=0)
    ap.add_argument("--backbone", default="transformer", choices=["transformer", "lstm"],
                    help="neural module of NSA-EAL; with lstm the config names get the suffix _lstm")
    ap.add_argument("--baselines", default="", help="comma-separated in-pipeline baselines: dkt_lstm,sakt")
    ap.add_argument("--resume", action="store_true", help="reuse raw_results.csv of --out and skip the trainings already done")
    ap.add_argument("--smoke", action="store_true", help="2 folds, 1 seed, 2 epochs, synthetic data, relaxed thresholds")
    ap.add_argument("--out", default="results_cv")
    a = ap.parse_args()
    if a.smoke:
        a.synthetic, a.folds, a.seeds, a.epochs, a.n_min, a.n_both = True, 2, 1, 2, 20, 20
    os.makedirs(a.out, exist_ok=True)
    cfg = Cfg(epochs=a.epochs, lam=a.lam, gamma=a.gamma, batch_size=a.batch_size, n0=a.n0)
    sfx = "" if a.backbone == "transformer" else "_lstm"
    baselines = [x for x in a.baselines.split(",") if x.strip()]
    n0_sweep = [int(x) for x in a.n0_sweep.split(",") if x.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if a.synthetic:
        seqs, mapping, _ = make_synthetic()
    else:
        seqs, mapping = load_assistments(a.data, max_len=cfg.max_len)
    if a.max_learners:
        seqs = seqs[:a.max_learners]
    K, inv = len(mapping), {v: k for k, v in mapping.items()}
    fixed_kg = KnowledgeGraph.from_csv(a.graph, mapping) if a.graph else None
    csv_eval_kg = KnowledgeGraph.from_csv(a.eval_graph, mapping).to(device) \
        if a.eval_graph and a.eval_graph != "test" else None
    train_cfgs = {"plain": (0.0, 0.0, False), "constraint": (a.lam, 0.0, False), "align": (0.0, a.gamma, False),
                  "full": (a.lam, a.gamma, False), "gate": (0.0, 0.0, True), "full_gate": (a.lam, a.gamma, True)}
    train_cfgs = {k: train_cfgs[k] for k in a.configs.split(",")}

    idx = np.random.RandomState(0).permutation(len(seqs))
    folds = np.array_split(idx, a.folds)
    pick = lambda ids: [seqs[i] for i in ids]
    raw_path = os.path.join(a.out, "raw_results.csv")
    rows = pd.read_csv(raw_path).to_dict("records") if (a.resume and os.path.exists(raw_path)) else []
    done = {(int(r["fold"]), int(r["seed"]), r["config"]) for r in rows if r["mode"] in ("A", "B")}
    if rows:
        print(f"[resume] {len(rows)} rows loaded from {raw_path}; {len(done)} (fold, seed, config) units already done")
    ginfo = []
    for f in range(a.folds):
        if all((f, s, n) in done for s in range(a.seeds) for n in [k + sfx for k in train_cfgs] + baselines) and (f, -1, "rule") in done:
            print(f"[resume] fold {f} already complete, skipped")
            continue
        te = folds[f]
        rest = np.concatenate([folds[j] for j in range(a.folds) if j != f])
        nv = max(1, len(rest) // 8)
        va, tr = rest[:nv], rest[nv:]
        str_, sva, ste = pick(tr), pick(va), pick(te)

        if fixed_kg is not None:
            kg = fixed_kg
        else:                                                    # graph from this fold's TRAINING learners only
            edges = infer_graph(str_, K, n_min=a.n_min, n_both=a.n_both)
            kg = KnowledgeGraph(K, edges)
            pd.DataFrame([(inv[p], inv[c]) for p, c in edges], columns=["prereq", "concept"]).to_csv(
                os.path.join(a.out, f"graph_fold{f}.csv"), index=False)
        kg.to(device)
        eval_kg, jac = csv_eval_kg, float("nan")
        if a.eval_graph == "test":                               # independent sample of learners, same procedure
            s = len(ste) / len(str_)
            e2 = infer_graph(ste, K, n_min=max(20, int(a.n_min * s)), n_both=max(20, int(a.n_both * s)))
            eval_kg = KnowledgeGraph(K, e2).to(device)
        if eval_kg is not None:
            A_, B_ = edge_set(kg), edge_set(eval_kg)
            jac = len(A_ & B_) / max(1, len(A_ | B_))
        n_pre = int((kg.n_prereq > 0).sum())
        ginfo.append(dict(fold=f, n_edges=len(kg.c_idx), n_concepts_with_prereq=n_pre, jaccard_with_eval_graph=jac))
        print(f"\n=== fold {f}: train {len(tr)} / val {len(va)} / test {len(te)} | edges {len(kg.c_idx)} "
              f"| concepts with prereq {n_pre}/{K} | Jaccard(filter graph, eval graph) {jac:.2f}")

        ltr, lva = make_loader(str_, cfg.batch_size, True), make_loader(sva, cfg.batch_size, False)
        lte = make_loader(ste, cfg.batch_size, False)
        if (f, -1, "rule") not in done:
            rows.append(dict(fold=f, seed=-1, config="rule", mode="B",
                             **evaluate(None, lte, kg, cfg, "B", device, eval_kg=eval_kg)))
        for seed in range(a.seeds):
            for key, (lam, gamma, learned) in train_cfgs.items():
                name = key + sfx
                if (f, seed, name) in done:
                    continue
                t0 = time.time()
                net = train_model(ltr, lva, kg, cfg, device, seed, lam=lam, gamma=gamma,
                                  learned_alpha=learned, loss_mode=a.loss_mode, backbone=a.backbone)
                for mode in ("A", "C"):
                    r = evaluate(net, lte, kg, cfg, mode, device, eval_kg=eval_kg)
                    rows.append(dict(fold=f, seed=seed, config=name, mode=mode, **r))
                if not learned:                      # fixed schedule: other n0 values need no retraining
                    for v in n0_sweep:
                        r = evaluate(net, lte, kg, dataclasses.replace(cfg, n0=v), "C", device, eval_kg=eval_kg)
                        rows.append(dict(fold=f, seed=seed, config=name, mode=f"C(n0={v})", **r))
                rA = [r for r in rows if r["fold"] == f and r["seed"] == seed and r["config"] == name and r["mode"] == "A"][-1]
                rC = [r for r in rows if r["fold"] == f and r["seed"] == seed and r["config"] == name and r["mode"] == "C"][-1]
                print(f"== fold {f} seed {seed} {name:10s} A: auc {rA['auc']:.4f} pvr {rA['pvr']:.1f} | "
                      f"C: auc {rC['auc']:.4f} cold {rC['cold_auc']:.4f} pvr {rC['pvr']:.1f} "
                      f"fallback {rC['fallback_rate']:.1f}% ({time.time() - t0:.0f}s)")
                pd.DataFrame(rows).to_csv(os.path.join(a.out, "raw_results.csv"), index=False)
            for bname in baselines:                  # in-pipeline baselines: same folds, same AUC / cold-start AUC
                if (f, seed, bname) in done:
                    continue
                t0 = time.time()
                bm = train_baseline(bname, ltr, lva, K, cfg, device, seed)
                r = {**dict.fromkeys(METRICS, float("nan")), **evaluate_baseline(bm, lte, cfg, device)}
                rows.append(dict(fold=f, seed=seed, config=bname, mode="A", **r))
                print(f"== fold {f} seed {seed} {bname:10s} auc {r['auc']:.4f} cold {r['cold_auc']:.4f} ({time.time() - t0:.0f}s)")
                pd.DataFrame(rows).to_csv(os.path.join(a.out, "raw_results.csv"), index=False)
    pd.DataFrame(ginfo).to_csv(os.path.join(a.out, "graph_info.csv"), index=False)
    summarize(pd.DataFrame(rows), a.out, ref=f"plain{sfx}|A")


if __name__ == "__main__":
    main()
