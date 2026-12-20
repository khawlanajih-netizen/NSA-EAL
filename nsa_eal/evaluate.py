import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .symbolic import (rule_based_mastery, unmet_prereqs, symbolic_score, zpd, recommend)


def _auc(y, p):
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")


@torch.no_grad()
def evaluate(model, loader, kg, cfg, mode, device, recs=True, eval_kg=None):
    """mode 'A': neural only | 'B': rule-based only | 'C': NSA-EAL (fusion + symbolic filtering).
    Returns AUC, cold-start AUC and PVR (%), plus diagnostics (all in %):
      pvr_eval            : violations counted against `eval_kg` (a graph independent of the one used by the filter)
      fallback_rate       : share of recommendation steps where no admissible concept existed (filter modes only)
      share_prereq_targets: share of recommendations that target a concept with >= 1 prerequisite
      pvr_prereq_targets  : PVR restricted to those recommendations (the informative part of the PVR)"""
    if model is not None:
        model.eval()
    ys, ps, ns = [], [], []
    viol = nrec = viol_e = fb = n_pt = viol_pt = 0
    uses_filter = mode in ("B", "C")
    for sk, co, m in loader:
        sk, co, m = sk.to(device), co.to(device), m.to(device)
        B, L = sk.shape
        if L < 2:
            continue
        n = torch.arange(1, L + 1, device=device).float().view(1, L, 1)   # interactions seen so far
        alpha = (n / cfg.n0).clamp(max=1.0)                                 # neural weight, 0 -> 1
        if mode in ("A", "C"):
            if mode == "C" and getattr(model, "gate", None) is not None:      # A1: learned alpha
                logits, h = model(sk, co, m, return_h=True)
                alpha = model.alpha(h, n, cfg.n0)
            else:
                logits = model(sk, co, m)
            M = torch.sigmoid(logits)
        if mode in ("B", "C"):
            R = rule_based_mastery(sk, co, m, kg.n)
        state = M if mode == "A" else R if mode == "B" else alpha * M + (1 - alpha) * R

        st, a = state[:, :-1], alpha[:, :-1]
        valid = m[:, 1:]
        p = st.gather(-1, sk[:, 1:].unsqueeze(-1)).squeeze(-1)
        n_seen = n[0, :-1, 0].expand(B, L - 1)
        ys.append(co[:, 1:][valid].cpu().numpy())
        ps.append(p[valid].cpu().numpy())
        ns.append(n_seen[valid].cpu().numpy())

        if recs:
            unmet = unmet_prereqs(st, kg, cfg.tau)
            unmastered = st < cfg.tau
            if mode == "C":
                score = a * zpd(st) + (1 - a) * symbolic_score(unmet, kg)   # Score(c), Eq. 2
                hard = True                                                  # a posteriori filtering (R3)
            else:
                score, hard = zpd(st), mode == "B"
            rec, has = recommend(score, unmastered, unmet, hard)
            v = unmet.gather(-1, rec.unsqueeze(-1)).squeeze(-1) > 0
            sel = valid & has
            viol += int(v[sel].sum())
            nrec += int(sel.sum())
            if eval_kg is not None:
                ve = unmet_prereqs(st, eval_kg, cfg.tau).gather(-1, rec.unsqueeze(-1)).squeeze(-1) > 0
                viol_e += int(ve[sel].sum())
            if uses_filter:
                admissible = (unmastered & (unmet == 0)).any(-1)
                fb += int((sel & ~admissible).sum())
            has_pre = kg.n_prereq[rec] > 0
            n_pt += int((sel & has_pre).sum())
            viol_pt += int((sel & has_pre & v).sum())

    y, p, ns = np.concatenate(ys), np.concatenate(ps), np.concatenate(ns)
    cold = ns <= cfg.cold_n
    nan = float("nan")
    return {"auc": _auc(y, p), "cold_auc": _auc(y[cold], p[cold]),
            "pvr": 100.0 * viol / nrec if nrec else nan,
            "pvr_eval": 100.0 * viol_e / nrec if (nrec and eval_kg is not None) else nan,
            "fallback_rate": 100.0 * fb / nrec if (nrec and uses_filter) else nan,
            "share_prereq_targets": 100.0 * n_pt / nrec if nrec else nan,
            "pvr_prereq_targets": 100.0 * viol_pt / n_pt if n_pt else nan}
