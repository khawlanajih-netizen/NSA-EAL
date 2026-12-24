import copy

import torch
import torch.nn.functional as F

from .evaluate import evaluate
from .model import Aligner, LSTMKT, TransformerKT, kt_loss
from .symbolic import rule_based_mastery, symbolic_loss, threshold_loss


def train_model(train_loader, val_loader, kg, cfg, device, seed, lam, gamma, learned_alpha=False, loss_mode="order", backbone="transformer"):
    """lam = gamma = 0 gives the purely neural DKT-Transformer (Model A);
    lam, gamma > 0 gives the NSA-EAL network (constraint-based learning + embedding alignment).
    learned_alpha=True adds the learned fusion weight (A1); loss_mode='threshold' uses the threshold-aware loss (A2)."""
    torch.manual_seed(seed)
    if backbone == "lstm":
        model = LSTMKT(kg.n, cfg.d_model, cfg.n_layers, cfg.dropout, learned_alpha=learned_alpha).to(device)
    else:
        model = TransformerKT(kg.n, cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.dropout,
                              learned_alpha=learned_alpha).to(device)
    aligner = Aligner(kg.n, cfg.d_model).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(aligner.parameters()), lr=cfg.lr)
    best, best_state, bad = -1.0, None, 0
    for epoch in range(cfg.epochs):
        model.train()
        for sk, co, m in train_loader:
            sk, co, m = sk.to(device), co.to(device), m.to(device)
            if learned_alpha:
                logits, h = model(sk, co, m, return_h=True)
            else:
                logits = model(sk, co, m)
            loss = kt_loss(logits, sk, co, m)
            if learned_alpha:                       # A1: train the gate on the fused prediction (neural part detached)
                Lm = sk.shape[1]
                n = torch.arange(1, Lm + 1, device=device).float().view(1, Lm, 1)
                a = model.alpha(h, n, cfg.n0)
                fused = a * torch.sigmoid(logits).detach() + (1 - a) * rule_based_mastery(sk, co, m, kg.n)
                p = fused[:, :-1].gather(-1, sk[:, 1:].unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1 - 1e-6)
                mm = m[:, 1:].float()
                loss = loss + (F.binary_cross_entropy(p, co[:, 1:].float(), reduction="none") * mm).sum() / mm.sum().clamp(min=1.0)
            if lam > 0:
                P = torch.sigmoid(logits[:, :-1])
                sym = threshold_loss(P, kg, m[:, 1:], cfg.tau) if loss_mode == "threshold" else symbolic_loss(P, kg, m[:, 1:])
                loss = loss + lam * sym
            if gamma > 0:
                loss = loss + gamma * aligner.loss(model.skill_emb.weight, kg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_auc = evaluate(model, val_loader, kg, cfg, "A", device, recs=False)["auc"]
        print(f"  seed {seed} epoch {epoch + 1:02d}  val AUC {val_auc:.4f}")
        if val_auc > best:
            best, best_state, bad = val_auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model
