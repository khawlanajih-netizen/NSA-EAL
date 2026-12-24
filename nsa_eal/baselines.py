"""Baselines trained and evaluated inside the SAME pipeline as NSA-EAL (same learner folds, same preprocessing, same
AUC and cold-start AUC definitions as nsa_eal.evaluate).  They predict P(correct) of the next interaction given the
history and the concept of that interaction.  These are our own compact implementations, not the authors' code:
cite the original papers and say so in the manuscript.
  dkt_lstm : Deep Knowledge Tracing with an LSTM (Piech et al., 2015)
  sakt     : Self-Attentive Knowledge Tracing, one attention block (Pandey and Karypis, 2019)
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def _auc(y, p):
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")


class DKTLSTM(nn.Module):
    def __init__(self, n_skills, d_model=128, n_layers=1, dropout=0.1):
        super().__init__()
        self.K = n_skills
        self.emb = nn.Embedding(2 * n_skills, d_model)
        self.rnn = nn.LSTM(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_skills)

    def forward(self, sk, co, m):                       # -> logit of correctness at steps 1..L-1, shape [B, L-1]
        h, _ = self.rnn(self.emb(sk + self.K * co))
        logits = self.head(self.drop(h))[:, :-1]
        return logits.gather(-1, sk[:, 1:].unsqueeze(-1)).squeeze(-1)


class SAKT(nn.Module):
    def __init__(self, n_skills, d_model=128, n_heads=4, dropout=0.1, max_len=512):
        super().__init__()
        self.K = n_skills
        self.int_emb = nn.Embedding(2 * n_skills, d_model)
        self.q_emb = nn.Embedding(n_skills, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, 1)

    def forward(self, sk, co, m):
        B, L = sk.shape
        kv = self.int_emb((sk + self.K * co)[:, :-1]) + self.pos(torch.arange(L - 1, device=sk.device))
        q = self.q_emb(sk[:, 1:])                       # query = concept of the interaction to predict
        causal = torch.triu(torch.ones(L - 1, L - 1, dtype=torch.bool, device=sk.device), 1)
        a, _ = self.attn(q, kv, kv, attn_mask=causal, need_weights=False)
        x = self.ln1(q + self.drop(a))
        x = self.ln2(x + self.drop(self.ffn(x)))
        return self.out(x).squeeze(-1)


def make_baseline(name, n_skills, cfg):
    if name == "dkt_lstm":
        return DKTLSTM(n_skills, cfg.d_model, 1, cfg.dropout)
    if name == "sakt":
        return SAKT(n_skills, cfg.d_model, cfg.n_heads, cfg.dropout)
    raise ValueError(f"unknown baseline {name}")


@torch.no_grad()
def evaluate_baseline(model, loader, cfg, device):
    model.eval()
    ys, ps, ns = [], [], []
    for sk, co, m in loader:
        sk, co, m = sk.to(device), co.to(device), m.to(device)
        B, L = sk.shape
        if L < 2:
            continue
        p = torch.sigmoid(model(sk, co, m))
        valid = m[:, 1:]
        n_seen = torch.arange(1, L, device=device).view(1, -1).expand(B, -1)     # same definition as nsa_eal.evaluate
        ys.append(co[:, 1:][valid].cpu().numpy())
        ps.append(p[valid].cpu().numpy())
        ns.append(n_seen[valid].cpu().numpy())
    y, p, n = np.concatenate(ys), np.concatenate(ps), np.concatenate(ns)
    cold = n <= cfg.cold_n
    return {"auc": _auc(y, p), "cold_auc": _auc(y[cold], p[cold])}


def train_baseline(name, train_loader, val_loader, n_skills, cfg, device, seed):
    torch.manual_seed(seed)
    model = make_baseline(name, n_skills, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    best, best_state, bad = -1.0, None, 0
    for epoch in range(cfg.epochs):
        model.train()
        for sk, co, m in train_loader:
            sk, co, m = sk.to(device), co.to(device), m.to(device)
            if sk.shape[1] < 2:
                continue
            logit = model(sk, co, m)
            mm = m[:, 1:].float()
            loss = (F.binary_cross_entropy_with_logits(logit, co[:, 1:].float(), reduction="none") * mm).sum() \
                / mm.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = evaluate_baseline(model, val_loader, cfg, device)["auc"]
        print(f"  [{name}] seed {seed} epoch {epoch + 1:02d}  val AUC {v:.4f}")
        if v > best:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model
