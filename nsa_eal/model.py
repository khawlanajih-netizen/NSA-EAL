import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerKT(nn.Module):
    """Causal Transformer knowledge-tracing module.
    forward() returns logits [B, L, K]: mastery logits for every concept AFTER each interaction."""

    def __init__(self, n_skills, d_model=128, n_heads=4, n_layers=2, dropout=0.1, max_len=512, learned_alpha=False):
        super().__init__()
        self.max_len = max_len
        self.skill_emb = nn.Embedding(n_skills, d_model)     # concept embeddings (used for alignment)
        self.resp_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_skills)
        # A1: learned fusion weight alpha_t in (0, 1) = sigmoid(MLP([h_t, log(n_t)])). It only sees DETACHED inputs and
        # is trained on the fused prediction, so the neural module itself is trained exactly as without it.
        self.gate = (nn.Sequential(nn.Linear(d_model + 1, 32), nn.ReLU(), nn.Linear(32, 1))
                     if learned_alpha else None)

    def forward(self, skills, correct, mask, return_h=False):
        B, L = skills.shape
        pos = torch.arange(L, device=skills.device)
        x = self.skill_emb(skills) + self.resp_emb(correct) + self.pos_emb(pos)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=skills.device), 1)
        h = self.enc(x, mask=causal, src_key_padding_mask=~mask)
        h = self.norm(h)
        logits = self.head(h)
        return (logits, h) if return_h else logits

    def alpha(self, h, n, n0):
        """Weight of the neural estimate in m = alpha * M + (1 - alpha) * R.  n: [1, L, 1] interactions seen so far.
        Fixed schedule min(1, n / n0) unless the model was built with learned_alpha=True."""
        if self.gate is None:
            return (n / n0).clamp(max=1.0)
        prog = torch.log(n.expand(h.shape[0], -1, -1)) / math.log(float(self.max_len))
        return torch.sigmoid(self.gate(torch.cat([h.detach(), prog], -1)))


class LSTMKT(nn.Module):
    """LSTM backbone with the SAME interface as TransformerKT (so the symbolic filter, the learned alpha, the alignment
    and the losses work unchanged): same input embedding (concept + response), unidirectional LSTM encoder."""

    def __init__(self, n_skills, d_model=128, n_layers=2, dropout=0.1, max_len=512, learned_alpha=False):
        super().__init__()
        self.max_len = max_len
        self.skill_emb = nn.Embedding(n_skills, d_model)
        self.resp_emb = nn.Embedding(2, d_model)
        self.rnn = nn.LSTM(d_model, d_model, num_layers=n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_skills)
        self.gate = (nn.Sequential(nn.Linear(d_model + 1, 32), nn.ReLU(), nn.Linear(32, 1))
                     if learned_alpha else None)

    def forward(self, skills, correct, mask, return_h=False):
        h, _ = self.rnn(self.skill_emb(skills) + self.resp_emb(correct))   # padding is at the end: never seen by valid steps
        h = self.norm(h)
        logits = self.head(h)
        return (logits, h) if return_h else logits

    alpha = TransformerKT.alpha


class Aligner(nn.Module):
    """Embedding alignment: contrastive loss between neural concept embeddings and ontology embeddings,
    plus a graph-smoothness term so that related concepts lie close together."""

    def __init__(self, n_skills, d_model, d_ont=64, temp=0.1):
        super().__init__()
        self.onto = nn.Embedding(n_skills, d_ont)
        self.proj = nn.Linear(d_model, d_ont)
        self.temp = temp

    def loss(self, concept_emb, kg):
        z = F.normalize(self.onto.weight, dim=-1)
        e = F.normalize(self.proj(concept_emb), dim=-1)
        labels = torch.arange(z.shape[0], device=z.device)
        contrastive = F.cross_entropy(e @ z.T / self.temp, labels)
        smooth = ((z[kg.p_idx] - z[kg.c_idx]) ** 2).sum(-1).mean() if len(kg.c_idx) else z.new_zeros(())
        return contrastive + smooth


def kt_loss(logits, skills, correct, mask):
    """BCE of the mastery of the NEXT concept: logits[:, t] predicts interaction t+1."""
    tgt_skill, tgt, m = skills[:, 1:], correct[:, 1:].float(), mask[:, 1:].float()
    lg = logits[:, :-1].gather(-1, tgt_skill.unsqueeze(-1)).squeeze(-1)
    return (F.binary_cross_entropy_with_logits(lg, tgt, reduction="none") * m).sum() / m.sum().clamp(min=1.0)
