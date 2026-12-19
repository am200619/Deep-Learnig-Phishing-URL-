"""PyTorch MLP for flow classification (Part C).

Architecture choice: a pre-norm residual MLP. Each block is
LayerNorm -> Linear -> GELU -> Dropout -> Linear, added back to its input, followed by a
bottleneck head (256 -> 64 -> 1). Residual paths keep gradients healthy when the
inputs are heavy-tailed flow statistics, and LayerNorm (unlike BatchNorm) does not
depend on batch composition, which matters because attack rows are rare inside a batch.
Training uses AdamW, cosine-annealed learning rate, class-weighted BCE
(pos_weight = #benign / #attack on Train) and early stopping on validation PR-AUC
with restoration of the best checkpoint.
"""
import copy
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score


class ResBlock(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))

    def forward(self, x):
        return x + self.f(x)


class FlowMLP(nn.Module):
    def __init__(self, n_in, width=256, n_blocks=2, bottleneck=64, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_in, width), nn.GELU())
        self.blocks = nn.Sequential(*[ResBlock(width, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, bottleneck), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(bottleneck, 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_proba(model, X, batch=65536):
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def train_mlp(Xtr, ytr, Xva, yva, seed=42, lr=1e-3, weight_decay=1e-4, epochs=30,
              batch=1024, patience=5, verbose=False, **arch):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FlowMLP(Xtr.shape[1], **arch)
    pos_weight = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype("float32"))
    g = torch.Generator().manual_seed(seed)
    hist, best, best_state, bad = [], -1.0, None, 0
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        pva = predict_proba(model, Xva)
        with torch.no_grad():
            vloss = loss_fn(torch.logit(torch.from_numpy(pva).clamp(1e-6, 1 - 1e-6)),
                            torch.from_numpy(yva.astype("float32"))).item()
        ap = average_precision_score(yva, pva)
        hist.append({"epoch": ep + 1, "train_loss": tot / len(perm), "val_loss": vloss, "val_PR-AUC": ap})
        if verbose:
            print(hist[-1])
        if ap > best + 1e-5:
            best, best_state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)  # checkpoint restoration
    return model, hist, time.perf_counter() - t0
