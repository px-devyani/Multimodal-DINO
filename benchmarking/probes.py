"""Classifiers on cached frozen features: weighted kNN and the DINOv3 GEO-Bench linear probe.

Linear probe follows DINOv3 App. D.13: linear classifier, 2400 iterations, batch size 32, SGD,
cosine LR annealing, best LR selected between 1e-5 and 1. Details the paper leaves open are taken
from DINOv3's ImageNet linear eval (third_party/dinov3/dinov3/eval/linear.py): input = CLS token
concatenated with mean patch token, momentum 0.9, no weight decay, LR scaled by batch_size / 256,
weights ~ N(0, 0.01), zero bias.
"""

import numpy as np
import torch
import torch.nn.functional as F

# DINOv3 linear-eval default grid (eval/linear.py), extended up to 1.0 to cover the paper's range.
LINEAR_LRS = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1.0)
KNN_KS = (5, 10, 20, 50)


def probe_input(feats: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([feats["cls"], feats["patch_mean"]], axis=1).astype(np.float32)


def scale_lr(lr: float, batch_size: int) -> float:
    return lr * batch_size / 256.0


def select_on_val(runs: list[dict]) -> dict:
    """Run with the highest val accuracy (first one on ties)."""
    return max(runs, key=lambda r: r["val_acc"])  # max() keeps the first maximum


def _accuracy(pred: torch.Tensor, y: torch.Tensor) -> float:
    return float((pred == y).float().mean())


def _summary(method: str, sweep: list[dict]) -> dict:
    best = select_on_val(sweep)
    return {"method": method, "hparam": best["hparam"], "val_acc": best["val_acc"],
            "test_acc": best["test_acc"], "sweep": sweep}


@torch.no_grad()
def _knn_predict(x_train, y_train, x_query, k, n_classes, temperature=0.07):
    """Cosine-similarity kNN with exp(sim / T) weighted votes (as in DINO's kNN eval)."""
    sims = F.normalize(x_query, dim=1) @ F.normalize(x_train, dim=1).T
    top_sims, top_idx = sims.topk(min(k, len(x_train)), dim=1)
    votes = torch.zeros(len(x_query), n_classes)
    votes.scatter_add_(1, y_train[top_idx], (top_sims / temperature).exp())
    return votes.argmax(dim=1)


def knn_eval(x_train, y_train, x_val, y_val, x_test, y_test, ks=KNN_KS) -> dict:
    xtr, xva, xte = (torch.as_tensor(a, dtype=torch.float32) for a in (x_train, x_val, x_test))
    ytr, yva, yte = (torch.as_tensor(a, dtype=torch.long) for a in (y_train, y_val, y_test))
    n_classes = int(max(ytr.max(), yva.max(), yte.max())) + 1
    sweep = [
        {
            "hparam": k,
            "val_acc": _accuracy(_knn_predict(xtr, ytr, xva, k, n_classes), yva),
            "test_acc": _accuracy(_knn_predict(xtr, ytr, xte, k, n_classes), yte),
        }
        for k in ks
    ]
    return _summary("knn", sweep)


def _train_linear(x, y, n_classes, lr, iterations, batch_size, seed):
    torch.manual_seed(seed)
    head = torch.nn.Linear(x.shape[1], n_classes)
    head.weight.data.normal_(mean=0.0, std=0.01)
    head.bias.data.zero_()
    opt = torch.optim.SGD(head.parameters(), lr=scale_lr(lr, batch_size), momentum=0.9, weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations, eta_min=0)
    gen = torch.Generator().manual_seed(seed)
    order, pos = torch.randperm(len(x), generator=gen), 0
    for _ in range(iterations):
        if pos + batch_size > len(order):  # new epoch: reshuffle
            order, pos = torch.randperm(len(x), generator=gen), 0
        idx = order[pos : pos + batch_size]
        pos += batch_size
        loss = F.cross_entropy(head(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return head


def linear_probe_eval(
    x_train, y_train, x_val, y_val, x_test, y_test,
    lrs=LINEAR_LRS, iterations=2400, batch_size=32, seed=0,
) -> dict:
    xtr, xva, xte = (torch.as_tensor(a, dtype=torch.float32) for a in (x_train, x_val, x_test))
    ytr, yva, yte = (torch.as_tensor(a, dtype=torch.long) for a in (y_train, y_val, y_test))
    n_classes = int(max(ytr.max(), yva.max(), yte.max())) + 1
    batch_size = min(batch_size, len(xtr))
    sweep = []
    for lr in lrs:
        head = _train_linear(xtr, ytr, n_classes, lr, iterations, batch_size, seed)
        with torch.no_grad():
            sweep.append({
                "hparam": lr,
                "val_acc": _accuracy(head(xva).argmax(1), yva),
                "test_acc": _accuracy(head(xte).argmax(1), yte),
            })
    return _summary("linear", sweep)
