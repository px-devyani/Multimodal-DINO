"""Classifiers on cached frozen features: weighted kNN and the DINOv3 GEO-Bench linear probe.

Linear probe follows DINOv3 App. D.13: linear classifier, 2400 iterations, batch size 32, SGD,
cosine LR annealing, best LR selected between 1e-5 and 1. Details the paper leaves open are taken
from DINOv3's ImageNet linear eval (third_party/dinov3/dinov3/eval/linear.py): input = CLS token
concatenated with mean patch token, momentum 0.9, no weight decay, LR scaled by batch_size / 256,
weights ~ N(0, 0.01), zero bias.

Multi-label tasks (labels are a 0/1 matrix, one column per class) use the *_multilabel functions: the same
kNN and linear probe, with a per-class decision. They report micro-F1 at a 0.5 threshold (the value the
hyperparameter is chosen on, stored under val_acc / test_acc) and mAP, which needs no threshold.

Every function also returns, for the chosen hyperparameter only, macro-F1 (val_macro_f1, test_macro_f1) and the
accuracy and F1 of each class (per_class), see class_scores.
"""

import numpy as np
import torch
from sklearn.metrics import average_precision_score
import torch.nn.functional as F

# DINOv3 linear-eval default grid (eval/linear.py), extended up to 1.0 to cover the paper's range.
LINEAR_LRS = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1.0)
KNN_KS = (5, 10, 20, 50)


def probe_input(feats: dict[str, np.ndarray]) -> np.ndarray:
    """CLS token and mean patch token side by side; a model without a CLS token (ResNet) has only the mean."""
    parts = [feats[name] for name in ("cls", "patch_mean") if name in feats]
    return np.concatenate(parts, axis=1).astype(np.float32)


def standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Z-score every dimension of train and of the other splits with train's mean and std."""
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std == 0] = 1.0  # a constant dimension is only centred
    return [((x - mean) / std).astype(np.float32) for x in (train, *others)]


def fused_probe_input(feature_sets: list[dict[str, dict]], standardised: bool = False) -> dict[str, np.ndarray]:
    """The probe input per split for one model, or for several models side by side.

    feature_sets: per model, {"train" | "valid" | "test": its features}. The models must have seen the same
    tiles in the same order, which is checked on the labels. standardised: z-score each model's input by
    itself (standardise) before joining, so a model with larger feature values does not dominate the probe.
    """
    splits = ("train", "valid", "test")
    for split in splits:
        labels = feature_sets[0][split]["labels"]
        for other in feature_sets[1:]:
            if not np.array_equal(labels, other[split]["labels"]):
                raise ValueError(f"The feature folders do not hold the same tiles: their {split} labels differ")
    blocks = []
    for feats in feature_sets:
        block = [probe_input(feats[split]) for split in splits]
        blocks.append(standardise(*block) if standardised else block)
    return {split: np.concatenate([block[i] for block in blocks], axis=1) for i, split in enumerate(splits)}


def scale_lr(lr: float, batch_size: int) -> float:
    return lr * batch_size / 256.0


def select_on_val(runs: list[dict]) -> dict:
    """Run with the highest val accuracy (first one on ties)."""
    return max(runs, key=lambda r: r["val_acc"])  # max() keeps the first maximum


def _accuracy(pred: torch.Tensor, y: torch.Tensor) -> float:
    return float((pred == y).float().mean())


def class_scores(pred, y) -> dict:
    """Accuracy and F1 of each class, and macro-F1, their mean F1. pred and y are 0/1 matrices (N, classes).

    A class's accuracy is the share of its tiles that are predicted as that class (recall). Tiles correctly
    predicted not to have the class do not count: a rare class that is never predicted would score high.
    A class without a tile in y gets None and is left out of the mean.
    """
    pred, y = np.asarray(pred).astype(bool), np.asarray(y).astype(bool)
    hits, tiles, predicted = (pred & y).sum(axis=0), y.sum(axis=0), pred.sum(axis=0)
    accuracy = [float(h / t) if t else None for h, t in zip(hits, tiles)]
    f1 = [float(2 * h / (t + p)) if t else None for h, t, p in zip(hits, tiles, predicted)]
    return {"accuracy": accuracy, "f1": f1, "macro_f1": float(np.mean([v for v in f1 if v is not None]))}


def _one_hot(classes: torch.Tensor, n_classes: int) -> np.ndarray:
    return F.one_hot(classes, n_classes).numpy()


def _summary(method: str, sweep: list[dict], classes: list[dict]) -> dict:
    """classes: per run of the sweep, {"val" | "test": its class_scores}; only the chosen run's are kept."""
    best = select_on_val(sweep)
    chosen = classes[sweep.index(best)]
    return {"method": method, "hparam": best["hparam"], "val_acc": best["val_acc"],
            "test_acc": best["test_acc"], "val_macro_f1": chosen["val"]["macro_f1"],
            "test_macro_f1": chosen["test"]["macro_f1"],
            "per_class": {split: {k: s[k] for k in ("accuracy", "f1")} for split, s in chosen.items()},
            "sweep": sweep}


@torch.no_grad()
def _knn_predict(x_train, y_train, x_query, k, n_classes, temperature=0.07):
    """Cosine-similarity kNN with exp(sim / T) weighted votes (as in DINO's kNN eval)."""
    sims = F.normalize(x_query, dim=1) @ F.normalize(x_train, dim=1).T
    top_sims, top_idx = sims.topk(min(k, len(x_train)), dim=1)
    votes = torch.zeros(len(x_query), n_classes)
    votes.scatter_add_(1, y_train[top_idx], (top_sims / temperature).exp())
    return votes.argmax(dim=1)


def _single_label_classes(val, y_val, test, y_test, n_classes: int) -> dict:
    return {"val": class_scores(_one_hot(val, n_classes), _one_hot(y_val, n_classes)),
            "test": class_scores(_one_hot(test, n_classes), _one_hot(y_test, n_classes))}


def knn_eval(x_train, y_train, x_val, y_val, x_test, y_test, ks=KNN_KS) -> dict:
    xtr, xva, xte = (torch.as_tensor(a, dtype=torch.float32) for a in (x_train, x_val, x_test))
    ytr, yva, yte = (torch.as_tensor(a, dtype=torch.long) for a in (y_train, y_val, y_test))
    n_classes = int(max(ytr.max(), yva.max(), yte.max())) + 1
    sweep, classes = [], []
    for k in ks:
        val, test = (_knn_predict(xtr, ytr, x, k, n_classes) for x in (xva, xte))
        sweep.append({"hparam": k, "val_acc": _accuracy(val, yva), "test_acc": _accuracy(test, yte)})
        classes.append(_single_label_classes(val, yva, test, yte, n_classes))
    return _summary("knn", sweep, classes)


def multilabel_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy summed over classes and averaged over tiles.

    Not averaged over classes: that divides every gradient by the number of classes, so the learning
    rate a task needs would grow with its class count and leave LINEAR_LRS (m-bigearthnet, 43 classes).
    """
    return F.binary_cross_entropy_with_logits(logits, y, reduction="sum") / len(logits)


def _train_linear(x, y, n_classes, lr, iterations, batch_size, seed, multilabel=False):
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
        logits = head(x[idx])
        loss = multilabel_loss(logits, y[idx]) if multilabel else F.cross_entropy(logits, y[idx])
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
    sweep, classes = [], []
    for lr in lrs:
        head = _train_linear(xtr, ytr, n_classes, lr, iterations, batch_size, seed)
        with torch.no_grad():
            val, test = head(xva).argmax(1), head(xte).argmax(1)
        sweep.append({"hparam": lr, "val_acc": _accuracy(val, yva), "test_acc": _accuracy(test, yte)})
        classes.append(_single_label_classes(val, yva, test, yte, n_classes))
    return _summary("linear", sweep, classes)


# --- multi-label ------------------------------------------------------------


def micro_f1(pred, y) -> float:
    """F1 over all (sample, class) decisions pooled together. pred and y are 0/1 arrays of the same shape."""
    pred, y = np.asarray(pred).astype(bool), np.asarray(y).astype(bool)
    tp = int((pred & y).sum())
    fp_fn = int((pred ^ y).sum())
    return 2 * tp / (2 * tp + fp_fn) if tp else 0.0


def mean_average_precision(scores, y) -> float:
    """Mean over classes of the average precision. Classes without a positive in y are left out."""
    scores, y = np.asarray(scores), np.asarray(y)
    present = [c for c in range(y.shape[1]) if y[:, c].any()]
    return float(np.mean([average_precision_score(y[:, c], scores[:, c]) for c in present]))


def _multilabel_scores(scores: torch.Tensor, y: torch.Tensor, threshold: float) -> tuple[float, float, dict]:
    pred, scores, y = scores.numpy() >= threshold, scores.numpy(), y.numpy()
    return micro_f1(pred, y), mean_average_precision(scores, y), class_scores(pred, y)


def _multilabel_summary(method: str, runs: list[tuple]) -> dict:
    """runs: per hyperparameter, (its value, _multilabel_scores on val, _multilabel_scores on test)."""
    sweep = [{"hparam": hparam, "val_acc": val[0], "test_acc": test[0], "val_map": val[1], "test_map": test[1]}
             for hparam, val, test in runs]
    classes = [{"val": val[2], "test": test[2]} for _, val, test in runs]
    best = select_on_val(sweep)  # chosen on val micro-F1
    return {**_summary(method, sweep, classes), "metric": "micro_f1", "val_map": best["val_map"], "test_map": best["test_map"]}


@torch.no_grad()
def _knn_scores_multilabel(x_train, y_train, x_query, k, temperature=0.07):
    """Per class, the share of the exp(sim / T) vote weight held by neighbours that have the class (0 to 1)."""
    sims = F.normalize(x_query, dim=1) @ F.normalize(x_train, dim=1).T
    top_sims, top_idx = sims.topk(min(k, len(x_train)), dim=1)
    weights = (top_sims / temperature).softmax(dim=1)  # softmax = exp weights divided by their sum
    return (weights.unsqueeze(2) * y_train[top_idx]).sum(dim=1)


def knn_eval_multilabel(x_train, y_train, x_val, y_val, x_test, y_test, ks=KNN_KS) -> dict:
    xtr, ytr, xva, yva, xte, yte = (
        torch.as_tensor(a, dtype=torch.float32) for a in (x_train, y_train, x_val, y_val, x_test, y_test))
    runs = [
        (
            k,
            _multilabel_scores(_knn_scores_multilabel(xtr, ytr, xva, k), yva, threshold=0.5),
            _multilabel_scores(_knn_scores_multilabel(xtr, ytr, xte, k), yte, threshold=0.5),
        )
        for k in ks
    ]
    return _multilabel_summary("knn", runs)


def linear_probe_eval_multilabel(
    x_train, y_train, x_val, y_val, x_test, y_test,
    lrs=LINEAR_LRS, iterations=2400, batch_size=32, seed=0,
) -> dict:
    """The linear probe above with one sigmoid output per class, trained with binary cross-entropy."""
    xtr, ytr, xva, yva, xte, yte = (
        torch.as_tensor(a, dtype=torch.float32) for a in (x_train, y_train, x_val, y_val, x_test, y_test))
    batch_size = min(batch_size, len(xtr))
    runs = []
    for lr in lrs:
        head = _train_linear(xtr, ytr, ytr.shape[1], lr, iterations, batch_size, seed, multilabel=True)
        with torch.no_grad():
            runs.append((
                lr,
                _multilabel_scores(head(xva).sigmoid(), yva, threshold=0.5),
                _multilabel_scores(head(xte).sigmoid(), yte, threshold=0.5),
            ))
    return _multilabel_summary("linear", runs)
