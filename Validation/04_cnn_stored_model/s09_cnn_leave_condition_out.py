"""Leave-one-acquisition-condition-out validation of the CNN.

The network is retrained with the settings of the main text (ImageNet initial weights,
cross-entropy, Adam lr 0.01, step decay 0.1 every 10 epochs, 25 epochs, last epoch, dropout 0.5,
batch 32) on the labelled curves of one acquisition condition and tested on those of the other:
trained on maps A and B, tested on maps C and D (573 curves, 286 WC), and the reverse (505 curves,
302 WC), with three seeds each. Inputs are the matplotlib-rendered GASF images of every point
above 10 nm contact depth (all 1078 labelled curves). Each network is also applied to map E
(same rendering, eval mode) and scored against the registered SEM phase. Outputs are
deterministic (eval mode); 95% intervals from 2000 bootstrap resamples. GPU training is not
bit-reproducible (cuDNN autotuning), so a rerun reproduces the ranges only approximately.

Inputs:  Data/Map-A..Map-E/*.txt, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv
Outputs: Outputs/Validation/04_cnn_stored_model/loco_<fold>_s<seed>.json and _log.csv,
         Outputs/Validation/04_cnn_stored_model/s09_cnn_leave_condition_out.json (summary)
Article: Supplementary Section 7 and Supplementary Table 2, network rows (trained on C/D: ROC-AUC 0.981 to 0.984,
         accuracy 96.6 to 97.8%; trained on A/B: 0.909 to 0.966, 72.8 to 82.9%; map E ROC-AUC 0.840 to 0.846 and
         0.750 to 0.789).
Environment: CNN stack, CUDA GPU required (six trainings).
usage: python s09_cnn_leave_condition_out.py <trainAB_testCD|trainCD_testAB> <seed>
       python s09_cnn_leave_condition_out.py all        (both folds, seeds 0-2, then the summary)
       python s09_cnn_leave_condition_out.py summary
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score

from _helpers import MAPS, OUT, MultiResNet34, curve_tensor, labelled_order, read_map, sem_table, split_name

FOLDS = ("trainAB_testCD", "trainCD_testAB")


def ci(yt, p, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(B):
        j = rng.integers(0, len(yt), len(yt))
        if yt[j].min() != yt[j].max():
            v.append([roc_auc_score(yt[j], p[j]), ((p[j] >= .5) == yt[j]).mean()])
    return np.percentile(np.array(v), [2.5, 97.5], axis=0).T.tolist()


def summary():
    S = {}
    for fold in FOLDS:
        rs = [json.load(open(f)) for f in sorted(OUT.glob(f"loco_{fold}_s*.json"))]
        if rs:
            S[fold] = {k: [float(min(r[k] for r in rs)), float(max(r[k] for r in rs))] for k in ("test_auc", "test_acc", "mapE_auc_SEM")}
            S[fold]["seeds"] = [r["seed"] for r in rs]
    json.dump(S, open(OUT / "s09_cnn_leave_condition_out.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


def run(fold, seed, X, dy, maps, XE, ysem):
    dev = torch.device("cuda")
    a = np.isin(maps, ["A", "B"]) if fold == "trainAB_testCD" else ~np.isin(maps, ["A", "B"])
    tr, te = np.where(a)[0], np.where(~a)[0]
    y = torch.from_numpy(dy).long()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    def evaluate(model, Xs, bs=64):
        model.eval()
        with torch.no_grad():
            return torch.cat([torch.softmax(model(Xs[k:k + bs].to(dev)).float(), 1)[:, 1].cpu() for k in range(0, len(Xs), bs)]).numpy()

    model = MultiResNet34(num_classes=2, num_curves=2, use_pretrained=True, dropout_prob=0.5).to(dev)
    crit = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.1)
    log, t0, batch = [], time.time(), 32
    for ep in range(1, 26):
        model.train()
        perm = torch.randperm(len(tr))
        tot, nb = 0.0, 0
        for k in range(0, len(tr), batch):
            ib = tr[perm[k:k + batch].numpy()]
            opt.zero_grad()
            loss = crit(model(X[ib].to(dev)), y[ib].to(dev))
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        log.append(dict(epoch=ep, training_loss=tot / nb, secs=round(time.time() - t0)))
        print(fold, seed, log[-1], flush=True)
        sch.step()
    tag = f"loco_{fold}_s{seed}"
    pd.DataFrame(log).to_csv(OUT / f"{tag}_log.csv", index=False)
    pt, yt = evaluate(model, X[te]), dy[te]
    pr = (pt >= .5).astype(int)
    c = ci(yt, pt)
    pE = evaluate(model, XE)
    o = dict(fold=fold, seed=seed, n_train=int(len(tr)), n_test=int(len(te)), n_test_WC=int(yt.sum()), test_correct=int((pr == yt).sum()),
             test_auc=float(roc_auc_score(yt, pt)), ci95_auc=c[0], test_acc=float((pr == yt).mean()), ci95_acc=c[1],
             confusion_rows_true_binder_WC=confusion_matrix(yt, pr).tolist(), recall_WC=float(pr[yt == 1].mean()),
             recall_binder=float(1 - pr[yt == 0].mean()), mapE_auc_SEM=float(roc_auc_score(ysem, pE)))
    json.dump(o, open(OUT / f"{tag}.json", "w"), indent=1)
    print(json.dumps(o, indent=1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(); sys.exit()
    jobs = [(f, s) for f in FOLDS for s in (0, 1, 2)] if sys.argv[1] == "all" else [(sys.argv[1], int(sys.argv[2]))]
    names, dy, _, _ = labelled_order()
    maps = np.array([n[4] for n in names])
    raw = {m: read_map(m) for m in MAPS}
    X = torch.stack([curve_tensor(raw[m][t], "mpl") for m, t in map(split_name, names)])
    F = sem_table()
    XE = torch.stack([curve_tensor(raw["Map-E"][str(t)], "mpl") for t in F.index])
    for f, s in jobs:
        run(f, s, X, dy, maps, XE, F.sem_phase_WC.values.astype(int))
    summary()
