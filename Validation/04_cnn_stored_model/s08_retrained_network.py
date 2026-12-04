"""Independently retrained network compared with the stored CNN on map E.

Retrains the dual-branch ResNet-34 with the settings of the main text on the same 862/216
partition: ImageNet initial weights, cross-entropy loss, Adam with learning rate 0.01, step decay
by 0.1 every 10 epochs, 25 epochs, dropout 0.5, batch 32, weights of the last epoch. The training
images are the matplotlib-rendered GASF of every point above 10 nm contact depth (row filter of
the training-image script, H, S and Force A >= 1). The retrained network is applied to map E with
the same rendering and summarised as the mean of 20 Monte Carlo dropout runs (T = 35, seeds 0 to
19); the stored network is summarised on the same basis (seeds 0 to 19 of s03). Reports, for both,
the ROC-AUC against the registered SEM phase, the clear-phase agreement and the share of indents
with mutual information below 0.001, and their correlation and share of differing phases.
The result is approximate, not bit-reproducible (cuDNN): three reruns gave ROC-AUC 0.810 to 0.833,
retained 35 to 42%, r 0.91 to 0.94, so a rerun reproduces the values below only to within the
variation between trainings.

Inputs:  Data/Map-A..Map-E/*.txt, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv,
         Outputs/Validation/04_cnn_stored_model/cache/mc_seeds.npz (s03)
Outputs: Outputs/Validation/04_cnn_stored_model/retrain_seed<seed>_log.csv,
         Outputs/Validation/04_cnn_stored_model/retrain_seed<seed>_mapE.csv,
         Outputs/Validation/04_cnn_stored_model/s08_retrained_network_seed<seed>.json
Article: Supplementary Section 10 (retrained: ROC-AUC 0.824, clear-phase agreement 93.8%, 35% retained;
         stored on the same basis: 0.825, 94.6%, 56%; r = 0.94, 7% of phases differ).
Environment: CNN stack, CUDA GPU required (25 epochs; about 15 min as a single job on an NVIDIA T1000).
usage: python s08_retrained_network.py [seed]   (default 42)
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

from _helpers import (CACHE, MAPS, OUT, MultiResNet34, curve_tensor, features, fc_params, labelled_order, mc_dropout, read_map,
                      sem_table, split_name)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
dev = torch.device("cuda")
names, dy, tr, te = labelled_order()
raw = {m: read_map(m) for m in MAPS}

t0 = time.time()
X = torch.stack([curve_tensor(raw[m][t], "mpl") for m, t in map(split_name, names)])
y = torch.from_numpy(dy).long()
print("training tensors", tuple(X.shape), f"{time.time() - t0:.0f} s", flush=True)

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
    tot, cor, nb = 0.0, 0, 0
    for k in range(0, len(tr), batch):
        ib = tr[perm[k:k + batch].numpy()]
        xb, yb = X[ib].to(dev), y[ib].to(dev)
        opt.zero_grad()
        out = model(xb)
        loss = crit(out, yb)
        loss.backward()
        opt.step()
        tot += loss.item(); cor += (out.argmax(1) == yb).sum().item(); nb += 1
    pt = evaluate(model, X[te])  # monitored only; the last epoch is used
    yt = dy[te]
    log.append(dict(epoch=ep, training_loss=tot / nb, training_accuracy=100 * cor / len(tr), test_correct=int(((pt >= .5) == yt).sum()),
                    validation_f1_weighted=100 * float(f1_score(yt, (pt >= .5).astype(int), average="weighted")), secs=round(time.time() - t0)))
    print(log[-1], flush=True)
    sch.step()
pd.DataFrame(log).to_csv(OUT / f"retrain_seed{seed}_log.csv", index=False)
pt, ptr = evaluate(model, X[te]), evaluate(model, X[tr])
o = dict(seed=seed, epochs=25, batch=batch, test_correct=int(((pt >= .5) == dy[te]).sum()), test_auc=float(roc_auc_score(dy[te], pt)),
         train_correct=int(((ptr >= .5) == dy[tr]).sum()))
del X

# map E, same rendering as the training images; mean of 20 Monte Carlo runs at T = 35
e = np.load(CACHE / "mc_seeds.npz")
tests = e["tests"]
F = sem_table(tests)
ysem, clear = F.sem_phase_WC.values.astype(int), F.clear.values
model.eval()
z = features(model, dev, (curve_tensor(raw["Map-E"][str(t)], "mpl") for t in tests)).double()
w, b = fc_params(model)
R = [mc_dropout(z, w, b, 35, s) for s in range(20)]
rp, rm = np.mean([r["p1"] for r in R], axis=0), np.mean([r["MI"] for r in R], axis=0)
sp, sm = e["p1"][:20].mean(axis=0), e["MI"][:20].mean(axis=0)
summ = lambda p, mi: dict(auc=float(roc_auc_score(ysem, p)), clear=float(((p >= .5) == ysem)[clear].mean()), MI_lt_0p001=float((mi < 1e-3).mean()))
o["same_basis"] = dict(stored=summ(sp, sm), retrained=summ(rp, rm), r=float(np.corrcoef(rp, sp)[0, 1]), phases_differ=float(((rp >= .5) != (sp >= .5)).mean()))
pd.DataFrame(dict(Test=tests, P_retrained=rp, MI_retrained=rm, P_stored=sp, MI_stored=sm)).to_csv(OUT / f"retrain_seed{seed}_mapE.csv", index=False)
json.dump(o, open(OUT / f"s08_retrained_network_seed{seed}.json", "w"), indent=1)
print(json.dumps(o, indent=1))
