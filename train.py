"""
train.py : train the ST-GCN on the skeleton files.

Main model (all training videos):
    python train.py --keypoints keypoints --out runs/main --face 1 --aug 1
Only 5 training videos per sign:
    python train.py --keypoints keypoints --out runs/k5 --k 5
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from skeleton import make_splits, few_shot
from model import SignDataset, STGCN


def load_index(kp_dir):
    """keypoints/<sign>/<video>.npy -> files, label ids, class names"""
    files, names = [], []
    for cls in sorted(os.listdir(kp_dir)):
        d = os.path.join(kp_dir, cls)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".npy"):
                files.append(os.path.join(d, f))
                names.append(cls)
    classes = sorted(set(names))
    y = [classes.index(n) for n in names]
    return files, y, classes


def get_splits(files, y, kp_dir, split_json=None):
    if split_json:                           # optional: your own (e.g. official) split
        sp = json.load(open(split_json))
        pos = {os.path.relpath(f, kp_dir).replace("\\", "/"): i for i, f in enumerate(files)}
        pick = lambda key: [pos[p] for p in sp[key] if p in pos]
        return pick("train"), pick("val"), pick("test")
    return make_splits(y, seed=0)            # fixed seed: every experiment uses the same test set


@torch.no_grad()
def predict(model, ds, device, batch=64):
    model.eval()
    out = []
    for x, _ in DataLoader(ds, batch_size=batch):
        out.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    return np.concatenate(out)


def accuracy(probs, y):
    y = np.array(y)
    top1 = float((probs.argmax(1) == y).mean())
    k = min(5, probs.shape[1])
    top5 = float(np.mean([y[i] in np.argsort(-probs[i])[:k] for i in range(len(y))]))
    return top1, top5


def run(kp_dir, out_dir=None, face=1, aug=1, k=None, seed=0, epochs=60, min_steps=800,
        batch=32, width=64, lr=2e-3, split_json=None, verbose=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    files, y, classes = load_index(kp_dir)
    tr, va, te = get_splits(files, y, kp_dir, split_json)
    tr = few_shot(tr, y, k, seed)
    if verbose:
        print(f"{len(classes)} signs | train {len(tr)} | val {len(va)} | test {len(te)} | device {device}")

    ds_tr = SignDataset([files[i] for i in tr], [y[i] for i in tr], face, train=bool(aug), seed=seed)
    ds_va = SignDataset([files[i] for i in va], [y[i] for i in va], face)
    ds_te = SignDataset([files[i] for i in te], [y[i] for i in te], face)

    batch = min(batch, len(ds_tr))
    steps = math.ceil(len(ds_tr) / batch)
    epochs = max(epochs, math.ceil(min_steps / steps))   # tiny training sets still get enough steps
    loader = DataLoader(ds_tr, batch_size=batch, shuffle=True, drop_last=len(ds_tr) > batch)

    model = STGCN(len(classes), face, width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    log, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, t in loader:
            x, t = x.to(device), t.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), t)
            loss.backward()
            opt.step()
            tot += loss.item() * len(t)
            n += len(t)
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            va_acc = accuracy(predict(model, ds_va, device), [y[i] for i in va])[0]
            log.append((ep, tot / n, va_acc))
            if verbose:
                print(f"epoch {ep}/{epochs} loss {tot/n:.3f} val acc {va_acc:.3f} ({(time.time()-t0)/60:.1f} min)")

    # we always use the LAST epoch, so the test set is never used to pick a model
    p_te = predict(model, ds_te, device)
    top1, top5 = accuracy(p_te, [y[i] for i in te])
    res = dict(face=face, aug=aug, k=0 if k is None else k, seed=seed, n_train=len(tr),
               val_acc=log[-1][2], test_acc=top1, top5=top5)
    if verbose:
        print(f"TEST accuracy {top1:.3f} | top-5 {top5:.3f}")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        torch.save({"state": model.state_dict(), "classes": classes, "face": face,
                    "T": 64, "width": width}, os.path.join(out_dir, "model.pt"))
        np.savez(os.path.join(out_dir, "test_preds.npz"),
                 y_true=np.array([y[i] for i in te]), probs=p_te)
        rel = lambda ids: [os.path.relpath(files[i], kp_dir).replace("\\", "/") for i in ids]
        json.dump({"train": rel(tr), "val": rel(va), "test": rel(te)},
                  open(os.path.join(out_dir, "splits.json"), "w"), indent=1)
        with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_loss", "val_acc"])
            w.writerows(log)
        json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", default="keypoints")
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--face", type=int, default=1, help="1 = use lip and eyebrow points")
    ap.add_argument("--aug", type=int, default=1, help="1 = augmentation on")
    ap.add_argument("--k", type=int, default=None, help="training videos per sign (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--width", type=int, default=64, help="use 32 for a faster, smaller model")
    ap.add_argument("--split_json", default=None)
    a = ap.parse_args()
    run(a.keypoints, a.out, a.face, a.aug, a.k, a.seed, a.epochs, width=a.width,
        split_json=a.split_json)
