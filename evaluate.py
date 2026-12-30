"""
evaluate.py : honest analysis of the main model on the test videos.

    python evaluate.py --run runs/main

Makes: metrics.txt, confusion_matrix.png, per_class_accuracy.png, confused_pairs.csv
inside the run folder.
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    a = ap.parse_args()

    ck = torch.load(os.path.join(a.run, "model.pt"), map_location="cpu")
    classes = ck["classes"]
    d = np.load(os.path.join(a.run, "test_preds.npz"))
    y, probs = d["y_true"], d["probs"]
    pred = probs.argmax(1)
    C = len(classes)

    cm = np.zeros((C, C), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1

    top1 = (pred == y).mean()
    top5 = np.mean([y[i] in np.argsort(-probs[i])[:min(5, C)] for i in range(len(y))])
    per_class = np.array([cm[i, i] / max(cm[i].sum(), 1) for i in range(C)])

    # most confused pairs
    pairs = [(cm[i, j], classes[i], classes[j]) for i in range(C) for j in range(C)
             if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    with open(os.path.join(a.run, "confused_pairs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["times", "true_sign", "predicted_as"])
        w.writerows(pairs[:20])

    with open(os.path.join(a.run, "metrics.txt"), "w") as f:
        f.write(f"test videos: {len(y)}\ntop-1 accuracy: {100*top1:.1f}%\ntop-5 accuracy: {100*top5:.1f}%\n")
        f.write(f"signs with 100% accuracy: {(per_class == 1).sum()} of {C}\n")
        f.write(f"signs below 50% accuracy: {(per_class < 0.5).sum()}\n\nmost confused pairs:\n")
        for n, t, p in pairs[:10]:
            f.write(f"  {t}  ->  {p}   ({n} times)\n")
    print(open(os.path.join(a.run, "metrics.txt")).read())

    plt.figure(figsize=(9, 8))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(label="videos")
    plt.xlabel("predicted sign")
    plt.ylabel("true sign")
    plt.title(f"Confusion matrix (top-1 {100*top1:.1f}%)")
    if C <= 60:
        plt.xticks(range(C), classes, rotation=90, fontsize=6)
        plt.yticks(range(C), classes, fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(a.run, "confusion_matrix.png"), dpi=150)
    plt.close()

    order = np.argsort(per_class)
    plt.figure(figsize=(8, max(5, C * 0.18)))
    plt.barh([classes[i] for i in order], 100 * per_class[order], color="tab:blue")
    plt.xlabel("accuracy (%)")
    plt.title("Accuracy per sign (worst at the bottom)")
    plt.yticks(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(a.run, "per_class_accuracy.png"), dpi=150)
    print("saved plots and confused_pairs.csv in", a.run)


if __name__ == "__main__":
    main()
