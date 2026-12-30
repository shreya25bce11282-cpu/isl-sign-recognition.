"""
experiments.py : the results table for the report.

Question 1: how does accuracy drop when we have fewer training videos per sign (3, 5, 10, all)?
Question 2: does the face (lips and eyebrows) help?  Does augmentation help?

    python experiments.py --keypoints keypoints --grid quick     (about 6 runs, test the pipeline)
    python experiments.py --keypoints keypoints --grid full      (30 runs, for the report)

Results are appended to results.csv after every run, so you can stop and continue later.
"""
import argparse
import csv
import os

import numpy as np

from train import run

FIELDS = ["face", "aug", "k", "seed", "n_train", "val_acc", "test_acc", "top5"]


def configs(grid):
    if grid == "quick":
        return [(f, 1, k, 0) for f in (0, 1) for k in (5, 0)] + [(1, 0, 0, 0), (0, 0, 0, 0)]
    cfg = [(f, 1, k, s) for f in (0, 1) for k in (3, 5, 10, 0) for s in (0, 1, 2)]
    cfg += [(0, 0, k, s) for k in (5, 0) for s in (0, 1, 2)]      # no augmentation, no face
    return cfg


def read_results(path):
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(open(path)))


def make_plot_and_table(rows, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {}
    for r in rows:
        key = (int(r["face"]), int(r["aug"]))
        groups.setdefault(key, {}).setdefault(int(r["k"]), []).append(float(r["test_acc"]))
    ks = sorted({int(r["k"]) for r in rows}, key=lambda v: (v == 0, v))   # 3,5,10,all
    labels = [str(k) if k else "all" for k in ks]

    plt.figure(figsize=(7, 4.5))
    print("\n| setting | " + " | ".join(f"k={l}" for l in labels) + " |")
    print("|---|" + "---|" * len(ks))
    for (face, aug), d in sorted(groups.items()):
        name = f"face={'yes' if face else 'no'}, augmentation={'yes' if aug else 'no'}"
        xs, ms, ss, cells = [], [], [], []
        for i, k in enumerate(ks):
            v = d.get(k)
            if v:
                xs.append(i)
                ms.append(100 * np.mean(v))
                ss.append(100 * np.std(v))
                cells.append(f"{100*np.mean(v):.1f} +- {100*np.std(v):.1f}")
            else:
                cells.append("-")
        print(f"| {name} | " + " | ".join(cells) + " |")
        plt.errorbar(xs, ms, yerr=ss, marker="o", capsize=3, label=name)
    plt.xticks(range(len(ks)), labels)
    plt.xlabel("training videos per sign")
    plt.ylabel("test accuracy (%)")
    plt.title("Accuracy vs amount of training data")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print("\nsaved", out_png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", default="keypoints")
    ap.add_argument("--grid", choices=["quick", "full"], default="quick")
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--width", type=int, default=64)
    a = ap.parse_args()

    done = {(r["face"], r["aug"], r["k"], r["seed"]) for r in read_results(a.results)}
    todo = [c for c in configs(a.grid) if tuple(map(str, c)) not in done]
    print(len(todo), "runs to do")
    new_file = not os.path.exists(a.results)
    for n, (face, aug, k, seed) in enumerate(todo, 1):
        print(f"\n=== run {n}/{len(todo)}: face={face} aug={aug} k={k or 'all'} seed={seed} ===")
        res = run(a.keypoints, None, face, aug, k or None, seed, epochs=a.epochs,
                  width=a.width, verbose=False)
        print(f"test accuracy {res['test_acc']:.3f}")
        with open(a.results, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
                new_file = False
            w.writerow({k_: res[k_] for k_ in FIELDS})
    make_plot_and_table(read_results(a.results), "fewshot_curve.png")
