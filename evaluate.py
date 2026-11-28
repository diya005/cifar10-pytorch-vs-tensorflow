"""Compare both runs: per-class metrics, confusion matrices, results table."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
RUNS = {"PyTorch": Path("runs/pytorch"), "TensorFlow": Path("runs/tensorflow")}


def plot_confusion(cm, title, path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=7)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    rows = []
    for name, d in RUNS.items():
        if not (d / "metrics.json").exists():
            print(f"skipping {name}: no results in {d}")
            continue
        preds, labels = np.load(d / "test_preds.npy"), np.load(d / "test_labels.npy")
        m = json.loads((d / "metrics.json").read_text())

        print(f"\n=== {name} ===")
        print(classification_report(labels, preds, target_names=CLASSES, digits=3))
        plot_confusion(confusion_matrix(labels, preds), f"{name} confusion matrix (row-normalised)",
                       d / "confusion_matrix.png")
        rows.append((name, m["test_acc"], m["best_val_acc"], m["params"], m["train_seconds"]))

    lines = ["| Framework | Test acc | Best val acc | Params | Train time (s) |",
             "|---|---|---|---|---|"]
    lines += [f"| {n} | {t:.4f} | {v:.4f} | {p:,} | {s:.0f} |" for n, t, v, p, s in rows]
    Path("results.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
