"""Visualizations for the 8-class RGB image recognition lab."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import confusion_matrix


def save_dataset_samples(dataset, out_path: str | Path) -> None:
    """Save a 3x8 grid showing 3 sample images for each of the 8 classes."""
    fig, axes = plt.subplots(3, 8, figsize=(13.5, 5.6), dpi=150)
    fig.suptitle(
        "Приклади зображень зі спільного датасету (28×28 RGB, 8 класів, 2 800 картинок)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    for c_idx, cname in enumerate(dataset.class_names):
        matches = np.where(dataset.y_train == c_idx)[0][:3]
        for row, m_idx in enumerate(matches):
            ax = axes[row, c_idx]
            ax.imshow(dataset.X_train[m_idx], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(cname, fontsize=11, fontweight="bold", pad=6)
            for spine in ax.spines.values():
                spine.set_edgecolor("#bdc3c7")
                spine.set_linewidth(1.0)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_accuracy_and_training(results: list[dict], out_path: str | Path) -> None:
    """Save Test Accuracy bar chart and Validation Accuracy training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    fig.suptitle(
        "Прогрес якості на 1 датасеті: від лінійної моделі до згорткової мережі (CNN)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    names = [
        f"1. Linear\n({results[0]['params']:,} парам.)",
        f"2. Neural MLP\n({results[1]['params']:,} парам.)",
        f"3. CNN\n({results[2]['params']:,} парам.)",
    ]
    accs = [r["test"]["accuracy"] * 100.0 for r in results]
    colors = ["#7f8c8d", "#2980b9", "#27ae60"]

    bars = axes[0].bar(names, accs, color=colors, width=0.55, edgecolor="#2c3e50", linewidth=0.9)
    axes[0].set_title("Точність на тестовій вибірці (Accuracy %)")
    axes[0].set_ylabel("Точність (%)")
    axes[0].set_ylim(0, 110)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, accs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    line_labels = ["1. Linear Softmax", "2. Neural MLP", "3. CNN (Згорткова)"]
    markers = ["^", "o", "s"]
    for r, col, lbl, mk in zip(results, colors, line_labels, markers):
        hist = r["history"]
        axes[1].plot(
            hist["epochs"],
            [a * 100.0 for a in hist["val_acc"]],
            color=col,
            marker=mk,
            markersize=4,
            linewidth=2.0,
            label=lbl,
        )
    axes[1].set_title("Ріст точності на валідації по епохах")
    axes[1].set_xlabel("Епоха навчання")
    axes[1].set_ylabel("Валідаційна точність (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_predictions_comparison(
    X_test: np.ndarray,
    y_test: np.ndarray,
    probs_list: list[np.ndarray],
    class_names: list[str],
    out_path: str | Path,
) -> None:
    """Show 8 test images (1 per class) with predictions from all 3 models."""
    p1, p2, p3 = [np.argmax(pr, axis=-1) for pr in probs_list]

    chosen: list[int] = []
    for cid in range(len(class_names)):
        candidates = np.where(y_test == cid)[0]
        # Prefer an interesting example where CNN is right and an earlier model got it wrong
        interesting = [
            int(i) for i in candidates if p3[i] == cid and (p1[i] != cid or p2[i] != cid)
        ]
        if interesting:
            chosen.append(interesting[0])
        else:
            right_cnn = [int(i) for i in candidates if p3[i] == cid]
            chosen.append(right_cnn[0] if right_cnn else int(candidates[0]))

    fig, axes = plt.subplots(2, 4, figsize=(13.8, 7.6), dpi=150)
    fig.suptitle(
        "Що на картинці? Порівняння передбачень трьох моделей на тестових зображеннях",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    short_names = ["1. Linear", "2. MLP", "3. CNN"]
    for slot, idx in enumerate(chosen):
        ax = axes[slot // 4, slot % 4]
        ax.imshow(X_test[idx], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

        true_cid = int(y_test[idx])
        ax.set_title(f"Насправді: {class_names[true_cid]}", fontsize=11, fontweight="bold", pad=6)

        # Render colored prediction lines below the image
        y_offsets = [-0.14, -0.27, -0.40]
        for m_i, (pr, sname, y_off) in enumerate(zip(probs_list, short_names, y_offsets)):
            pred_cid = int(np.argmax(pr[idx]))
            conf = float(pr[idx, pred_cid]) * 100.0
            ok = pred_cid == true_cid
            mark = "OK" if ok else "Х"
            color = "#1e8449" if ok else "#c0392b"
            txt = f"{sname}: {class_names[pred_cid]} ({conf:.0f}%) [{mark}]"
            ax.text(
                0.5,
                y_off,
                txt,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9.0,
                fontweight="bold" if m_i == 2 or not ok else "normal",
                color=color,
            )

    fig.subplots_adjust(hspace=0.58, wspace=0.22, top=0.90, bottom=0.10, left=0.04, right=0.96)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices(
    y_test: np.ndarray,
    probs1: np.ndarray,
    probs3: np.ndarray,
    class_names: list[str],
    out_path: str | Path,
) -> None:
    """Compare confusion matrices of Model 1 (Linear) vs Model 3 (CNN)."""
    cm1 = confusion_matrix(np.argmax(probs1, axis=-1), y_test, len(class_names))
    cm3 = confusion_matrix(np.argmax(probs3, axis=-1), y_test, len(class_names))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=150)
    fig.suptitle(
        "Матриці помилок: де помилялась проста модель і як виправила CNN",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    for ax, cm, title, cmap in [
        (axes[0], cm1, "1. Linear Softmax (багато плутанини)", "Oranges"),
        (axes[1], cm3, "3. CNN (майже ідеальна діагональ)", "Greens"),
    ]:
        im = ax.imshow(cm, cmap=cmap)
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
        ax.set_yticklabels(class_names, fontsize=9)
        ax.set_xlabel("Передбачений клас")
        ax.set_ylabel("Справжній клас")
        ax.set_title(title, fontsize=11, fontweight="bold")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = int(cm[i, j])
                if val > 0:
                    ax.text(
                        j,
                        i,
                        str(val),
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        fontweight="bold" if i == j else "normal",
                        color="white" if val > thresh else "#1b2631",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_cnn_feature_maps(
    cnn_model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    out_path: str | Path,
) -> None:
    """Visualize an input image and 6 activation maps learned by CNN Conv1."""
    # Pick a rocket or house example for crystal-clear visual edges
    target_idx = int(np.where(y_test == 6)[0][0])
    img = X_test[target_idx]
    label = class_names[int(y_test[target_idx])]
    acts = cnn_model.get_conv1_activations(img)  # (26, 26, 12)

    # Select 6 filters with strongest total activation energy
    energies = np.sum(acts, axis=(0, 1))
    top6 = np.argsort(energies)[::-1][:6]

    fig, axes = plt.subplots(1, 7, figsize=(14, 2.8), dpi=150)
    fig.suptitle(
        f"Як CNN бачить картинку «{label}»: оригінал і 6 карт ознак першого згорткового шару",
        fontsize=12,
        fontweight="bold",
        y=1.04,
    )

    axes[0].imshow(img, interpolation="nearest")
    axes[0].set_title(f"Вхід:\n{label}", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    for col_i, f_idx in enumerate(top6, start=1):
        ax = axes[col_i]
        ax.imshow(acts[:, :, f_idx], cmap="inferno", interpolation="nearest")
        ax.set_title(f"Фільтр #{f_idx + 1}", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
