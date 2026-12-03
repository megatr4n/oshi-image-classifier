"""Лабораторна робота з ОШІ: Розпізнавання зображень (1 датасет -> 3 дедалі кращі моделі)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.dataset import build_or_load_dataset
from src.models.linear_clf import LinearImageClassifier
from src.models.mlp_clf import MLPImageClassifier
from src.models.cnn_clf import CNNImageClassifier
from src.plotting import (
    save_accuracy_and_training,
    save_cnn_feature_maps,
    save_confusion_matrices,
    save_dataset_samples,
    save_predictions_comparison,
)


def main() -> None:
    root = Path(__file__).resolve().parent
    dataset_path = root / "data" / "dataset.npz"
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    dataset = build_or_load_dataset(dataset_path, samples_per_class=350, seed=42)

    print("=" * 76)
    print("ЛАБОРАТОРНА РОБОТА (ОШІ): РОЗПІЗНАВАННЯ ЗОБРАЖЕНЬ (3 МОДЕЛІ НА 1 ДАТАСЕТІ)")
    print("=" * 76)
    print(f"Класи ({dataset.num_classes}): {', '.join(dataset.class_names)}")
    print(f"Розмір картинки: 28x28 RGB")
    print(
        f"Розбиття: train={len(dataset.X_train):,}, "
        f"val={len(dataset.X_val):,}, test={len(dataset.X_test):,}"
    )
    print("-" * 76)

    # 1. Model 1: Linear Softmax
    m1 = LinearImageClassifier(num_classes=dataset.num_classes, seed=42)
    t0 = time.perf_counter()
    h1 = m1.fit(dataset.X_train, dataset.y_train, dataset.X_val, dataset.y_val, epochs=25, seed=42)
    t1 = time.perf_counter() - t0
    print(f"[Готово] {m1.name} | параметрів={m1.num_parameters():,} | час={t1:.2f}с")

    # 2. Model 2: Neural MLP
    m2 = MLPImageClassifier(num_classes=dataset.num_classes, dropout=0.15, seed=42)
    t0 = time.perf_counter()
    h2 = m2.fit(dataset.X_train, dataset.y_train, dataset.X_val, dataset.y_val, epochs=25, seed=42)
    t2 = time.perf_counter() - t0
    print(f"[Готово] {m2.name} | параметрів={m2.num_parameters():,} | час={t2:.2f}с")

    # 3. Model 3: CNN
    m3 = CNNImageClassifier(num_classes=dataset.num_classes, dropout=0.10, seed=42)
    t0 = time.perf_counter()
    h3 = m3.fit(dataset.X_train, dataset.y_train, dataset.X_val, dataset.y_val, epochs=18, seed=42)
    t3 = time.perf_counter() - t0
    print(f"[Готово] {m3.name} | параметрів={m3.num_parameters():,} | час={t3:.2f}с")

    models = [(m1, t1, h1), (m2, t2, h2), (m3, t3, h3)]
    summary = []
    test_probs = []

    print("\n" + "=" * 76)
    print(f"{'Модель':<32} {'Парам.':>9} {'Val Acc':>9} {'Test Acc':>10} {'Top-2':>8} {'Test Loss':>10}")
    print("-" * 76)
    for model, train_sec, hist in models:
        va = model.evaluate(dataset.X_val, dataset.y_val)
        te = model.evaluate(dataset.X_test, dataset.y_test)
        probs = model.predict_probs(dataset.X_test)
        test_probs.append(probs)
        print(
            f"{model.name:<32} {model.num_parameters():>9,} "
            f"{va['accuracy']*100:>8.2f}% {te['accuracy']*100:>9.2f}% "
            f"{te['top2_acc']*100:>7.2f}% {te['loss']:>10.4f}"
        )
        summary.append(
            {
                "name": model.name,
                "params": model.num_parameters(),
                "train_seconds": round(train_sec, 3),
                "val": va,
                "test": te,
                "history": hist,
            }
        )
    print("=" * 76)

    acc1 = summary[0]["test"]["accuracy"]
    acc2 = summary[1]["test"]["accuracy"]
    acc3 = summary[2]["test"]["accuracy"]
    assert acc3 > acc2 > acc1, f"Expected acc3 > acc2 > acc1, got {acc1:.3f}, {acc2:.3f}, {acc3:.3f}"
    print(
        f"\nРіст точності на тесті: {acc1*100:.1f}% -> {acc2*100:.1f}% "
        f"(+{(acc2-acc1)*100:.1f} п.п.) -> {acc3*100:.1f}% (+{(acc3-acc2)*100:.1f} п.п.)"
    )

    # Save metrics and 5 visual images
    payload = {
        "classes": dataset.class_names,
        "splits": {
            "train": int(len(dataset.X_train)),
            "val": int(len(dataset.X_val)),
            "test": int(len(dataset.X_test)),
        },
        "models": summary,
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    save_dataset_samples(dataset, results_dir / "dataset_samples.png")
    save_accuracy_and_training(summary, results_dir / "accuracy_and_training.png")
    save_predictions_comparison(
        dataset.X_test, dataset.y_test, test_probs, dataset.class_names, results_dir / "predictions_comparison.png"
    )
    save_confusion_matrices(
        dataset.y_test, test_probs[0], test_probs[2], dataset.class_names, results_dir / "confusion_matrix.png"
    )
    save_cnn_feature_maps(
        m3, dataset.X_test, dataset.y_test, dataset.class_names, results_dir / "cnn_feature_maps.png"
    )

    print("\nЗбережені візуалізації в results/:")
    for fn in [
        "dataset_samples.png",
        "accuracy_and_training.png",
        "predictions_comparison.png",
        "confusion_matrix.png",
        "cnn_feature_maps.png",
    ]:
        print(f"  - {results_dir / fn}")


if __name__ == "__main__":
    main()
