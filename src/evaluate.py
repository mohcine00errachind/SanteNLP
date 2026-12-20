"""Metrics shared by every classifier, so all models are scored the same way.

Also the Phase 5 evaluation (run as a script), which uses only the saved test
predictions of the Phase 4 comparison (no training):
  1. confusion matrices of the baseline and BERT "head" (main model, and the
     5 seed models added together), saved as PNG;
  2. operative vs non-operative reports: errors and where the errors go;
  3. a bootstrap over test reports: how much the scores would move with a
     different test set of the same size (the seed std does not include this);
  4. the Gastroenterology bias of BERT (confusions Urology / Ob-Gyn -> Gastro).

Run: python -m src.evaluate --config configs/evaluate.yaml
"""

import argparse
import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    """Accuracy, macro precision/recall/F1, per-class scores, confusion matrix.

    Macro = the average over classes, each class counting equally. With
    imbalanced classes this is fairer than accuracy, which is dominated by
    the largest class.
    """
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    per_class = {
        label: {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1": round(report[label]["f1-score"], 4),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "per_class": per_class,
        # rows = true label, columns = predicted label, in the order of "labels"
        "confusion_matrix": {
            "labels": labels,
            "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


def subset_macro_f1(y_true, y_pred) -> float:
    """Macro-F1 over the classes present in y_true only.

    On a subset of the test set some classes can be missing (e.g. there is no
    operative Neurology report). Plain macro-F1 would count such a class as
    F1 = 0 and pull the average down for no reason.
    """
    present = sorted(set(y_true))
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def mcnemar_p(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: are models A and B really different on this test set?

    Only the reports where exactly one model is right count:
      a_only = A right, B wrong;  b_only = B right, A wrong.
    If both models were equally good, each such report would be a coin flip,
    so the p-value is a two-sided binomial test with probability 1/2.
    """
    a_ok = [p == y for p, y in zip(pred_a, y_true)]
    b_ok = [p == y for p, y in zip(pred_b, y_true)]
    a_only = sum(a and not b for a, b in zip(a_ok, b_ok))
    b_only = sum(b and not a for a, b in zip(a_ok, b_ok))
    n, k = a_only + b_only, min(a_only, b_only)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"a_only_right": a_only, "b_only_right": b_only, "p_value": round(p, 4)}


# ---------------------------------------------------------------------------
# Phase 5 evaluation
# ---------------------------------------------------------------------------

def confusion_counts(table: pd.DataFrame, columns: list[str], labels: list[str]) -> np.ndarray:
    """Confusion matrix (rows = true, columns = predicted), added over several prediction columns.

    With the 5 seed columns, each report counts 5 times: the matrix shows which
    confusions are stable across training runs and which happen only once.
    """
    return sum(confusion_matrix(table["label"], table[c], labels=labels) for c in columns)


def bootstrap_macro_f1(y_true, preds: dict, n: int, seed: int) -> dict:
    """Paired bootstrap over test reports.

    Draw n new test sets of the same size by sampling reports with replacement,
    and score every model on the *same* draw. This gives a 95% interval for each
    model's macro-F1 and for the difference between two models: how much the
    scores depend on which reports ended up in the test set.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    p = {name: np.asarray(v) for name, v in preds.items()}
    scores = {name: [] for name in p}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        for name in p:
            scores[name].append(subset_macro_f1(y[idx], p[name][idx]))
    out = {}
    for name, s in scores.items():
        lo, hi = np.percentile(s, [2.5, 97.5])
        out[name] = {"ci95": [round(float(lo), 4), round(float(hi), 4)]}
    names = list(p)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            diff = np.array(scores[b]) - np.array(scores[a])
            lo, hi = np.percentile(diff, [2.5, 97.5])
            out[f"{b}_minus_{a}"] = {
                "mean": round(float(diff.mean()), 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                # share of resampled test sets where b scores higher than a
                "share_b_better": round(float((diff > 0).mean()), 4),
            }
    return out


def errors_by_type(table: pd.DataFrame, columns: list[str]) -> dict:
    """Errors on operative vs non-operative reports, and which class the errors go to."""
    out = {}
    for name, mask in [("operative", table["operative"]), ("non_operative", ~table["operative"])]:
        t = table[mask]
        wrong = [p for c in columns for y, p in zip(t["label"], t[c]) if y != p]
        n_pred = len(t) * len(columns)
        out[name] = {
            "n_reports": int(len(t)),
            "predictions": int(n_pred),
            "errors": len(wrong),
            "error_rate": round(len(wrong) / n_pred, 4),
            "errors_go_to": {k: int(v) for k, v in pd.Series(wrong, dtype=str).value_counts().items()},
        }
    return out


def plot_confusions(matrices: dict, labels: list[str], path) -> None:
    """One heatmap per matrix, side by side, with the count written in every non-zero cell."""
    import matplotlib
    matplotlib.use("Agg")  # no window, just save the file
    import matplotlib.pyplot as plt

    short = [lab.split(" / ")[0].split(" - ")[0] for lab in labels]  # "Cardiovascular", "ENT", ...
    fig, axes = plt.subplots(1, len(matrices), figsize=(6.2 * len(matrices), 5.6), constrained_layout=True)
    for ax, (title, m) in zip(np.atleast_1d(axes), matrices.items()):
        # One hue, light = few, dark = many. sqrt so that small off-diagonal
        # counts stay visible next to the large diagonal.
        ax.imshow(np.sqrt(m), cmap="Blues")
        for i in range(len(labels)):
            for j in range(len(labels)):
                if m[i, j]:
                    dark = np.sqrt(m[i, j]) > 0.55 * np.sqrt(m.max())
                    ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=9,
                            color="white" if dark else "#1f2328")
        ax.set_xticks(range(len(labels)), short, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(labels)), short, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontsize=11)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    from src.utils import ROOT, load_config, save_run

    parser = argparse.ArgumentParser(description="Phase 5 evaluation of the specialty classifiers.")
    parser.add_argument("--config", default="configs/evaluate.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    table = pd.read_csv(ROOT / cfg["compare_run"] / "report_table.csv")
    labels = sorted(table["label"].unique())
    seeds, models = cfg["seeds"], cfg["models"]
    seed_cols = {m: [f"{m}_seed{s}" for s in seeds] for m in models}
    oper = table["operative"]

    metrics = {"labels": labels, "confusion_main": {}, "confusion_seeds_sum": {},
               "confusion_seeds_sum_by_type": {}, "errors_by_type": {}}
    for m in models:
        metrics["confusion_main"][m] = confusion_counts(table, [m], labels).tolist()
        metrics["confusion_seeds_sum"][m] = confusion_counts(table, seed_cols[m], labels).tolist()
        metrics["confusion_seeds_sum_by_type"][m] = {
            "operative": confusion_counts(table[oper], seed_cols[m], labels).tolist(),
            "non_operative": confusion_counts(table[~oper], seed_cols[m], labels).tolist(),
        }
        metrics["errors_by_type"][m] = errors_by_type(table, seed_cols[m])

    # Gastroenterology bias: how often reports of the neighbouring classes are
    # predicted Gastroenterology (5 seed models together)
    metrics["into_gastro"] = {
        m: {true: int(sum((table.loc[table["label"] == true, c] == "Gastroenterology").sum()
                          for c in seed_cols[m]))
            for true in cfg["gastro_neighbours"]}
        for m in models}

    # Bootstrap: main models, each seed's pair (same train/val split), and by report type
    b = cfg["bootstrap"]
    metrics["bootstrap_main"] = bootstrap_macro_f1(table["label"], {m: table[m] for m in models}, b["n"], b["seed"])
    metrics["bootstrap_per_seed"] = {
        s: bootstrap_macro_f1(table["label"], {m: table[f"{m}_seed{s}"] for m in models}, b["n"], b["seed"])
        for s in seeds}
    for subset, mask in [("operative", oper), ("non_operative", ~oper)]:
        t = table[mask]
        metrics[f"bootstrap_main_{subset}"] = bootstrap_macro_f1(
            t["label"], {m: t[m] for m in models}, b["n"], b["seed"])

    run_dir = save_run(cfg["name"], cfg, metrics)
    n_seed_pred = len(seeds) * len(table)
    plot_confusions({f"{m}, main model": np.array(metrics["confusion_main"][m]) for m in models},
                    labels, run_dir / "confusion_main.png")
    plot_confusions({f"{m}, {len(seeds)} seeds added ({n_seed_pred} predictions)":
                     np.array(metrics["confusion_seeds_sum"][m]) for m in models},
                    labels, run_dir / "confusion_seeds.png")
    plot_confusions({f"{m}, non-operative only ({len(seeds)} seeds)":
                     np.array(metrics["confusion_seeds_sum_by_type"][m]["non_operative"]) for m in models},
                    labels, run_dir / "confusion_non_operative.png")

    # Short printout
    for m in models:
        for t, e in metrics["errors_by_type"][m].items():
            print(f"{m:9s} {t:14s} {e['errors']:3d}/{e['predictions']} wrong "
                  f"({100 * e['error_rate']:.1f}%) -> {e['errors_go_to']}")
    print("Predicted Gastroenterology (5 seeds):", metrics["into_gastro"])
    print("Bootstrap, main models:", metrics["bootstrap_main"])
    for s in seeds:
        print(f"  seed {s}:", metrics["bootstrap_per_seed"][s][f"{models[1]}_minus_{models[0]}"])
    for subset in ["operative", "non_operative"]:
        print(f"Bootstrap {subset}:", metrics[f"bootstrap_main_{subset}"])
    print(f"Saved {run_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
