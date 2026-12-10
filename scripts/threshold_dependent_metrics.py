"""Split the Milestone-5 model comparison into threshold-free and threshold-dependent metrics.

The threshold-dependent metrics (accuracy, precision, recall, F1) use each model's own EER threshold on `valid`,
and these thresholds differ hugely between models (F-01 0.994, F-02 0.018). They describe one model at one
operating point and are not comparable across models, so they are written to their own table:

    results/milestone6_threshold_dependent_metrics.csv

Reads results/milestone5_model_comparison.csv (written by scripts/regenerate_evaluation.py). Runs from any
directory; with --markdown it also prints both tables in Markdown.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # the repository root
SOURCE = ROOT / "results" / "milestone5_model_comparison.csv"
TARGET = ROOT / "results" / "milestone6_threshold_dependent_metrics.csv"

RUNS = ["F-01", "F-02", "F-03", "D-01", "A-02", "A-01"]
SPLITS = {"test_indomain": "In-domain", "test_unseen_gen": "Unseen generators", "test_phone": "Phone channel",
          "test_itw": "In-the-Wild", "test_asvspoof": "ASVspoof eval"}
THRESHOLD_DEPENDENT = ["threshold", "accuracy", "precision", "recall", "f1",
                       "real_as_real", "real_as_fake", "fake_as_real", "fake_as_fake"]
THRESHOLD_FREE = ["eer_pct", "ci_low_pct", "ci_high_pct", "roc_auc", "pr_auc"]


def load():
    table = pd.read_csv(SOURCE)
    table["run"] = pd.Categorical(table["run"], RUNS, ordered=True)
    table["split"] = pd.Categorical(table["split"], list(SPLITS), ordered=True)
    return table.sort_values(["run", "split"]).reset_index(drop=True)


def markdown(table):
    lines = ["Threshold-free metrics:", "",
             "| Model | Test set | EER (%) [95% interval] | ROC AUC | PR AUC |", "| --- | --- | ---: | ---: | ---: |"]
    for r in table.itertuples():
        lines.append(f"| {r.run} | {SPLITS[r.split]} | {r.eer_pct:.2f} [{r.ci_low_pct:.2f}, {r.ci_high_pct:.2f}] "
                     f"| {r.roc_auc:.3f} | {r.pr_auc:.3f} |")
    lines += ["", "Threshold-dependent metrics:", "",
              "| Model | Test set | `valid` threshold | Accuracy | Precision | Recall | F1 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in table.itertuples():
        lines.append(f"| {r.run} | {SPLITS[r.split]} | {r.threshold:.3f} | {r.accuracy:.3f} | {r.precision:.3f} "
                     f"| {r.recall:.3f} | {r.f1:.3f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--markdown", action="store_true", help="also print both tables in Markdown")
    args = parser.parse_args()

    table = load()
    table[["run", "split", "clips"] + THRESHOLD_DEPENDENT].to_csv(TARGET, index=False, float_format="%.6f")
    print(f"Saved {len(table)} rows to {TARGET.relative_to(ROOT)}")
    if args.markdown:
        print()
        print(markdown(table[["run", "split"] + THRESHOLD_FREE + THRESHOLD_DEPENDENT]))


if __name__ == "__main__":
    main()
