#!/usr/bin/env python3
"""
Accuracy evaluation: compare Docling-extracted fields stored in Feast
against the ground-truth JSON in the HuggingFace dataset.

Run `feast materialize` before executing this script so the online store
is populated with OCR features.

Usage (from the cheque-parsing root):
    python scripts/evaluate_accuracy.py --split test --num-samples 200

The script:
1. Loads ground-truth labels from HuggingFace (shivalikasingh/cheques_sample_data).
2. Fetches the corresponding OCR features from the Feast online store.
3. Computes exact-match and character-level accuracy per field and overall.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from feast import FeatureStore

# Add the parent dir so we can resolve the feature_repo
ROOT = Path(__file__).resolve().parent.parent
REPO_PATH = ROOT / "feature_repo"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalise(s: str) -> str:
    """Lower-case and strip punctuation/extra spaces for fuzzy comparison."""
    import re
    return re.sub(r"[^a-z0-9]", "", s.lower().strip())


def char_accuracy(pred: str, gold: str) -> float:
    """Character-level accuracy using longest common subsequence length."""
    if not gold:
        return 1.0 if not pred else 0.0
    pred_n, gold_n = normalise(pred), normalise(gold)
    if pred_n == gold_n:
        return 1.0
    # Simple: correct chars / len(gold)
    correct = sum(p == g for p, g in zip(pred_n, gold_n))
    return correct / max(len(gold_n), len(pred_n))


def parse_ground_truth(gt_json: str) -> dict[str, str]:
    """Parse the dataset ground_truth field into a flat dict."""
    obj = json.loads(gt_json)
    details: list[dict] = obj.get("gt_parse", {}).get("cheque_details", [])
    flat = {}
    for item in details:
        flat.update(item)
    return flat


FIELD_MAP = {
    # feast feature name → ground-truth key
    "amt_in_words": "amt_in_words",
    "amt_in_figures": "amt_in_figures",
    "payee_name": "payee_name",
    "bank_name": "bank_name",
    "cheque_date": "cheque_date",
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate(split: str, num_samples: int):
    print(f"\nLoading dataset split={split}, samples={num_samples} …")
    dataset = load_dataset(
        "shivalikasingh/cheques_sample_data",
        split=split,
        trust_remote_code=True,
    )
    if num_samples > 0:
        dataset = dataset.select(range(min(num_samples, len(dataset))))

    gt_rows = []
    for idx, row in enumerate(dataset):
        gt = parse_ground_truth(row["ground_truth"])
        gt["cheque_id"] = idx
        gt_rows.append(gt)
    gt_df = pd.DataFrame(gt_rows)

    print(f"Ground-truth rows: {len(gt_df)}")

    # Fetch OCR predictions from the Feast online store.
    # Run `feast materialize` from the feature_repo directory first.
    store = FeatureStore(repo_path=str(REPO_PATH))
    entity_rows = [{"cheque_id": int(cid)} for cid in gt_df["cheque_id"]]
    pred_df = store.get_online_features(
        features=[
            "cheque_features:amt_in_words",
            "cheque_features:amt_in_figures",
            "cheque_features:payee_name",
            "cheque_features:bank_name",
            "cheque_features:cheque_date",
        ],
        entity_rows=entity_rows,
    ).to_df()

    pred_df["cheque_id"] = pred_df["cheque_id"].astype(int)
    gt_df["cheque_id"] = gt_df["cheque_id"].astype(int)

    merged = gt_df.merge(pred_df, on="cheque_id", suffixes=("_gt", "_pred"))
    if merged.empty:
        sys.exit("[ERROR] No rows matched between ground-truth and predictions.\n"
                 "Check that cheque_ids overlap and features have been materialised.")

    print(f"\nEvaluating {len(merged)} matched records …")

    # ---- Per-field metrics ----
    rows = []
    for feast_field, gt_field in FIELD_MAP.items():
        if gt_field not in merged.columns:
            continue
        pred_col = feast_field if feat_col_exists(merged, feast_field) else None
        if pred_col is None:
            continue

        gt_vals = merged[gt_field].fillna("").astype(str)
        pred_vals = merged[pred_col].fillna("").astype(str)

        exact = (
            gt_vals.str.lower().str.strip() == pred_vals.str.lower().str.strip()
        ).mean()

        fuzzy = sum(
            char_accuracy(p, g) for p, g in zip(pred_vals, gt_vals)
        ) / len(gt_vals)

        rows.append({
            "field": feast_field,
            "exact_match_%": round(exact * 100, 1),
            "char_accuracy_%": round(fuzzy * 100, 1),
            "n": len(merged),
        })

    results = pd.DataFrame(rows)

    # Overall (average across all fields)
    overall_exact = results["exact_match_%"].mean()
    overall_fuzzy = results["char_accuracy_%"].mean()

    print("\n" + "=" * 60)
    print("ACCURACY REPORT")
    print("=" * 60)
    print(results.to_string(index=False))
    print("-" * 60)
    print(f"Overall exact match : {overall_exact:.1f}%")
    print(f"Overall char accuracy: {overall_fuzzy:.1f}%")
    print("=" * 60)

    # Save CSV
    out_csv = ROOT / "accuracy_report.csv"
    results.to_csv(out_csv, index=False)
    print(f"\nReport saved → {out_csv}")
    return results


def feat_col_exists(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate Docling OCR accuracy against HuggingFace ground truth."
    )
    parser.add_argument("--split", default="test",
                        choices=["train", "validation", "test"])
    parser.add_argument("--num-samples", type=int, default=200,
                        help="Number of samples to evaluate (0 = full split)")
    args = parser.parse_args()

    evaluate(split=args.split, num_samples=args.num_samples)
