"""Separate real organ segmentation error from ordered leaf-ID error."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .r228_organ_evidence_train import load_synthetic_prior


def scan_scores(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    confident = truth >= 0
    leaf = truth > 0
    if not leaf.any():
        raise ValueError("scan has no confident leaf points")
    ordered = float(np.mean(predicted[leaf] == truth[leaf]))
    actual_ids = np.unique(truth[leaf])
    predicted_ids = np.unique(predicted[predicted > 0])
    if not len(predicted_ids):
        matched = 0.
        mean_iou = 0.
    else:
        intersection = np.array([
            [np.sum((truth == a) & (predicted == b)) for b in predicted_ids]
            for a in actual_ids], dtype=float)
        row, column = linear_sum_assignment(-intersection)
        matched = float(intersection[row, column].sum() / leaf.sum())
        iou = []
        for i, j in zip(row, column):
            a, b = actual_ids[i], predicted_ids[j]
            common = np.sum((truth == a) & (predicted == b))
            union = np.sum((truth == a) | ((predicted == b) & confident))
            iou.append(common / max(union, 1))
        mean_iou = float(np.mean(iou)) if iou else 0.
    stem = truth == 0
    return {"ordered_leaf_accuracy": ordered,
            "permutation_matched_leaf_accuracy": matched,
            "matched_leaf_iou": mean_iou,
            "stem_recall": float(np.mean(predicted[stem] == 0)) if stem.any() else float("nan"),
            "true_supported_leaves": int(len(actual_ids)),
            "predicted_supported_leaves": int(len(predicted_ids))}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/r228_organ_unfrozen.pt"))
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r239_organ_identity_original.json"))
    args = parser.parse_args()
    with np.load("data/r151_curve_state_targets.npz") as loaded:
        xyz = loaded["xyz"]
        genotype = loaded["genotype"].astype(str)
        stage = loaded["stage"].astype(int)
        paths = loaded["path"].astype(str)
    with np.load("data/r227_real_organ_labels.npz") as loaded:
        labels = loaded["label"]
        if not np.array_equal(paths, loaded["path"].astype(str)):
            raise ValueError("point labels do not match the point cache")
    from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES
    indices = np.flatnonzero(np.isin(genotype, TEST_GENOTYPES + VAL_GENOTYPES))
    selected = np.linspace(0, xyz.shape[1] - 1, 1024).round().astype(int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_synthetic_prior(Path("checkpoints/v6_full_seed0.pt"), device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                     weights_only=False)["state_dict"])
    model.eval()
    rows = []
    for start in range(0, len(indices), 8):
        batch_index = indices[start:start + 8]
        input_xyz = torch.as_tensor(xyz[batch_index][:, selected], device=device)
        prediction = model(input_xyz)["organ_logits"].argmax(-1).cpu().numpy()
        for local, index in enumerate(batch_index):
            truth = labels[index, selected]
            if not np.any(truth > 0):
                continue
            rows.append({"source_index": int(index), "genotype": genotype[index],
                         "stage": int(stage[index]),
                         "split": ("test" if genotype[index] in TEST_GENOTYPES
                                   else "validation"),
                         **scan_scores(prediction[local], truth)})
    keys = ("ordered_leaf_accuracy", "permutation_matched_leaf_accuracy",
            "matched_leaf_iou", "stem_recall", "true_supported_leaves",
            "predicted_supported_leaves")
    summary = {}
    for split in ("validation", "test"):
        summary[split] = {}
        for stage_id in (0, 1, 2):
            group = [r for r in rows if r["split"] == split and r["stage"] == stage_id]
            if group:
                summary[split][str(stage_id)] = {"n": len(group), **{
                    key: float(np.nanmean([r[key] for r in group])) for key in keys}}
    args.out.write_text(json.dumps({"protocol":
        "fixed original centerline-derived real point labels; per-scan leaf-ID permutation is diagnostic only",
        "checkpoint": str(args.checkpoint), "summary": summary,
        "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
