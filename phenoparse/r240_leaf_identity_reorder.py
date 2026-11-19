"""Validation-selected, label-free reordering of predicted leaf instances."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .r146_state_real_train import TEST_GENOTYPES, VAL_GENOTYPES
from .r228_organ_evidence_train import load_synthetic_prior
from .r239_organ_identity_analysis import scan_scores


def reorder(predicted: np.ndarray, xyz: np.ndarray, count: int,
            use_count: bool, root_mode: str, min_points: int = 6) -> np.ndarray:
    """Order visible instance IDs by estimated leaf-root height."""
    ids, support = np.unique(predicted[predicted > 0], return_counts=True)
    viable = ids[support >= min_points]
    if use_count and len(viable) > count:
        mass = {int(i): int(np.sum(predicted == i)) for i in viable}
        viable = np.asarray(sorted(viable, key=lambda i: -mass[int(i)])[:count])
    ordered = []
    for leaf_id in viable:
        points = xyz[predicted == leaf_id]
        if root_mode == "radial":
            radius = np.linalg.norm(points[:, [0, 2]], axis=1)
            near = points[np.argsort(radius)[:max(4, len(points) // 12)]]
            height = float(np.median(near[:, 1]))
        elif root_mode == "low_y":
            height = float(np.quantile(points[:, 1], .08))
        else:
            raise ValueError(root_mode)
        ordered.append((height, int(leaf_id)))
    ordered.sort()
    output = np.full_like(predicted, -1)
    output[predicted == 0] = 0
    for rank, (_, leaf_id) in enumerate(ordered, 1):
        output[predicted == leaf_id] = rank
    return output


@torch.no_grad()
def main() -> None:
    with np.load("data/r151_curve_state_targets.npz") as loaded:
        xyz, genotype, stage, paths = (
            loaded["xyz"], loaded["genotype"].astype(str),
            loaded["stage"].astype(int), loaded["path"].astype(str))
    with np.load("data/r227_real_organ_labels.npz") as loaded:
        truth = loaded["label"]
        if not np.array_equal(paths, loaded["path"].astype(str)):
            raise ValueError("point labels and cache paths do not align")
    indices = np.flatnonzero(np.isin(genotype, TEST_GENOTYPES + VAL_GENOTYPES))
    selected = np.linspace(0, xyz.shape[1] - 1, 1024).round().astype(int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_synthetic_prior(Path("checkpoints/v6_full_seed0.pt"), device)
    model.load_state_dict(torch.load("checkpoints/r228_organ_unfrozen.pt",
                                     map_location=device,
                                     weights_only=False)["state_dict"])
    model.eval()
    predictions = {}
    for start in range(0, len(indices), 8):
        batch = indices[start:start + 8]
        points = torch.as_tensor(xyz[batch][:, selected], device=device)
        output = model(points)
        organ = output["organ_logits"].argmax(-1).cpu().numpy()
        count = output["count_logits"].argmax(-1).cpu().numpy()
        for local, index in enumerate(batch):
            predictions[int(index)] = (organ[local], int(count[local]))
    configs = [(use_count, mode) for use_count in (False, True)
               for mode in ("radial", "low_y")]

    def evaluate(index_list, config):
        use_count, mode = config
        rows = []
        for index in index_list:
            pred, count = predictions[int(index)]
            point = xyz[index, selected]
            label = truth[index, selected]
            if not np.any(label > 0):
                continue
            new = reorder(pred, point, count, use_count, mode)
            rows.append({"source_index": int(index), "stage": int(stage[index]),
                         "before": scan_scores(pred, label)["ordered_leaf_accuracy"],
                         "after": scan_scores(new, label)["ordered_leaf_accuracy"]})
        return rows

    validation = np.flatnonzero(np.isin(genotype, VAL_GENOTYPES))
    test = np.flatnonzero(np.isin(genotype, TEST_GENOTYPES))
    scores = {}
    for config in configs:
        rows = evaluate(validation, config)
        mature = [r for r in rows if r["stage"] == 2]
        scores[str(config)] = {"mature_after": float(np.mean([r["after"] for r in mature])),
                               "all_after": float(np.mean([r["after"] for r in rows])),
                               "mature_before": float(np.mean([r["before"] for r in mature])),
                               "all_before": float(np.mean([r["before"] for r in rows]))}
    best = max(configs, key=lambda c: (scores[str(c)]["mature_after"],
                                       scores[str(c)]["all_after"]))
    final_rows = evaluate(test, best)
    summary = {}
    for stage_id in (0, 1, 2):
        group = [r for r in final_rows if r["stage"] == stage_id]
        summary[str(stage_id)] = {"n": len(group),
                                  "before": float(np.mean([r["before"] for r in group])),
                                  "after": float(np.mean([r["after"] for r in group]))}
    report = {"protocol":
        "four label-free postprocess rules; choose by validation mature ordered accuracy; report only selected rule on genotype-disjoint evaluation",
        "validation_candidates": scores,
        "selected": {"use_count": best[0], "root_mode": best[1]},
        "test_summary": summary, "test_rows": final_rows}
    out = Path("reports/r240_leaf_identity_reorder.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": report["selected"], "test_summary": summary},
                     indent=2))


if __name__ == "__main__":
    main()
