"""Evaluation metrics for Model 1 (Onset & Density Detector)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASS_NAMES = ("none", "single", "jump", "hand", "quad")


@dataclass(slots=True)
class OnsetEvalReport:
    """Summary metrics for binary onset detection and 5-class density prediction."""

    total_steps: int
    onset_precision: float
    onset_recall: float
    onset_f1: float
    density_accuracy: float
    density_macro_f1: float
    per_class_f1: dict[str, float]


def _safe_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def compute_onset_eval_report(
    preds: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> OnsetEvalReport:
    """Computes binary onset F1 and 5-class density metrics from integer class arrays."""
    preds_flat = np.asarray(preds, dtype=np.int64).ravel()
    targets_flat = np.asarray(targets, dtype=np.int64).ravel()
    if valid_mask is not None:
        mask_flat = np.asarray(valid_mask, dtype=bool).ravel()
        preds_flat = preds_flat[mask_flat]
        targets_flat = targets_flat[mask_flat]

    total = int(targets_flat.size)
    if total == 0:
        return OnsetEvalReport(
            total_steps=0,
            onset_precision=0.0,
            onset_recall=0.0,
            onset_f1=0.0,
            density_accuracy=0.0,
            density_macro_f1=0.0,
            per_class_f1={name: 0.0 for name in CLASS_NAMES},
        )

    # Binary onset: class > 0
    pred_on = preds_flat > 0
    targ_on = targets_flat > 0
    tp_on = int(np.sum(pred_on & targ_on))
    fp_on = int(np.sum(pred_on & ~targ_on))
    fn_on = int(np.sum(~pred_on & targ_on))
    onset_p, onset_r, onset_f1 = _safe_f1(tp_on, fp_on, fn_on)

    density_acc = float(np.mean(preds_flat == targets_flat))

    per_class_f1: dict[str, float] = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        p_c = preds_flat == cls_idx
        t_c = targets_flat == cls_idx
        tp = int(np.sum(p_c & t_c))
        fp = int(np.sum(p_c & ~t_c))
        fn = int(np.sum(~p_c & t_c))
        _, _, f1 = _safe_f1(tp, fp, fn)
        per_class_f1[cls_name] = f1

    macro_f1 = float(sum(per_class_f1.values()) / len(CLASS_NAMES))

    return OnsetEvalReport(
        total_steps=total,
        onset_precision=onset_p,
        onset_recall=onset_r,
        onset_f1=onset_f1,
        density_accuracy=density_acc,
        density_macro_f1=macro_f1,
        per_class_f1=per_class_f1,
    )
