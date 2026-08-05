"""Classifying the fixed road substrate an event sits on.

The substrate is the road network in a window around the event, read from
the road graph alone and never from the congestion. Seven signature axes
describe it, and five canonical street-pattern templates score it; an event
whose two best template scores lie within a small margin is left as mixed
rather than forced into a class.

The seven raw axes are offset on dense local networks: the branch axis
saturates for most events because its threshold is a low percentile of
junction density, and the mesh axis is close to saturated. Left uncorrected
this starves the corridor and tributary templates and lets organic win by
default. The fix is a within-city calibration, and only that: the branch
axis is recomputed from the underlying junction density, and every axis is
placed on the city's own 5th-95th percentile scale before the templates are
evaluated. No external reference and no congestion quantity enters the
calibration.

The continuous closedness alpha, the planar meshedness of the substrate's
road graph, never passes through this step. It is used raw, as the
taxonomy-free counterpart of the class labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AXES = ["sig_elong", "sig_H_theta", "sig_single_dir", "sig_ortho",
        "sig_radiality", "sig_mesh", "sig_branch"]
TEMPLATES = ["grid_like", "linear_corridor", "radial", "tributary", "organic"]
CLASSES = TEMPLATES + ["mixed_chaotic"]
MIXED_MARGIN = 0.03


def minmax_5_95(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Place one axis on the corpus's own 5th-95th percentile scale."""
    low, high = float(np.percentile(values, 5)), float(np.percentile(values, 95))
    return np.clip((values - low) / max(high - low, 1e-9), 0.0, 1.0), low, high


def template_scores(axes: pd.DataFrame) -> pd.DataFrame:
    """The five street-pattern templates, evaluated on calibrated axes."""
    elongation, entropy = axes["sig_elong"], axes["sig_H_theta"]
    single, orthogonality = axes["sig_single_dir"], axes["sig_ortho"]
    radiality, mesh, branch = (axes["sig_radiality"], axes["sig_mesh"],
                               axes["sig_branch"])
    scores = pd.DataFrame({
        "grid_like": 0.55 * orthogonality + 0.35 * mesh + 0.10 * (1 - entropy),
        "linear_corridor": (0.60 * single + 0.35 * elongation
                            - 0.25 * branch - 0.20 * mesh),
        "radial": 0.75 * radiality - 0.20 * mesh,
        "tributary": (0.55 * branch + 0.35 * (1 - mesh)
                      - 0.30 * elongation - 0.20 * orthogonality),
        "organic": (0.50 * entropy + 0.30 * mesh + 0.20 * (1 - orthogonality)
                    - 0.20 * elongation),
    })
    return scores.clip(0.0, 1.0)


def classify(signatures: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Calibrate the axes, score the templates, label every event.

    Returns the per-event labels and the calibration bounds, so the scale
    that produced a classification can be reported alongside it.
    """
    calibrated = signatures.copy()
    bounds: dict[str, list] = {}

    # de-saturate the branch axis: from junction density, not the clipped axis
    calibrated["sig_branch"], low, high = minmax_5_95(
        signatures["junc_per_km"].to_numpy(float))
    bounds["sig_branch<-junc_per_km"] = [low, high]
    for axis in AXES:
        if axis == "sig_branch":
            continue
        calibrated[axis], low, high = minmax_5_95(
            signatures[axis].to_numpy(float))
        bounds[axis] = [low, high]

    scores = template_scores(calibrated)
    values = scores[TEMPLATES].to_numpy(float)
    ordered = np.sort(values, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    labels = np.array(TEMPLATES, dtype=object)[values.argmax(1)]
    labels[margin < MIXED_MARGIN] = "mixed_chaotic"

    out = pd.DataFrame({"event_id": signatures["event_id"],
                        "day": signatures["day"],
                        "dominant_substrate_type": labels,
                        "dominant_score_margin": margin.round(4),
                        "alpha_raw": signatures["alpha_raw"]})
    for template in TEMPLATES:
        out[f"substrate_score_{template}"] = scores[template].round(4).to_numpy()
    out["substrate_score_mixed_chaotic"] = np.clip(
        0.35 + 0.5 * calibrated["sig_H_theta"].to_numpy()
        - scores[TEMPLATES].max(axis=1).to_numpy(), 0.0, 1.0).round(4)
    out["dominant_substrate_score"] = out[
        [f"substrate_score_{t}" for t in CLASSES]].max(axis=1).round(4)
    return out, bounds
