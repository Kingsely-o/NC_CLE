"""State layer of the synthetic corpus, built with the adopted K = 5 model.

    CLE_INPUT=<data>/state CLE_STATE=<data>/state python -m simulation.state_layer

Labels every synthetic frame with the five-state model adopted in the
manuscript (Methods, Supplementary Note 3): descriptors are placed on the
model's 5th-95th percentile scale and each active frame takes the state of
the nearest centroid; frames with fewer than four congested segments take
S0. Phases are then assigned from the occupancy curve, and the state layer
is written by analysis.learn_states.write_state_layer, the function that
writes the Singapore state layer, so every later script reads the same
files and columns.

The synthetic frames were generated inside the regions this model assigns
to each state, so the labels returned here are the generating states. The
learning step itself, the model-order sweep and the K-means fit, is
analysis.learn_states; it runs on these inputs unchanged (README,
Instructions for use).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.learn_states import write_signatures, write_state_layer
from cle import paths
from cle.descriptors import DESCRIPTORS
from cle.phases import assign_phase
from cle.states import active_mask, normalise
from simulation.generate import load_parameters, nearest_state

ADOPTED_K = 5
REASON = (
    "adopted Singapore model (K = 5, Supplementary Note 3) applied to "
    "the synthetic frames"
)


def label_frames(frames: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Columns fit_states writes, with the adopted centroids held fixed."""
    mask = active_mask(frames)
    features = normalise(frames, model["bounds"])
    state = np.where(
        mask, "S" + pd.Series(nearest_state(frames, model)).astype(str).to_numpy(), "S0"
    )
    out = frames.assign(state=state)
    out = out.assign(
        state_index=out["state"].str[1:].astype(int),
        cluster=np.where(mask, out["state"].str[1:].astype(int) - 1, -1),
    )
    normalised = {f"{name}_norm": features[:, i] for i, name in enumerate(DESCRIPTORS)}
    active = frames[mask]
    for name in ("A", "severity"):  # as fit_states: corpus 5th-95th scale
        low, high = np.percentile(active[name], [5, 95])
        normalised[f"{name}_norm"] = np.clip(
            (frames[name].to_numpy(float) - low) / max(high - low, 1e-9), 0, 1
        )
    relative = frames["frame_index"] - frames.groupby("event_id")[
        "frame_index"
    ].transform("min")
    return out.assign(**normalised, relative_t=relative)


def main() -> None:
    frames = pd.read_csv(paths.require(paths.INPUT_DIR / paths.FRAME_FEATURES))
    model = load_parameters()["state_model"]
    if len(model["centroids"]) != ADOPTED_K:
        raise ValueError(
            f"expected {ADOPTED_K} centroids, found {len(model['centroids'])}"
        )
    labelled = assign_phase(label_frames(frames, model))
    write_state_layer(labelled, model["bounds"], ADOPTED_K, REASON)
    write_signatures(
        pd.read_csv(paths.require(paths.INPUT_DIR / paths.SIGNATURES)), None
    )


if __name__ == "__main__":
    main()
