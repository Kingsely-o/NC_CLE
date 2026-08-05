"""Learn the state alphabet and write the state layer.

Input   the per-frame descriptor table and the per-event substrate labels
        (docs/input_schema.md).
Output  in <CLE_STATE>: the per-frame state table, the state catalogue, the
        model-order sweep and the transition table. Every later analysis
        script reads that folder and nothing else.

    python -m analysis.learn_states --sweep          # model-order sweep only
    python -m analysis.learn_states --k 5            # build at a fixed K
    python -m analysis.learn_states                  # sweep, then build at K*

Fixing K with --k records the choice, and the reason, in the summary. A
resolution adopted against the pre-registered rule must be reported as a
choice, never as a discovered number of states.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib

import pandas as pd

from cle import paths
from cle.descriptors import AUXILIARY, DESCRIPTORS
from cle.phases import assign_phase
from cle.states import (active_mask, build_catalog, fit_states, normalise,
                        robust_bounds, select_k)
from cle.substrate import CLASSES
from cle.transitions import state_order, transition_probabilities

SUBSTRATE_COLUMNS = (["dominant_substrate_type", "dominant_substrate_score",
                      "dominant_score_margin"]
                     + [f"substrate_score_{c}" for c in CLASSES])


def attach_substrate(frames: pd.DataFrame,
                     labels: pd.DataFrame | None) -> pd.DataFrame:
    """Carry the per-event substrate class onto every frame of the event."""
    if labels is None:
        missing = [c for c in ("dominant_substrate_type",) if c not in frames]
        if missing:
            raise ValueError(
                "the frame table carries no substrate class; pass "
                "--substrate-labels with the output of "
                "analysis.classify_substrate")
        return frames
    indexed = labels.set_index("event_id")
    out = frames.copy()
    for column in SUBSTRATE_COLUMNS:
        if column in indexed.columns:
            out[column] = out["event_id"].map(indexed[column])
    return out


def write_signatures(signatures: pd.DataFrame,
                     labels: pd.DataFrame | None) -> None:
    """Copy the per-event signatures into the state layer, classification
    included, so that everything downstream reads one self-contained
    folder."""
    out = signatures.copy()
    if labels is not None:
        indexed = labels.set_index("event_id")
        for column in SUBSTRATE_COLUMNS:
            if column in indexed.columns:
                out[column] = out["event_id"].map(indexed[column])
    out.to_csv(paths.STATE_DIR / paths.SIGNATURES, index=False)


def write_state_layer(frames: pd.DataFrame, bounds: dict, k: int,
                      reason: str) -> None:
    out_dir = paths.ensure(paths.STATE_DIR)
    states = state_order(k)

    catalog = build_catalog(frames)
    catalog.to_csv(out_dir / paths.STATE_CATALOG, index=False)

    transitions = transition_probabilities(frames, states)
    transitions.to_csv(out_dir / paths.TRANSITIONS, index=False)

    keep = ["event_id", "day", "frame_index", "ts", "relative_t",
            "is_anchor_zero", "n_active_links", "dominant_substrate_type",
            *[f"substrate_score_{c}" for c in CLASSES],
            *DESCRIPTORS, *[f"{f}_norm" for f in DESCRIPTORS], *AUXILIARY,
            "A_norm", "severity_norm", "cluster", "state", "state_index",
            "phase", "peak_cov_km", "duration_min"]
    keep = [c for c in keep if c in frames.columns]
    with gzip.open(out_dir / paths.FRAME_TABLE, "wt", newline="") as handle:
        frames[keep].to_csv(handle, index=False)

    summary = {
        "descriptors": DESCRIPTORS,
        "auxiliary_not_clustered": AUXILIARY,
        "n_frames": int(len(frames)),
        "n_events": int(frames["event_id"].nunique()),
        "k": k,
        "k_selection_reason": reason,
        "normalisation_bounds": bounds,
        "state_tags": catalog.set_index("state")["state_tag"].to_dict(),
        "support_fraction": catalog.set_index(
            "state")["support_fraction"].round(4).to_dict(),
    }
    (out_dir / "state_layer_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps({"K": k, "reason": reason,
                      "tags": catalog["state_tag"].tolist()}, indent=2))
    print(f"wrote the state layer to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default=None,
                        help=f"per-frame descriptors (default: <CLE_INPUT>/"
                             f"{paths.FRAME_FEATURES})")
    parser.add_argument("--substrate-labels", default=None,
                        help="output of analysis.classify_substrate")
    parser.add_argument("--signatures", default=None,
                        help="per-event substrate signatures, copied into "
                             "the state layer with the classification "
                             f"merged in (default: <CLE_INPUT>/"
                             f"{paths.SIGNATURES})")
    parser.add_argument("--k", type=int, default=None,
                        help="build at this resolution instead of the "
                             "selected one")
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=11)
    parser.add_argument("--sweep", action="store_true",
                        help="run the model-order sweep and stop")
    arguments = parser.parse_args()

    source = (paths.require(pathlib.Path(arguments.features))
              if arguments.features
              else paths.require(paths.INPUT_DIR / paths.FRAME_FEATURES))
    frames = pd.read_csv(source)
    labels = (pd.read_csv(arguments.substrate_labels)
              if arguments.substrate_labels else None)
    frames = attach_substrate(frames, labels)

    mask = active_mask(frames)
    active = frames[mask].reset_index(drop=True)
    bounds = robust_bounds(active)

    k, reason = arguments.k, f"fixed at K={arguments.k}"
    if arguments.k is None or arguments.sweep:
        features = normalise(frames, bounds)
        table, selected, selection_reason = select_k(
            features, mask, arguments.k_min, arguments.k_max)
        paths.ensure(paths.STATE_DIR)
        table.to_csv(paths.STATE_DIR / paths.K_SELECTION, index=False)
        print(f"selected K = {selected} ({selection_reason})")
        if arguments.sweep:
            return
        if k is None:
            k, reason = selected, selection_reason

    labelled, bounds = fit_states(frames, k, bounds)
    labelled = assign_phase(labelled)
    write_state_layer(labelled, bounds, k, reason)

    signature_path = (pathlib.Path(arguments.signatures)
                      if arguments.signatures
                      else paths.INPUT_DIR / paths.SIGNATURES)
    if signature_path.exists():
        write_signatures(pd.read_csv(signature_path), labels)
        print(f"wrote {paths.STATE_DIR / paths.SIGNATURES}")
    else:
        print(f"note: {signature_path} not found, so the state layer holds "
              "no substrate signatures; the event-level analyses need them")


if __name__ == "__main__":
    main()
