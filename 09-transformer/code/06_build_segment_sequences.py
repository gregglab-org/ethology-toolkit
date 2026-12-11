#!/usr/bin/env python3
"""
STEP 1: Build segment-level behavioral sequences from CSV files.

Each CSV row = one frame (125 ms)
"""

from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter
import argparse


# EDIT THIS if needed
LOCATION_COLUMNS = [
    "in_tunnel",
    "in_tunnel_zone",
    "in_pot1",
    "in_pot1_zone",
    "in_pot2",
    "in_pot2_zone",
    "in_pot3",
    "in_pot3_zone",
    "in_pot4",
    "in_pot4_zone",
    "in_center_zone",
    "in_intermediate_zone",
    "in_wall_zone",
]


LOC_UNKNOWN = len(LOCATION_COLUMNS)  # index 13 = "no zone detected"


def extract_location(row):
    for i, col in enumerate(LOCATION_COLUMNS):
        if col in row and row[col] == 1:
            return i
    return LOC_UNKNOWN


def build_segments(motifs, locations):
    segments = []

    start = 0
    current_motif = motifs[0]

    for i in range(1, len(motifs)):
        if motifs[i] != current_motif:
            seg_locs = locations[start:i]
            loc_mode = Counter(seg_locs).most_common(1)[0][0]

            segments.append({
                "motif": int(current_motif),
                "location": int(loc_mode),
                "duration": int(i - start),
                "start_frame": int(start),
                "end_frame": int(i - 1),
            })

            start = i
            current_motif = motifs[i]

    # last segment
    seg_locs = locations[start:]
    loc_mode = Counter(seg_locs).most_common(1)[0][0]

    segments.append({
        "motif": int(current_motif),
        "location": int(loc_mode),
        "duration": int(len(motifs) - start),
        "start_frame": int(start),
        "end_frame": int(len(motifs) - 1),
    })

    return segments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", default="segment_sequences")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    csv_files = sorted(data_dir.glob("*.csv"))
    print(f"Found {len(csv_files)} CSV sessions")

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)

        # Normalize column names to lowercase with underscores
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

        if "cluster_labels" not in df.columns:
            print(f"Skipping {csv_path.name} (missing cluster_labels)")
            continue

        # Handle NaN in cluster_labels — map to -1 (unknown motif)
        df["cluster_labels"] = pd.to_numeric(df["cluster_labels"], errors="coerce").fillna(-1).astype(int)

        motifs = df["cluster_labels"].to_numpy()
        locations = df.apply(extract_location, axis=1).to_numpy()

        segments = build_segments(motifs, locations)

        out_path = out_dir / csv_path.name.replace(".csv", "_segments.npy")
        np.save(out_path, segments, allow_pickle=True)

        print(
            f"{csv_path.name}: "
            f"{len(motifs)} frames → {len(segments)} segments"
        )

    print("Segment construction complete.")


if __name__ == "__main__":
    main()
