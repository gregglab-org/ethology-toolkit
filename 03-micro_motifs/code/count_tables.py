# count_tables.py -- step 5: how often each motif occurs in each session, as one table per k for
# statistics.
#
# For each k and each label file with metadata (motif_data.session_metadata): one row per motif
# (cluster ID 0 ... k-1, plus -1 for unlabelled windows) with its count, and the session's metadata
# columns. Sessions without metadata are listed and left out.
# Output: <COUNTS_FOLDER>/clustering_<k>.csv, columns: the metadata columns (ours: Mouse ID, Phase, Sex,
#   Fasting state), cluster ID, cluster counts.
#
# Adapted from the last section of the lab's original pose_clustering.py; unchanged.
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python count_tables.py --RESULTS_FOLDER path/to/motifs --METADATA_FOLDER path/to/metadata

import os
import sys
import numpy as np
import pandas as pd

# ======================================================================
# Settings
# ======================================================================

RESULTS_FOLDER = ''           # folder with the models (clustering_all_k.pkl) (required)
METADATA_FOLDER = ''          # session metadata, as read by motif_data.session_metadata (required)
LABELS_FOLDER = ''            # label files from label_sessions.py; '' = <RESULTS_FOLDER>/cluster_labels
COUNTS_FOLDER = ''            # where tables are written; '' = <RESULTS_FOLDER>/cluster_count_dataframes
K_VALUES = ''                 # e.g. '21'; '' = every k in the label files

# The 03-micro_motifs/code folder (this file's folder). Found automatically when this file is run;
# when running line by line, set it by hand.
CODE_FOLDER = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''

# ======================================================================
# Setup
# ======================================================================

if not CODE_FOLDER:
    raise ValueError('Set CODE_FOLDER (in Settings) to the 03-micro_motifs/code folder of this repository')
sys.path.insert(0, CODE_FOLDER)
import motif_data
import motif_utils

motif_utils.override_settings(globals())
motif_utils.require(globals(), ['RESULTS_FOLDER', 'METADATA_FOLDER'])
LABELS_FOLDER = LABELS_FOLDER or os.path.join(RESULTS_FOLDER, 'cluster_labels')
COUNTS_FOLDER = COUNTS_FOLDER or os.path.join(RESULTS_FOLDER, 'cluster_count_dataframes')
os.makedirs(COUNTS_FOLDER, exist_ok=True)

label_files = motif_data.list_label_files(LABELS_FOLDER)
if K_VALUES:
    kvals = [int(k) for k in str(K_VALUES).split(',')]
else:
    kvals = [int(k) for k in motif_utils.load(label_files[0]).keys()]
print(f'{len(label_files)} label files; k: {kvals}')

# ======================================================================
# One table per k
# ======================================================================

for k in kvals:
    dataframes_list = []
    for label_file in label_files:
        meta = motif_data.session_metadata(label_file, METADATA_FOLDER)
        if meta is None:
            print(f'no metadata for {label_file}')
            continue
        if any(pd.isna(v) for v in meta.values()):
            print(f'metadata for {label_file} has missing values')   # kept, as in the original

        labels_all_k = {int(key): v for key, v in motif_utils.load(label_file).items()}
        labels = labels_all_k[k]

        # Counts of each motif, 0 for motifs that don't occur; -1 = unlabelled windows
        missing = labels == -1
        counts = np.bincount(labels[~missing], minlength=k)
        cluster_ids = np.concatenate([[-1], np.arange(k)])
        cluster_counts = np.concatenate([[missing.sum()], counts])

        df = pd.DataFrame({name: [value] * len(cluster_ids) for name, value in meta.items()})
        df['cluster ID'] = cluster_ids
        df['cluster counts'] = cluster_counts
        dataframes_list.append(df)

    table = pd.concat(dataframes_list, axis=0)
    table.to_csv(os.path.join(COUNTS_FOLDER, f'clustering_{k}.csv'), index=False)
    print(f'k = {k}: {len(dataframes_list)} sessions -> clustering_{k}.csv')
