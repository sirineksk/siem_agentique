"""Build windows of consecutive flows per source address (Step 5).

A window is WINDOW_SIZE consecutive flows (in time order) of the same srcip.
Windows do not overlap when WINDOW_STRIDE == WINDOW_SIZE. Leftover flows
(fewer than WINDOW_SIZE at the end of a source) are dropped.
"""
from collections import Counter

import numpy as np
import pandas as pd

import config


def window_indices(srcip, window_size=None, stride=None):
    """Return an int array (n_windows, window_size) of row positions.

    srcip must be sorted so that the flows of one source are consecutive
    (flows.parquet is already sorted by srcip then Stime).
    """
    window_size = window_size or config.WINDOW_SIZE
    stride = stride or config.WINDOW_STRIDE
    values = np.asarray(srcip)
    # first row of every source block
    boundaries = np.flatnonzero(np.r_[True, values[1:] != values[:-1], True])
    blocks = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        starts = np.arange(start, end - window_size + 1, stride)
        if len(starts):
            blocks.append(starts[:, None] + np.arange(window_size))
    if not blocks:
        return np.empty((0, window_size), dtype=np.int64)
    return np.concatenate(blocks)


def _window_category(categories, codes_by_cat):
    """Most frequent non-Normal category of each window, else Normal."""
    counts = np.stack([(categories == c).sum(axis=1) for c in codes_by_cat], axis=1)
    best = counts.argmax(axis=1)
    has_attack = counts.max(axis=1) > 0
    names = np.array(codes_by_cat, dtype=object)
    return np.where(has_attack, names[best], "Normal")


def _count_distinct(array):
    """Number of distinct values in each row of a 2-D array."""
    ordered = np.sort(array, axis=1)
    return (ordered[:, 1:] != ordered[:, :-1]).sum(axis=1) + 1


def build_windows(flows, feature_columns, window_size=None, stride=None):
    """Cut the flows into windows.

    Returns a dict with:
      X          (n_windows, window_size, n_features) float32, NOT scaled
      y          (n_windows,) window label: 1 if at least one flow has Label=1
      y_flows    (n_windows, window_size) label of each flow
      window_ids (n_windows,) text ids such as 'w000001'
      meta       DataFrame: window_id, srcip, attack_cat, unique_dst_ips,
                 unique_dst_ports, dstip_main
    """
    window_size = window_size or config.WINDOW_SIZE
    index = window_indices(flows["srcip"].to_numpy(), window_size, stride)

    features = flows[feature_columns].to_numpy(dtype="float32")
    labels = flows["Label"].to_numpy()[index]
    cats = flows["attack_cat"].to_numpy(dtype=object)[index]
    attack_names = sorted(set(np.unique(cats)) - {"Normal"})

    dstip = flows["dstip"].to_numpy(dtype=object)[index]
    dst_codes = pd.factorize(dstip.ravel())[0].reshape(dstip.shape)
    dsport = flows["dsport"].to_numpy()[index]

    window_ids = np.array([f"w{i:06d}" for i in range(1, len(index) + 1)])
    meta = pd.DataFrame(
        {
            "window_id": window_ids,
            "srcip": flows["srcip"].to_numpy(dtype=object)[index[:, 0]],
            "attack_cat": _window_category(cats, attack_names) if attack_names else "Normal",
            "unique_dst_ips": _count_distinct(dst_codes),
            "unique_dst_ports": _count_distinct(dsport),
            "dstip_main": [Counter(row).most_common(1)[0][0] for row in dstip],
        }
    )
    return {
        "X": features[index],
        "y": labels.max(axis=1).astype("int8"),
        "y_flows": labels.astype("int8"),
        "window_ids": window_ids,
        "meta": meta,
    }
