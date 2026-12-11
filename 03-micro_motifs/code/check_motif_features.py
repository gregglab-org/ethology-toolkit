# check_motif_features.py -- tests of motif_features.py on synthetic poses, for any skeleton.
#
# For several skeletons (ours from motif_settings.py, plus made-up ones with different numbers of points,
# pairs listed right-first, interleaved orders, no pairs, only pairs) and window lengths, it checks that:
#   1. the number of features is (W n)(W n - 1)/2;
#   2. features are unchanged when the poses are moved, turned, resized, or mirrored (a mirror image
#      flips the coordinates AND swaps every left point with its partner in every frame);
#   3. features are unchanged when only the labels are swapped (left <-> right partner in every frame),
#      the symmetry that orbit pooling removes;
#   4. features agree with a slow, independent construction: list every distance, find its mirror
#      partner by brute force, and pool partners into sum and |difference|;
#   5. nothing but handedness is lost: from the features, every distance can be recovered up to the swap;
#   6. features DO change under changes that are not symmetries (swapping a pair in only one frame,
#      swapping only one of several pairs, swapping a paired point with a midline point, reversing time),
#      so the tests above are not passing trivially;
#   7. a missing point makes exactly the features that involve it missing;
#   8. bad mirror pairs are refused.
# Run from the command line (python check_motif_features.py) or chunk by chunk. Takes a few seconds.

import os
import sys
import numpy as np

CODE_FOLDER = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''
if not CODE_FOLDER:
    raise ValueError('Set CODE_FOLDER to the 03-micro_motifs/code folder of this repository')
sys.path.insert(0, CODE_FOLDER)
import motif_settings as S
from motif_features import orbit_pooled_features_windowed, feature_groups

rng = np.random.default_rng(0)
TOL = 1e-9          # poses are float64 here, so invariant features agree to rounding


def random_poses(T, K):
    """T frames of K random points, with some movement from frame to frame."""
    return np.cumsum(rng.normal(size=(T, K, 2)), axis=0) + rng.normal(scale=5, size=(1, K, 2))


def mirror_labels(coords, pairs):
    """Swap every point with its mirror partner (all frames)."""
    out = coords.copy()
    for a, b in pairs:
        out[:, [a, b]] = coords[:, [b, a]]
    return out


def brute_force_features(coords, used, pairs, W):
    """Independent construction for the first window: list every distance, find its mirror image
    by brute force, and pool. Returns the unpooled distances (sorted) and, for each pooled pair of
    distances, (larger, smaller) (sorted rows)."""
    partner = {p: p for p in used}
    for a, b in pairs:
        partner[a], partner[b] = b, a
    points = [(s, p) for s in range(W) for p in used]           # window points: (frame, keypoint)
    dist = {}
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            (s1, p1), (s2, p2) = points[i], points[j]
            dist[frozenset(points[i:i + 1] + points[j:j + 1])] = np.linalg.norm(coords[s1, p1] - coords[s2, p2])
    scale = np.mean(list(dist.values()))
    done, singles, pooled = set(), [], []
    for key, d in dist.items():
        if key in done:
            continue
        (s1, p1), (s2, p2) = tuple(key)
        mkey = frozenset([(s1, partner[p1]), (s2, partner[p2])])   # mirror image of this distance
        done |= {key, mkey}
        if mkey == key:
            singles.append(d / scale)
        else:
            pooled.append(sorted([d / scale, dist[mkey] / scale], reverse=True))
    pooled = np.array(pooled).reshape(-1, 2)
    return np.sort(singles), pooled[np.lexsort(pooled.T[::-1])]


def split_features(F_row, used, pairs, W):
    """Undo the pooling of one feature row (block order of motif_features.py): unpooled distances
    (sorted) and, for each sum/|difference| pair, (larger, smaller) = ((sum + diff)/2, (sum - diff)/2)."""
    L, R, M = feature_groups(used, pairs)
    nM, nL = len(M) * W, len(L) * W
    sizes = [nM * (nM - 1) // 2, nL * nM, nL * nM, nL * (nL - 1) // 2, nL * (nL - 1) // 2,
             nL * (nL - 1) // 2, nL * (nL - 1) // 2, nL]
    blocks = np.split(F_row, np.cumsum(sizes)[:-1])
    singles = np.concatenate([blocks[0], blocks[7]])
    s = np.concatenate([blocks[1], blocks[3], blocks[5]])
    d = np.concatenate([blocks[2], blocks[4], blocks[6]])
    pooled = np.stack([(s + d) / 2, (s - d) / 2], axis=1)
    return np.sort(singles), pooled[np.lexsort(pooled.T[::-1])], (d >= 0).all()


def check(name, condition):
    print(f"  {'ok  ' if condition else 'FAIL'} {name}")
    if not condition:
        raise AssertionError(name)


# Skeletons: (description, number of keypoints, points used, mirror pairs)
skeletons = [
    ('ours (motif_settings.py)', S.N_KEYPOINTS, S.USED_POINTS, S.MIRROR_PAIRS),
    ('11 points, 9 used, pairs interleaved and listed right-first', 11,
     [0, 1, 2, 3, 5, 6, 7, 8, 10], [(5, 0), (2, 7), (8, 3)]),
    ('5 points, no pairs', 5, [0, 1, 2, 3, 4], []),
    ('6 points, all paired', 6, [0, 1, 2, 3, 4, 5], [(0, 1), (3, 2), (4, 5)]),
    ('2 points, one pair', 2, [0, 1], [(0, 1)]),
    ('4 points, one pair, one midline point excluded', 4, [0, 1, 2], [(1, 2)]),
]

for desc, K, used, pairs in skeletons:
    for W in [1, 3, 5]:
        print(f'{desc}, W = {W}')
        T = 12
        X = random_poses(T, K)
        F = orbit_pooled_features_windowed(X, used, pairs, W)
        n = len(used) * W

        # 1. Size
        check('number of features = (W n)(W n - 1)/2', F.shape == (T - W + 1, n * (n - 1) // 2))

        # 2. Movement, turning, resizing, mirroring
        theta = rng.uniform(0, 2 * np.pi)
        Rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        moved = X @ Rot.T + rng.normal(scale=100, size=2)
        check('unchanged by moving and turning', np.allclose(orbit_pooled_features_windowed(moved, used, pairs, W), F, atol=TOL, rtol=0))
        check('unchanged by resizing', np.allclose(orbit_pooled_features_windowed(X * 3.7, used, pairs, W), F, atol=TOL, rtol=0))
        mirror = mirror_labels(X * np.array([-1, 1]), pairs)            # flip x and swap partners
        check('unchanged by mirroring', np.allclose(orbit_pooled_features_windowed(mirror, used, pairs, W), F, atol=TOL, rtol=0))
        all_together = mirror_labels(X @ Rot.T * 0.2 * np.array([1, -1]) + 7, pairs)
        check('unchanged by all of these together', np.allclose(orbit_pooled_features_windowed(all_together, used, pairs, W), F, atol=TOL, rtol=0))

        # 3. Swapping labels only
        swapped = orbit_pooled_features_windowed(mirror_labels(X, pairs), used, pairs, W)
        check('unchanged by swapping left/right labels', np.allclose(swapped, F, atol=TOL, rtol=0))

        # 4 + 5. Independent construction. Undoing the pooling in our features must give back exactly
        #    the brute-force distances, each pooled pair as (larger, smaller): so the features are right,
        #    and nothing but handedness (which of the two is which) is lost
        singles, pooled, diffs_ok = split_features(F[0], used, pairs, W)
        bf_singles, bf_pooled = brute_force_features(X, used, pairs, W)
        check('agrees with brute-force construction (unpooled distances)', np.allclose(singles, bf_singles, atol=TOL, rtol=0))
        check('agrees with brute-force construction (pooled pairs, both distances recovered)',
              pooled.shape == bf_pooled.shape and np.allclose(pooled, bf_pooled, atol=TOL, rtol=0) and diffs_ok)

        # 6. Not symmetries: these should change the features
        L, R, M = feature_groups(used, pairs)
        if len(pairs) > 0 and W > 1:
            Y = X.copy()
            a, b = pairs[0]
            Y[1::2, [a, b]] = X[1::2, [b, a]]                     # swap the pair in every other frame only
            check('changed by swapping a pair in some frames only', not np.allclose(orbit_pooled_features_windowed(Y, used, pairs, W), F, atol=1e-6))
        if len(pairs) > 1:
            a, b = pairs[0]
            Y = X.copy(); Y[:, [a, b]] = X[:, [b, a]]             # swap one pair, not the others
            check('changed by swapping only one of the pairs', not np.allclose(orbit_pooled_features_windowed(Y, used, pairs, W), F, atol=1e-6))
        if len(pairs) > 0 and len(M) > 0:
            a = pairs[0][0]; m = used[M[0]]
            Y = X.copy(); Y[:, [a, m]] = X[:, [m, a]]             # swap a paired point with a midline point
            check('changed by swapping a paired point with a midline point', not np.allclose(orbit_pooled_features_windowed(Y, used, pairs, W), F, atol=1e-6))
        if W > 1:
            check('changed by reversing time', not np.allclose(orbit_pooled_features_windowed(X[::-1], used, pairs, W)[::-1], F, atol=1e-6))

        # 7. A missing point: NaN only in the windows that contain it, and there in exactly the features
        #    that involve it. A midline point is in n - 1 distances, each its own feature or pooled with
        #    one distance to the mirror partner of the other point: n - 1 NaN features. A paired point
        #    is in one unpooled distance (to its own partner, same frame) and n - 2 pooled pairs of 2
        #    features each: 2n - 3.
        if n > 2:
            P = used[0]
            Y = X.copy(); Y[W - 1, P] = np.nan                    # in windows 0 .. W-1 only
            G = orbit_pooled_features_windowed(Y, used, pairs, W)
            check('missing point: NaNs in the windows containing it, none elsewhere',
                  np.isnan(G[:W]).any(axis=1).all() and not np.isnan(G[W:]).any())
            is_paired = any(P in pair for pair in pairs)
            check('missing point: NaN in exactly the features involving it',
                  np.isnan(G[0]).sum() == (2 * n - 3 if is_paired else n - 1))
        print()

# 8. Bad mirror pairs are refused
print('Refused mirror pairs')
for bad, why in [([(0, 1), (1, 2)], 'point in two pairs'), ([(0, 0)], 'point paired with itself'),
                 ([(0, 4)], 'partner not used')]:
    try:
        orbit_pooled_features_windowed(random_poses(5, 5), [0, 1, 2, 3], bad, 3)
        check(f'refuses {why}', False)
    except ValueError:
        check(f'refuses {why}', True)

print('\nAll checks passed.')
