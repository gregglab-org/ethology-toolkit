"""
motif_clustering.py -- the clustering methods: stability of k-means for a given number of clusters
(k), choice of k from the stability scores, and the final fit. Taken unchanged from the lab's original
pose_clustering.py (numbers in the default arguments are the original's).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score


def align_perm(Ca, Cb):
    """Permutation p such that Cb[p[i]] matches Ca[i] best (by L2)."""
    D = ((Ca[:, None, :] - Cb[None, :, :])**2).sum(-1)
    r, c = linear_sum_assignment(D)
    p = np.empty_like(c); p[r] = c
    return p


def kmeans_fit_predict(Z_train, Z_probe, k, seed, n_init=16):
    """Fit k-means to Z_train; return the centres and the labels of Z_probe."""
    km = KMeans(n_clusters=k, init="k-means++", n_init=n_init,
                max_iter=500, tol=1e-4, algorithm="elkan",
                random_state=seed)
    km.fit(Z_train)
    labels_probe = km.predict(Z_probe)
    return km.cluster_centers_, labels_probe


def stability_scores(Z, k, rng, n_sub=96000, n_probe=96000, n_init=16, n_avg=64, random_seed=131):
    """
    Agreement between k-means fits to two separate random subsets, measured on a third subset,
    repeated n_avg times. Returns lists of adjusted Rand index (ARI) and adjusted mutual information
    (AMI); 1 = same partition, 0 = chance. (The k-means seeds are fixed, as in the original; the
    subsets come from rng.)
    """
    n = len(Z)
    if n < 2 * n_sub + n_probe:
        raise ValueError(f'{n} windows: fewer than the 2 x {n_sub} + {n_probe} needed; lower N_SUB and N_PROBE')
    ari_scores, ami_scores = [], []
    for i in range(n_avg):
        # Draw disjoint subsamples and a probe set
        all_idx = np.arange(n)
        rng.shuffle(all_idx)
        Ia = all_idx[:n_sub]
        Ib = all_idx[n_sub:2*n_sub]
        Ip = all_idx[2*n_sub:2*n_sub + n_probe]

        Za, Zb, Zp = Z[Ia], Z[Ib], Z[Ip]

        Ca, lab_p_a = kmeans_fit_predict(Za, Zp, k, seed=random_seed+1, n_init=n_init)
        Cb, lab_p_b = kmeans_fit_predict(Zb, Zp, k, seed=random_seed+2, n_init=n_init)
        # align B to A (renumbering does not change ARI or AMI; kept from the original)
        perm = align_perm(Ca, Cb)
        lab_p_b = perm[lab_p_b]
        ari = adjusted_rand_score(lab_p_a, lab_p_b)
        ami = adjusted_mutual_info_score(lab_p_a, lab_p_b, average_method="arithmetic")
        ari_scores += [ari]
        ami_scores += [ami]
        print(f"{k}\t{ari:.4f}\t{ami:.4f}")
    return ari_scores, ami_scores


def find_peaks(ari_scores):
    """
    Values of k where the mean ARI is higher than at both neighbouring k, as (k, prominence) sorted
    from most to least prominent. Prominence = mean ARI at k minus the mean of the 5 values centred on k
    (so the 2 smallest and 2 largest k tested cannot be peaks).
    """
    all_k = np.sort(list(ari_scores.keys()))
    ari_avg_k = [np.mean(ari_scores[k]) for k in all_k]
    peaks = []
    for i in range(2, len(all_k)-2):
        k = all_k[i]
        ispeak = ari_avg_k[i] > ari_avg_k[i-1] and ari_avg_k[i] > ari_avg_k[i+1]
        local_mean = np.mean([ari_avg_k[j] for j in range(i-2, i+3)])
        peak_mag = ari_avg_k[i] - local_mean
        if ispeak:
            peaks += [(k, peak_mag)]
    order = np.argsort([mag for k, mag in peaks])[::-1]
    return [peaks[i] for i in order]


def fit_final_kmeans(Z, k, n_restarts=32, n_init=32, batch_size=128000):
    """Mini-batch k-means on all windows, n_restarts times (seeds 0, 1, ...); keeps the fit with the
    lowest within-cluster sum of squares (inertia)."""
    nbatches = int(np.ceil(len(Z) / batch_size))
    models_seeds = []
    for seed in range(n_restarts):
        mbk = MiniBatchKMeans(
          n_clusters=k,
          init="k-means++",
          n_init=n_init,            # multiple restarts happen inside .fit
          batch_size=batch_size,
          max_iter=nbatches,        # number of minibatch updates per init (upper bound)
          max_no_improvement=20,    # early stop if inertia stops improving
          reassignment_ratio=0.01,  # helps recover dead/empty clusters
          random_state=seed,
          verbose=0
        )
        mbk.fit(Z)
        models_seeds.append(mbk)
        print(f'k = {k}, seed {seed}: inertia {mbk.inertia_:.6g}')
    return min(models_seeds, key=lambda m: m.inertia_)
