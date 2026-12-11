# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)


import numpy as np
import pickle as pkl
import os
import sys
import gc
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from scipy.optimize import linear_sum_assignment

def barplot(x, names=None, title=None):
    
    if type(x) is dict:
      if names is None:
        names = list(x.keys())
      x = np.array([x[k] for k in names])
    plt.clf()
    plt.bar(names, x)
    if title is not None:
      plt.title(title)
    plt.show()

def save(x, filename):
    with open(filename, 'wb') as file:
        pkl.dump(x, file)

def load(filename):
    with open(filename, 'rb') as file:
        return pkl.load(file)

def orbit_pooled_features(X, eps=1e-8):
    """
    X: (T, N=14, 2) array of keypoint coordinates
    Returns: (T, 91) invariant features as described (mu and |delta| pools + extras)
    """
    T, N, _ = X.shape
    assert N == 14, "Expected 14 keypoints"

    # Index map (for clarity)
    nose, head_center, ear_L, ear_R, neck, body_L, body_M, body_R, hip_L, hip_M, hip_R, tail_base, tail_center, tail_tip = range(14)

    # Left/right pairs and midline indices
    LR_pairs = np.array([[ear_L, ear_R],
                         [body_L, body_R],
                         [hip_L,  hip_R]], dtype=int)         # shape (3, 2)
    L = LR_pairs[:, 0]                                       # (3,)
    R = LR_pairs[:, 1]                                       # (3,)
    midline = np.array([nose, head_center, neck, body_M, hip_M, tail_base, tail_center, tail_tip], dtype=int)  # (8,)

    # ---------- pairwise distances (translation & rotation invariant) ----------
    # D0[t,i,j] = ||X[t,i]-X[t,j]||
    diffs = X[:, :, None, :] - X[:, None, :, :]              # (T, N, N, 2)
    D0 = np.linalg.norm(diffs, axis=-1)                      # (T, N, N)

    # ---------- scale normalization (per-frame median pairwise distance) ----------
    iuN = np.triu_indices(N, k=1)
    s = np.median(D0[:, iuN[0], iuN[1]], axis=1)             # (T,)
    s = np.maximum(s, eps)
    D = D0 / s[:, None, None]                                # (T, N, N)

    feats = []

    # ---------- A) L/R pair vs midline: (mu, |delta|) for each pair×midline ----------
    DLc = D[:, L, :][:, :, midline]                          # (T, 3, 8)
    DRc = D[:, R, :][:, :, midline]                          # (T, 3, 8)
    mu_ac = 0.5 * (DLc + DRc)                                # (T, 3, 8)
    de_ac = np.abs(DLc - DRc)                                # (T, 3, 8)
    feats.append(mu_ac.reshape(T, -1))                       # 3*8 = 24
    feats.append(de_ac.reshape(T, -1))                       # 3*8 = 24   => subtotal 48

    # ---------- B) L/R pair vs L/R pair: ipsilateral & cross (mu, |delta|) ----------
    # unordered pair-types: (ear,body), (ear,hip), (body,hip)
    Aidx = np.array([0, 0, 1], dtype=int)
    Bidx = np.array([1, 2, 2], dtype=int)

    D_ll = D[:, L[Aidx], L[Bidx]]                            # (T, 3)
    D_rr = D[:, R[Aidx], R[Bidx]]                            # (T, 3)
    D_lr = D[:, L[Aidx], R[Bidx]]                            # (T, 3)
    D_rl = D[:, R[Aidx], L[Bidx]]                            # (T, 3)

    mu_ips = 0.5 * (D_ll + D_rr)                             # (T, 3)
    de_ips = np.abs(D_ll - D_rr)                             # (T, 3)
    mu_cross = 0.5 * (D_lr + D_rl)                           # (T, 3)
    de_cross = np.abs(D_lr - D_rl)                           # (T, 3)

    feats += [mu_ips, de_ips, mu_cross, de_cross]            # 4 * 3 = 12

    # ---------- C) Within-pair width ----------
    within = D[:, L, R]                                      # (T, 3)
    feats.append(within)                                     # 3

    # ---------- D) Midline vs midline (upper triangle) ----------
    M = D[:, midline][:, :, midline]                         # (T, 8, 8)
    iu8 = np.triu_indices(8, k=1)
    mid_mid = M[:, iu8[0], iu8[1]]                           # (T, 28)
    feats.append(mid_mid)                                    # 28

    F = np.concatenate(feats, axis=1)                        # (T, 91)
    assert F.shape[1] == 91
    return F





def orbit_pooled_features_windowed(coords, W=3):
    """
    Build reflection/rotation/translation/scale-invariant pose features for each *center* frame
    using all pairwise distances among the landmarks drawn from a temporal window.

    Parameters
    ----------
    coords : np.ndarray
        Array of shape (T, N=14, 2) with landmark (x, y) coordinates per frame.
        NaNs are allowed; any distance touching a NaN becomes NaN.
    W : int
        Odd number of frames to use per window (e.g., 3, 5, 7). The feature for a center frame
        uses landmarks from frames [t-h, ..., t+h], where h = (window_size-1)//2.

    Returns
    -------
    features : np.ndarray
        Array of shape (T - W + 1, D) with invariant features per *center* frame,
        where D depends on W. The construction:
          - Distances are translation/rotation invariant by definition.
          - Scale invariance uses per-window median pairwise distance.
          - Reflection invariance is achieved by orbit pooling:
              * for every left/right-swappable pair of landmarks, distances are pooled by
                (mean, absolute difference) so handedness is removed but the magnitude of
                lateral asymmetry is kept.

    Notes
    -----
    - The reflection action swaps all left↔right counterpart landmarks *within each time slice*.
      We pool distances across all time-slice combinations in the window.
    - The function operates in "valid" mode: first and last h frames do not produce features.
    """
    T, N, _ = coords.shape
    assert N == 14, "Expected 14 keypoints per frame."
    assert W % 2 == 1 and W >= 1, "window_size must be an odd positive integer."
    
    # We exclude the tail points from the feature space
    N = 12
    # ----- Landmark indices (fixed schema for the 14 points) -----
    (NOSE, HEAD_C, EAR_L, EAR_R, NECK,
     BODY_L, BODY_M, BODY_R, HIP_L, HIP_M, HIP_R,
     TAIL_BASE, TAIL_C, TAIL_TIP) = range(14)

    # Left/right swappable landmark *types* (within each time slice)
    LR_types = np.array([[EAR_L,  EAR_R],
                         [BODY_L, BODY_R],
                         [HIP_L,  HIP_R]], dtype=int)   # (3, 2)
    L_types = LR_types[:, 0]  # (3,)
    R_types = LR_types[:, 1]  # (3,)

    # Midline landmark types (fixed by reflection)
    MID_types = np.array([NOSE, HEAD_C, NECK, BODY_M, HIP_M, TAIL_BASE], dtype=int)  # (8,)

    # ----- Build sliding windows over time -----
    h = (W - 1) // 2
    n_out = T - 2 * h

    # Gather windows: (n_out, window_size, N, 2)
    # Windows are [0..W-1], [1..W], ..., [T-W..T-1]
    time_windows = (np.arange(n_out)[:, None] + np.arange(W)[None, :])  # (n_out, W)
    windowed = coords[:,:N][time_windows]                                              # (n_out, W, N, 2)

    # Flatten time-slices within each window so we treat all window landmarks uniformly
    # Shape: (n_out, W*N, 2)
    WN = W * N
    window_points = windowed.reshape(n_out, WN, 2)

    # ----- Pairwise distances per window (translation & rotation invariant) -----
    diffs = window_points[:, :, None, :] - window_points[:, None, :, :]  # (n_out, WN, WN, 2)
    D_raw = np.linalg.norm(diffs, axis=-1)                               # (n_out, WN, WN)

    # ----- Per-window scale for scale invariance -----
    iu_upper = np.triu_indices(WN, k=1)
    scale = np.nanmean(D_raw[:, iu_upper[0], iu_upper[1]], axis=1)     # (n_out,)
    D = D_raw / scale[:, None, None]                                   # (n_out, WN, WN)

    # ----- Build flattened indices for each time slice in the window -----
    # For time slice s in [0..W-1], the flat index base is s*N
    slice_base = (np.arange(W) * N)[:, None]               # (W, 1)

    # Flat indices for L, R, and MID landmarks across all time slices
    L_flat  = (slice_base + L_types[None, :]).astype(int)  # (W, 3)
    R_flat  = (slice_base + R_types[None, :]).astype(int)  # (W, 3)
    MID_flat= (slice_base + MID_types[None, :]).astype(int)  # (W, 8)

    # Convenience flattened 1D versions across all time slices
    L_all  = L_flat.reshape(-1)    # (W*3,)
    R_all  = R_flat.reshape(-1)    # (W*3,)
    MID_all= MID_flat.reshape(-1)  # (W*8,)

    # =========================================================================
    # Raw distances are separated into types, some that need to be symmetrized and some that don't.
    # To symmetrize, whenever we have two raw distances that are the same type, but opposite handed,
    # we compute the sum and absolute difference, which are both invariant to handedness
    # =========================================================================
    # Distances between midpoints (no need to symmetrize)
    tri_rows, tri_cols = np.triu_indices(len(MID_all), k=1)
    D_mid_to_mid = D[:, MID_all[tri_rows], MID_all[tri_cols]]

    # Distances from handed points to midline points
    D_L_to_mid = D[:, L_all[:, None],  MID_all[None, :]].reshape(n_out, -1)
    D_R_to_mid = D[:, R_all[:, None],  MID_all[None, :]].reshape(n_out, -1)

    # Distances between handed points on the same side    
    tri_rows, tri_cols = np.triu_indices(len(L_all), k=1)
    D_ips_ll = D[:, L_all[tri_rows], L_all[tri_cols]]
    D_ips_rr = D[:, R_all[tri_rows], R_all[tri_cols]]
    
    # Distances between handed points on opposite sides.
    # upper tri indices exclude pairs of the same type in the same frame, like (left ear, right ear)
    D_cross_lr = D[:, L_all[tri_rows], R_all[tri_cols]]
    D_cross_rl = D[:, R_all[tri_rows], L_all[tri_cols]]
    
    # Distances between pairs of the same type on opposite sides (no need to symmetrize)
    D_matching = D[:, L_all, R_all]
    
    # Symmetrize handed features
    D_side_to_mid_sum = D_L_to_mid + D_R_to_mid
    D_side_to_mid_diff = np.abs(D_L_to_mid - D_R_to_mid)
    
    D_ips_sum = D_ips_ll + D_ips_rr
    D_ips_diff = np.abs(D_ips_ll - D_ips_rr)
    
    D_cross_sum = D_cross_lr + D_cross_rl
    D_cross_diff = np.abs(D_cross_lr - D_cross_rl)
    
    features_list = [
      D_mid_to_mid,
      D_side_to_mid_sum, D_side_to_mid_diff,
      D_ips_sum, D_ips_diff,
      D_cross_sum, D_cross_diff,
      D_matching
    ]
    
    F = np.concatenate(features_list, axis=-1)
    
    return F



sys.path.append("C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/vision_model/")
from utils import (
  num, nanrange,
  blur, find_nan_gaps, lerp, fill_nan_gaps,
  count_parameters,
  plot_mouse_lines,
  plot, hist,
  read_DLC_label_csv, trial_arena_from_name, get_arena_circle, get_tunnel_center
  
)

WINDOW_SIZE = 3

save_folder = f'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/behavior_analysis/saved_results/pose_clustering_{WINDOW_SIZE}frames/'

# Finds a correspondence between centroids in 2 clusterings, based on distance
def align_perm(Ca, Cb):
    """Permutation p such that Cb[p[i]] matches Ca[i] best (by L2)."""
    D = ((Ca[:, None, :] - Cb[None, :, :])**2).sum(-1)
    r, c = linear_sum_assignment(D)
    p = np.empty_like(c); p[r] = c
    return p

# Fits a k-means model and predicts labels
def kmeans_fit_predict(Z_train, Z_probe, k, seed):
    km = KMeans(n_clusters=k, init="k-means++", n_init=n_init,
                max_iter=500, tol=1e-4, algorithm="elkan",
                random_state=seed)
    km.fit(Z_train)
    labels_probe = km.predict(Z_probe)
    return km.cluster_centers_, labels_probe


####################################
# Run feature extraction on all metabolic tracking data
# Aggregate into a single dataframe
# This step requires a ton of memory
tracking_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/tracking_results/pointnet/'
exp_folders = os.listdir(tracking_base_folder)

data_list = []
for exp in exp_folders:
    tracking_folder = os.path.join(tracking_base_folder, exp)
    tracking_files = os.listdir(tracking_folder)
    
    for f in tracking_files:
        print(f)
        tracking_file = os.path.join(tracking_folder, f)
        
        xy_coordinates = load(tracking_file)
        xy_coordinates = xy_coordinates.astype(np.float32)
        
        # Only process files where the mouse is present
        valid_rows = ~np.isnan(xy_coordinates[:,0,0])
        if valid_rows.sum() < 5000:
          continue
        
        F = orbit_pooled_features_windowed(xy_coordinates, WINDOW_SIZE)
        
        # Remove frames with nans (any nan present in the window)
        nanrows = np.sum(np.isnan(F), axis=-1) > 0
        F = F[~nanrows]
        
        data_list += [F]

F = np.concatenate(data_list, axis=0)

gc.collect()

# Fit a center-and-scale transform and a PCA transform
# Delete dataframes that we no longer need to conserve memory
scaler = StandardScaler()
pca_full = PCA()

Fz = scaler.fit_transform(F)
del F
gc.collect()

z_full = pca_full.fit_transform(Fz)
del Fz
gc.collect()

# Save the transforms so they can be used during inference without being recomputed for subsets
scale_and_pca_transforms = {
  'scaler': scaler,
  'pca': pca_full
}
trans_file = os.path.join(save_folder, f'scale_and_pca_transforms_{WINDOW_SIZE}frame.pkl')
save(scale_and_pca_transforms, trans_file)
#scale_and_pca_transforms = load(trans_file)


# Determine a number of PCs to keep based on 95 percent variance
var_ratio = pca_full.explained_variance_ratio_
cumvar = np.cumsum(var_ratio)
# plt.clf()
# plt.bar(range(len(cumvar)), cumvar)
# plt.show()

keep_pcs = np.where(cumvar <= .95)[0][-1]


Z = z_full[:,:keep_pcs]


# Save the PCA compressed feature matrix (much smaller than the intermediate matrices used)
datafile = os.path.join(save_folder, f'pca_transformed_pose_features_{WINDOW_SIZE}frames.pkl')
#save(Z, datafile)
#Z = load(datafile)



del z_full, F, data_list
gc.collect()


########################################################
# Cluster stability test to determine optimal k for k-means

random_seed=131
rng = np.random.default_rng()

n = len(Z)
n_sub = 96000
n_probe = 96000
n_init = 16
n_avg = 64


ari_scores = {}
ami_scores = {}


# ari_filename = os.path.join(save_folder, 'ARI_scores.pkl')
# ami_filename = os.path.join(save_folder, 'AMI_scores.pkl')
# ari_scores = load(ari_filename)
# ami_scores = load(ami_filename)


ari_filename = os.path.join(save_folder, 'ARI_scores_96k_3frames.pkl')
ami_filename = os.path.join(save_folder, 'AMI_scores_96k_3frames.pkl')

k_list = np.arange(41,50)

for k in k_list:
    # k=64
    ari_scores_k = []
    ami_scores_k = []
    if k in ari_scores.keys():
        ari_scores_k = ari_scores[k]
        ami_scores_k = ami_scores[k]
    
    for i in range(n_avg):
        
        # Draw disjoint subsamples and a probe set
        all_idx = np.arange(n)
        rng.shuffle(all_idx)
        Ia = all_idx[:n_sub]
        Ib = all_idx[n_sub:2*n_sub]
        Ip = all_idx[2*n_sub:2*n_sub + n_probe]
        
        Za, Zb, Zp = Z[Ia], Z[Ib], Z[Ip]
    
        Ca, lab_p_a = kmeans_fit_predict(Za, Zp, k, seed=random_seed+1)
        Cb, lab_p_b = kmeans_fit_predict(Zb, Zp, k, seed=random_seed+2)
        # align B to A
        perm = align_perm(Ca, Cb)
        lab_p_b = perm[lab_p_b]
        ari = adjusted_rand_score(lab_p_a, lab_p_b)
        ami = adjusted_mutual_info_score(lab_p_a, lab_p_b, average_method="arithmetic")
        ari_scores_k += [ari]
        ami_scores_k += [ami]
        print(f"{k}\t{ari:.4f}\t{ami:.4f}")
    
    ari_scores[k] = ari_scores_k
    ami_scores[k] = ami_scores_k
    
    save(ari_scores, ari_filename)
    save(ami_scores, ami_filename)




# save(ari_scores, ari_filename)
# save(ami_scores, ami_filename)
save_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/behavior_analysis/saved_results/'
ari_filename = os.path.join(save_folder, 'ARI_scores_96k_init16.pkl')
ami_filename = os.path.join(save_folder, 'AMI_scores_96k_init16.pkl')


ari_avgs = {k: np.mean(scores) for k,scores in ari_scores.items()} 
ami_avgs = {k: np.mean(scores) for k,scores in ami_scores.items()}

barplot(ari_avgs, title='ARI score')
barplot(ami_avgs, title='AMI score')

x = np.sort(list(ami_avgs.keys()))
y = np.array([np.median(ari_scores[k]) for k in x])
plt.clf()
plt.bar(x[:50],y[:50])
plt.title('ARI score')
plt.show()


x = np.sort(list(ari_avgs.keys()))
y_ari = np.array([ari_avgs[k] for k in x])
y_ami = np.array([ami_avgs[k] for k in x])

plt.clf()
plt.plot(x[:40],y_ari[:40])
plt.plot(x[:40],y_ami[:40])
plt.show()

flierprops = dict(marker='o', markersize=1, markerfacecolor='black', linestyle='none')
x = np.sort(list(ari_scores.keys()))#[:50]
ari_scores_list = [ari_scores[k] for k in x]
plt.clf()
_=plt.boxplot(ari_scores_list, labels=x, flierprops=flierprops)
plt.ylabel('ARI score')
plt.xticks(fontsize=3)

y = [np.mean(ari_scores[k]) for k in x]
plt.plot(x-1,y)

for peak, _ in peaks:
  plt.axvline(x=peak-1, color='red', linestyle='dotted', linewidth=0.5)

plt.show()



n_bins=50
distr_list = []
for k in ari_scores:
    y = np.array(ari_scores[k])
    hist, _ = np.histogram(y, bins=n_bins, range=(0.5,1))
    hist = hist[::-1] / np.sum(hist)
    distr_list += [hist]
img = np.stack(distr_list, axis=1)

plt.clf()
plt.imshow(np.sqrt(img))
plt.show()


i=i+1
k = x[i]
plt.clf()
plt.hist(ari_scores[k])
plt.title(str(k))
plt.xlim(0,1)
plt.show()


i=i+1
plt.clf()
plt.bar(range(len(ami_scores[i])), ami_scores[i])
plt.show()


###################################
# Mini batch k means on the full dataset
ari_filename = os.path.join(save_folder, 'ARI_scores_96k_3frames.pkl')
ami_filename = os.path.join(save_folder, 'AMI_scores_96k_3frames.pkl')
ari_scores = load(ari_filename)


# pick values of k by looking for local peaks
all_k = np.sort(list(ari_scores.keys()))#[:50]
ari_avg_k = [np.mean(ari_scores[k]) for k in all_k]
peaks = []
for i in range(2, len(all_k)-2):
    k = all_k[i]
    ispeak = ari_avg_k[i] > ari_avg_k[i-1] and ari_avg_k[i] > ari_avg_k[i+1]
    local_mean = np.mean([ari_avg_k[i] for i in range(i-2, i+3)])
    peak_mag = ari_avg_k[i] - local_mean
    
    if ispeak:
      peaks += [(k, peak_mag)]

order = np.argsort([mag for k,mag in peaks])[::-1] 
peaks = [peaks[i] for i in order]


n = len(Z)
batch_size = 128000
nbatches = int(np.ceil(n / batch_size))
n_init = 32
n_restarts = 32


all_models = {}
for k, mag in peaks:
    
    models_seeds = []
    for seed in range(n_restarts):
        
        print(seed, '-------')
        mbk = MiniBatchKMeans(
          n_clusters=k,
          init="k-means++",
          n_init=n_init,            # multiple restarts happen inside .fit
          batch_size=batch_size,   # push as large as your CPU cache / RAM allows
          max_iter=nbatches,         # number of minibatch updates per init (upper bound)
          max_no_improvement=20,# early stop if inertia on validation stops improving
          reassignment_ratio=0.01,  # helps recover dead/empty clusters
          random_state=seed,
          verbose=0
        )
        
        mbk.fit(Z)
        
        models_seeds.append(mbk)
        print(k, seed)
    
    mbk = min(models_seeds, key=lambda m: m.inertia_)
    
    all_models[k] = mbk

cluster_filename = os.path.join(save_folder, 'clustering_all_k.pkl')
save(all_models, cluster_filename)

#all_models = load(cluster_filename)





#############################
# plotting

subsamp = np.random.choice(n, 100000, replace=False)

Zplot = Z[subsamp]

k=13
clustering = all_models[k]

labels = clustering.predict(Zplot)

plt.clf()
plt.scatter(Zplot[:, 0], Zplot[:, 1], c=labels, cmap='tab10', s=0.01)
plt.gca().set_aspect('equal')
plt.show()


import umap

subsamp = np.random.choice(n, 100000, replace=False)
zmap = Z[subsamp]
labels = clustering.predict(zmap)


umap_model = umap.UMAP(
    n_neighbors=30,      # local vs global structure
    min_dist=0.1,        # cluster tightness
    n_components=2,      # output embedding dim
    random_state=42,
    verbose=True
)

embedding = umap_model.fit_transform(zmap)   # shape (100_000, 2)

plt.clf()
plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='tab10', s=0.01)
plt.gca().set_aspect('equal')
plt.show()



#########################
# run inference
# gather metadata
import pandas as pd

meta_data_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/deepfeats/MouseTrackingData/FedFastedRefed_ForagingData/'
tracking_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/tracking_results/pointnet/'
exp_folders = os.listdir(tracking_base_folder)

save_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/behavior_analysis/pose_clustering/saved_results/pose_clustering_3frames_redone/'
trans_file = os.path.join(save_folder, 'scale_and_pca_transforms_3frame.pkl')
scale_and_pca_transforms = load(trans_file)

clustering_file = os.path.join(save_folder, 'clustering_all_k.pkl')
all_models = load(clustering_file)
kvals = list(all_models.keys())
pca_dims = all_models[kvals[0]].cluster_centers_.shape[-1]


# match experiment folders with their metadata
exp_meta_files = [
  ('24hr_fast', 'foraging_metadata_24hr_fasted.csv'),
  ('72hr_fast', 'foraging_metadata_72hr_fasted.csv'),
  ('refed', 'foraging_metadata_refeed.csv')
]

for exp, meta_file in exp_meta_files:
    
    tracking_folder = os.path.join(tracking_base_folder, exp)
    tracking_files = os.listdir(tracking_folder)
    
    # meta_full_file = os.path.join(meta_data_folder, meta_file)
    # meta_data = pd.read_csv(meta_full_file)
    # 
    # trials = [int(trial.split(' ')[-1]) for trial in meta_data['Trial'].to_list()]
    # arenas = [int(arena.split(' ')[-1]) for arena in meta_data['Arena'].to_list()]
    # meta_data = {(trials[idx], arenas[idx]): meta_data.loc[idx][2:].to_dict() for idx in range(meta_data.shape[0])}
    
    for f in tracking_files:
        
        print(f)
        trial, arena = trial_arena_from_name(f)
        
        tracking_file = os.path.join(tracking_folder, f)
        
        xy_coordinates = load(tracking_file)
        xy_coordinates = xy_coordinates.astype(np.float32)
        
        F = orbit_pooled_features_windowed(xy_coordinates)
        
        # transforms and kmeans prediction don't allow nans for some reason
        was_nan = np.sum(np.isnan(F), axis=-1) > 0
        F[was_nan] = 0
        
        Z = scale_and_pca_transforms['scaler'].transform(F)
        Z = scale_and_pca_transforms['pca'].transform(Z)
        Z = Z[:,:pca_dims]
        
        all_labels_k = {}
        for k in kvals:
            
            km = all_models[k]
            labels = km.predict(Z)
            labels[was_nan] = -1
            
            labels = labels.astype(np.int8)
            labels_all_k[k] = labels
        
        labels_save_folder = os.path.join(save_folder, 'cluster_labels')
        exp_save_folder = os.path.join(labels_save_folder, exp)
        
        save_name = 'Trial ' + str(trial) + ' arena ' + str(arena) + '.pkl'
        save_file = os.path.join(exp_save_folder, save_name)
        save(labels_all_k, save_file)

# After asigning cluster labels to all frames in the dataset, 
# make a condensed dataframe for linear modeling
dataframes_all_k = {}
for k in kvals:
    
    print(k, '------------------')
    dataframes_list = []
    
    for exp, meta_file in exp_meta_files:
        
        labels_save_folder = os.path.join(save_folder, 'cluster_labels')
        exp_save_folder = os.path.join(labels_save_folder, exp)
        
        meta_full_file = os.path.join(meta_data_folder, meta_file)
        meta_data = pd.read_csv(meta_full_file)
    
        trials = [int(trial.split(' ')[-1]) for trial in meta_data['Trial'].to_list()]
        arenas = [int(arena.split(' ')[-1]) for arena in meta_data['Arena'].to_list()]
        meta_data = {(trials[idx], arenas[idx]): meta_data.loc[idx][2:].to_dict() for idx in range(meta_data.shape[0])}
        
        trial_files = os.listdir(exp_save_folder)
        
        for f in trial_files:

            trial, arena = trial_arena_from_name(f)
            
            trial_full_path = os.path.join(exp_save_folder, f)
            labels_all_k = load(trial_full_path)
            
            clustering_k = labels_all_k[k]
            missing = clustering_k == -1
            clustering_k = clustering_k[~missing]
            
            all_cluster_counts = np.full(k, 0, dtype=np.int32)
            
            cluster_idx, counts = np.unique(clustering_k, return_counts=True)
            all_cluster_counts[cluster_idx] = counts
            
            all_cluster_idx = np.concatenate([[-1], range(k)])
            all_cluster_counts = np.concatenate([[missing.sum()], all_cluster_counts])
            
            nrows = len(all_cluster_idx)
            
            if (trial, arena) not in meta_data.keys():
                print(f'no metadata for {exp} trial {trial} arena {arena}')
                continue
            
            meta = meta_data[(trial, arena)]
            phase = [meta['Phase']] * nrows
            sex = [meta['Sex']] * nrows
            ID = [meta['ID']] * nrows
            fasting_state = [meta['Fasting state']] * nrows
            
            if np.isnan(meta['ID']):
                print(f'metadata for {exp} trial {trial} arena {arena} has missing values')
            #age = [meta['Age']] * nrows
            
            df = pd.DataFrame({
              'Mouse ID': ID,
              'Phase': phase,
              'Sex': sex,
              #'Age': age,
              'Fasting state': fasting_state,
              'cluster ID': all_cluster_idx,
              'cluster counts': all_cluster_counts
            })
            
            dataframes_list += [df]
    
    total_dataframe = pd.concat(dataframes_list, axis=0)
    
    counts_save_folder = os.path.join(save_folder, 'cluster_count_dataframes')
    counts_save_file = os.path.join(counts_save_folder, f'clustering_{k}.csv')
    
    total_dataframe.to_csv(counts_save_file, index=False)
        
        
        
# no metadata for refed trial 15 arena 1
# no metadata for refed trial 16 arena 1
# no metadata for refed trial 17 arena 3

# metadata for 24hr_fast trial 6 arena 2 has missing values
# metadata for 24hr_fast trial 6 arena 3 has missing values
# metadata for 24hr_fast trial 6 arena 4 has missing values
# metadata for 72hr_fast trial 15 arena 3 has missing values
# metadata for 72hr_fast trial 15 arena 4 has missing values
# metadata for 72hr_fast trial 21 arena 3 has missing values
# metadata for 72hr_fast trial 21 arena 4 has missing values
# metadata for 72hr_fast trial 3 arena 3 has missing values
# metadata for 72hr_fast trial 3 arena 4 has missing values
# metadata for 72hr_fast trial 9 arena 3 has missing values
# metadata for 72hr_fast trial 9 arena 4 has missing values
        





# Visualizing poses


































cluster_filename = os.path.join(save_folder, 'clustering.pkl')
trans_file = os.path.join(save_folder, 'scale_and_pca_transforms.pkl')
scale_and_pca_transforms = load(trans_file)
mbk = load(cluster_filename)


tracking_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/tracking_results/pointnet/'
exp_folders = os.listdir(tracking_base_folder)


data_list = []
clustering_list = []
meta_data_list = []
for exp in exp_folders:
    tracking_folder = os.path.join(tracking_base_folder, exp)
    tracking_files = os.listdir(tracking_folder)
    
    for f in tracking_files:
        
        trial, arena = trial_arena_from_name(f)
        print(exp, trial, arena)
        tracking_file = os.path.join(tracking_folder, f)
        
        xy_coordinates = load(tracking_file)
        
        xy_coordinates = xy_coordinates.astype(np.float32)
        nframes = len(xy_coordinates)
        nanrows = np.isnan(xy_coordinates[:,0,0])

        if (~nanrows).sum() < 5000:
          continue
        
        # Build the feature matrix
        F = orbit_pooled_features(xy_coordinates,0)
        # Set nans to zero so that pca.transform() and kmeans predict() won't complain
        F[nanrows] = 0
        
        # Apply the (previously fit) scaling and pca transforms
        Fz = scale_and_pca_transforms['scaler'].transform(F)
        z_full = scale_and_pca_transforms['pca'].transform(Fz)
        # Select the first 12 PCs
        Z = z_full[:,:12]
        
        # Assign to clusters, and invalidate the frames that were nan
        cluster_labels = mbk.predict(Z)
        cluster_labels[nanrows] = -1
        
        data_list += [Z]
        clustering_list += [cluster_labels]
        meta_data_list += [(exp, trial, arena, nframes)]
        
        
        

frame_breaks = np.cumsum([0] + [nframes for exp, trial, arena, nframes in meta_data_list])

Z = np.concatenate(data_list, axis=0)
cluster_labels = np.concatenate(clustering_list)

cluster_examples = []
for k in range(mbk.n_clusters):
    
    # Sample 100 random frames with cluster label k
    kframes = np.where(cluster_labels == k)[0]
    samp = np.random.choice(kframes, size=100)
    # Figure out which videos they come from, and their frame indices in those videos
    meta_indices = [np.where(f < frame_breaks)[0][0] - 1 for f in samp]
    samp_meta = [meta_data_list[i][:3] for i in meta_indices]
    
    frame_indices = np.array([samp[i] % (frame_breaks[meta_indices[i]] + 1) for i in range(len(samp))])
    
    samp_features = Z[samp]
    
    # Measure distance to the centroid
    centroid = mbk.cluster_centers_[k]
    dist = np.linalg.norm(samp_features - centroid, axis=-1)
    order = np.argsort(dist)
    
    # Order the set by closeness to the centroid
    samp_meta = [samp_meta[i] for i in order]
    samp_features = samp_features[order]
    frame_indices = frame_indices[order]
    
    cluster_examples += [{'meta': samp_meta, 'features': samp_features, 'frames': frame_indices}]

import cv2 as cv
video_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_raw_data/videos/'

k=0

i=-1
i=i+5

exp, trial, arena = cluster_examples[k]['meta'][i]
exp_folder = os.path.join(video_base_folder, exp)
videos = os.listdir(exp_folder)
vid_file = [v for v in videos if trial_arena_from_name(v) == (trial, arena)][0]
vid_file = os.path.join(exp_folder, vid_file)

vid = cv.VideoCapture(vid_file)
f = cluster_examples[k]['frames'][i]
_ = vid.set(cv.CAP_PROP_POS_FRAMES, f)
ret, frame = vid.read()
frame = frame[...,0]

tracking_folder = os.path.join(tracking_base_folder, exp)
tracking_file = [f for f in os.listdir(tracking_folder) if trial_arena_from_name(f) == (trial, arena)][0]
tracking_file = os.path.join(tracking_folder, tracking_file)
xy = load(tracking_file)

plt.clf()
plt.imshow(frame, cmap='gray')
plot_mouse_lines(xy[f], linecol='red', lw=0.5)
plt.text(150,25, f'cluster {k}: ex {i}')
plt.show()

# cluster 9 seems to capture sharp turn relative to tail, but the body is not very homogenous
# 10 captures rearing
