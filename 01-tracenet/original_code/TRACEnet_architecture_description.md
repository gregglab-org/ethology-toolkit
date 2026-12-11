# PointCorrectionNet: A Geometric Deep-Learning Model for Keypoint Trajectory Correction

## Overview

PointCorrectionNet is a post-processing network that refines per-frame 2-D keypoint predictions produced by a standard image-based keypoint detector (e.g., a U-Net or HRNet). Operating entirely in coordinate space rather than pixel space, it takes a short video window of noisy keypoint estimates together with a binary confidence mask and outputs an identically-shaped, geometrically consistent trajectory. The architecture alternates three *vector convolution* blocks with two *message-passing* blocks; all five blocks are translation-equivariant in the input coordinates and, by construction, deterministic functions of pairwise geometry alone. A learnable Fourier embedding of pairwise frame-time differences conditions the message-passing blocks. Coordinate outputs from all five intermediate blocks are supervised with a composite Huber + smoothness loss.

Throughout the document, inline math is delimited by `$ ... $` and display equations by `$$ ... $$`, using plain LaTeX syntax, so the equation source can be lifted directly into the manuscript.

---

## Notation

| Symbol | Meaning |
|---|---|
| $T$ | number of frames in the input window |
| $P = 14$ | number of tracked keypoints per frame |
| $\mathbf{x}_{t,i} \in \mathbb{R}^2$ | 2-D position of keypoint $i$ in frame $t$ |
| $m_{t,i} \in \{0,1\}$ | binary validity mask for keypoint $i$ in frame $t$ |
| $\mathbf{h}_t \in \mathbb{R}^{d}$ | learned frame embedding ($d = d_\text{in}$ entering a layer) |
| $w = 3$ | temporal window size of each convolution block |
| $\tau \in \{-1, 0, +1\}$ | offsets inside a 3-frame window |
| $\Delta t_{rs} = s - r$ | signed frame-time difference between receiver frame $r$ and sender frame $s$ |
| $\sigma$ | LeakyReLU with negative slope 0.01 |

Batch dimensions are omitted for clarity. Equivariant features (coordinates) carry the ambient 2-D Euclidean structure; invariant features (embeddings, distances) are Euclidean-invariant scalars.

---

## 1. Fourier time embedding

Pairwise frame-time differences $\Delta t_{rs}$ are mapped to a $2M$-dimensional invariant code with $M$ learnable log-spaced wavelengths $\lambda_k$ and phases $\phi_k$:

$$
\mathbf{e}^{\text{time}}_{rs,k} =
\bigl[\cos(\pi\,\Delta t_{rs}/\lambda_k + \phi_k),\;\sin(\pi\,\Delta t_{rs}/\lambda_k + \phi_k)\bigr],\qquad
k = 1, \ldots, M.
$$

With $M = T_\text{max}/2 = 16$, $\mathbf{e}^{\text{time}}_{rs} \in \mathbb{R}^{32}$. The log parameterization $\lambda_k = \exp(\tilde\lambda_k)$ guarantees positivity and yields approximately exponentially spaced wavelengths after initialization. The time embedding is computed once from the frame indices and re-used by both message-passing blocks.

---

## 2. Vector convolution block (`PointConv`)

The convolution block is the network's local-temporal operator. It consumes the current keypoint coordinates $\{\mathbf{x}_{t,i}\}$ and a frame embedding $\{\mathbf{h}_t\}$, and produces (i) a coordinate correction that shrinks the window by one frame on each side and (ii) an updated frame embedding. Every computation inside the block is a deterministic function of *pairwise differences* of the input coordinates, which makes the block translation- and reflection-equivariant.

### 2.1 Window extraction

For each interior frame $t \in \{2, \ldots, T-1\}$, a window of three consecutive frames $t+\tau,\ \tau \in \{-1, 0, 1\}$ is unfolded. The frame at offset $\tau=0$ is the *receiver* (center) and the three frames together form $3P = 42$ *sender* slots.

### 2.2 Pairwise differences and normalized distances

For center keypoint $i$ at frame $t$ and sender keypoint $j$ at offset $\tau$, the block computes

$$
\boldsymbol{\delta}_{t,i,(j,\tau)} = \mathbf{x}_{t,i} - \mathbf{x}_{t+\tau,j} \in \mathbb{R}^2,
\qquad
d_{t,i,(j,\tau)} = \lVert \boldsymbol{\delta}_{t,i,(j,\tau)} \rVert_2.
$$

A per-frame length scale is used to make distances unitless:

$$
s_t \;=\; \begin{cases}
\operatorname{median}\bigl(\{d_{t,i,(j,\tau)}\}_{i,j,\tau}\bigr) & \text{in PointConv 1 (median normalization)} \\[2pt]
\operatorname{mean}\bigl(\{d_{t,i,(j,\tau)}\}_{i,j,\tau}\bigr) & \text{in PointConv 2, 3 (mean normalization)}
\end{cases}
$$

and $\tilde d_{t,i,(j,\tau)} = d_{t,i,(j,\tau)} / s_t$. The 588-dimensional distance patch

$$
\mathbf{r}_t \;=\; \operatorname{flatten}\bigl(\{\tilde d_{t,i,(j,\tau)}\}_{i,j,\tau}\bigr) \in \mathbb{R}^{P\cdot P \cdot w} = \mathbb{R}^{588}
$$

is fully invariant to rigid motions of the input.

### 2.3 MLP and split outputs

The frame embedding is also unfolded over $w = 3$ frames and flattened to $\mathbf{g}_t \in \mathbb{R}^{w\,d_\text{in}}$. The concatenation $[\mathbf{g}_t \,\|\, \mathbf{r}_t] \in \mathbb{R}^{w\,d_\text{in} + 588}$ is passed through a two-layer MLP:

$$
\mathbf{z}_t \;=\; W_2\,\sigma\bigl(W_1\,[\mathbf{g}_t \,\|\, \mathbf{r}_t] + \mathbf{b}_1\bigr) + \mathbf{b}_2 \;\in\; \mathbb{R}^{d_\text{out} + 588},
$$

with hidden size 512. The output is split into a new embedding $\mathbf{h}'_t \in \mathbb{R}^{d_\text{out}}$ and a weight tensor $\boldsymbol{\omega}_t \in \mathbb{R}^{P \times P w}$:

$$
\mathbf{z}_t \;=\; \bigl[\,\mathbf{h}'_t \;\big\|\; \operatorname{vec}(\boldsymbol{\omega}_t)\,\bigr].
$$

In the final block (PointConv 3), $d_\text{out}=\varnothing$ and only the weight tensor is returned (no new embedding).

### 2.4 Weighted aggregation (vector messages)

A coordinate correction for each center keypoint is obtained as a weighted mean of the (equivariant) difference vectors:

$$
\Delta\mathbf{x}_{t,i} \;=\; \frac{1}{P w}\sum_{j=1}^{P}\sum_{\tau \in \{-1,0,1\}} \omega_{t,i,(j,\tau)}\,\boldsymbol{\delta}_{t,i,(j,\tau)} \;\in\; \mathbb{R}^2.
$$

Because the weights $\boldsymbol{\omega}_t$ are pure functions of invariants (distances and prior embeddings) and the differences $\boldsymbol{\delta}$ are equivariant, the message $\Delta\mathbf{x}_{t,i}$ transforms correctly under translation (invariant) and linear isometries (covariant).

### 2.5 Residual updates and embedding normalization

Coordinates are updated with a residual:

$$
\mathbf{x}^{\text{out}}_{t,i} \;=\; \mathbf{x}_{t,i} + \Delta\mathbf{x}_{t,i}.
$$

When $d_\text{in} = d_\text{out}$, the new embedding is also a residual update; otherwise it replaces the input. After the block, the embedding is standardized feature-wise to zero mean and unit variance:

$$
\mathbf{h}^{\text{out}}_t \;=\; \frac{\mathbf{h}'_t - \mu(\mathbf{h}'_t)}{\sigma(\mathbf{h}'_t)},
\qquad
\mu,\sigma \text{ taken over the feature dimension.}
$$

Each convolution block reduces the frame axis by $w - 1 = 2$ frames because only interior centers have a complete $w$-frame window.

---

## 3. Message-passing block (`MessagePassingFrames`)

The message-passing block is the network's global-temporal operator. It couples *every* pair of frames $(r, s)$ in the current window through learned receiver and sender projections of the frame embedding, together with within-frame and between-frame geometric features, gated by the Fourier time embedding.

### 3.1 Sender / receiver projections

Two linear maps project the embedding into receiver and sender spaces:

$$
\mathbf{u}^{\text{recv}}_r = W_R\,\mathbf{h}_r + \mathbf{b}_R, \qquad
\mathbf{u}^{\text{send}}_s = W_S\,\mathbf{h}_s + \mathbf{b}_S, \qquad
\mathbf{u}^{\text{recv}}_r,\,\mathbf{u}^{\text{send}}_s \in \mathbb{R}^{d_\text{proj}},
$$

with $d_\text{proj} = d_\text{emb}/2 = 256$.

### 3.2 Geometric features

All geometric features are scale-normalized by the grand mean of *within-frame* distances,

$$
\bar s \;=\; \operatorname{mean}_{r, i\neq j}\bigl\lVert\mathbf{x}_{r,i} - \mathbf{x}_{r,j}\bigr\rVert_2,
$$

to remove body-size and zoom variation.

For a pair of frames $(r, s)$ the block constructs three blocks of features:

$$
\mathbf{q}^{\text{recv}}_r \;=\; \frac{1}{\bar s}\,\bigl\{\lVert\mathbf{x}_{r,i}-\mathbf{x}_{r,j}\rVert\bigr\}_{i<j} \;\in\; \mathbb{R}^{P(P-1)/2} = \mathbb{R}^{91}
$$

$$
\mathbf{q}^{\text{send}}_s \;=\; \frac{1}{\bar s}\,\bigl\{\lVert\mathbf{x}_{s,i}-\mathbf{x}_{s,j}\rVert\bigr\}_{i<j} \;\in\; \mathbb{R}^{91}
$$

$$
\mathbf{q}^{\text{between}}_{rs} \;=\; \frac{1}{\bar s}\,\bigl\{\lVert\mathbf{x}_{r,i}-\mathbf{x}_{s,j}\rVert\bigr\}_{i,j} \;\in\; \mathbb{R}^{P\cdot P} = \mathbb{R}^{196}.
$$

### 3.3 Concatenation, linear mix and FiLM-style time modulation

Per pair $(r, s)$, the block concatenates projected embeddings and distance features,

$$
\mathbf{c}_{rs} \;=\; [\mathbf{u}^{\text{recv}}_r \,\|\, \mathbf{u}^{\text{send}}_s \,\|\, \mathbf{q}^{\text{recv}}_r \,\|\, \mathbf{q}^{\text{send}}_s \,\|\, \mathbf{q}^{\text{between}}_{rs}] \;\in\; \mathbb{R}^{2 d_\text{proj} + 2\cdot91 + 196} = \mathbb{R}^{890},
$$

mixes them linearly and applies a feature-wise linear modulation (FiLM) conditioned on the Fourier time embedding:

$$
\mathbf{m}_{rs} = W_M\,\mathbf{c}_{rs} + \mathbf{b}_M, \qquad \mathbf{m}_{rs}\in\mathbb{R}^{d_\text{mix}} = \mathbb{R}^{512},
$$

$$
\boldsymbol{\gamma}_{rs} = W_\gamma\,\mathbf{e}^{\text{time}}_{rs}, \qquad
\boldsymbol{\beta}_{rs}  = W_\beta\,\mathbf{e}^{\text{time}}_{rs},
$$

$$
\tilde{\mathbf{m}}_{rs} = (1 + \boldsymbol{\gamma}_{rs}) \odot \mathbf{m}_{rs} + \boldsymbol{\beta}_{rs}.
$$

Here $\odot$ denotes the element-wise product. FiLM conditioning lets the time lag between $r$ and $s$ rescale every feature channel, realizing a continuous, learned analogue of relative-position attention.

### 3.4 Message MLP and split outputs

A two-layer MLP maps the modulated mix to the combined message tensor,

$$
\boldsymbol{\mu}_{rs} \;=\; W^{(\text{mp})}_2\,\sigma\bigl(W^{(\text{mp})}_1\,\tilde{\mathbf{m}}_{rs} + \mathbf{b}^{(\text{mp})}_1\bigr) + \mathbf{b}^{(\text{mp})}_2 \;\in\; \mathbb{R}^{d_\text{emb} + 2 P^2},
$$

with hidden size 1024 and $d_\text{emb} + 2P^2 = 512 + 392 = 904$. The output is split into an invariant message and a weight tensor for equivariant messages,

$$
\boldsymbol{\mu}_{rs} \;=\; \bigl[\,\boldsymbol{\mu}^{\text{inv}}_{rs} \;\big\|\; \operatorname{vec}(W^{\text{eq}}_{rs})\bigr],
\quad
\boldsymbol{\mu}^{\text{inv}}_{rs}\in\mathbb{R}^{d_\text{emb}},\;
W^{\text{eq}}_{rs}\in\mathbb{R}^{P \times 2P}.
$$

### 3.5 Equivariant (vector) messages

For each receiver frame $r$ and receiver keypoint $i$, the block assembles two sets of equivariant difference vectors — the receiver's intra-frame differences and the between-frame differences to the sender $s$ — and concatenates them along the sender-keypoint axis:

$$
\boldsymbol{\delta}^{\text{eq}}_{r,i,(s,k)} =
\begin{cases}
\mathbf{x}_{r,i} - \mathbf{x}_{r,k}, & k \in \{1, \ldots, P\} \quad\text{(intra-receiver)} \\[2pt]
\mathbf{x}_{r,i} - \mathbf{x}_{s,k-P}, & k \in \{P+1, \ldots, 2P\} \quad\text{(between-frame)}
\end{cases}
$$

The coordinate correction for receiver $(r, i)$ is a doubly-averaged weighted sum over senders $s$ and sender slots $k$:

$$
\Delta \mathbf{x}_{r,i} \;=\; \frac{1}{T \cdot 2P}\sum_{s=1}^{T}\sum_{k=1}^{2P} W^{\text{eq}}_{rs,i,k}\;\boldsymbol{\delta}^{\text{eq}}_{r,i,(s,k)} \;\in\; \mathbb{R}^2,
$$

and the coordinate update is a residual:

$$
\mathbf{x}^{\text{out}}_{r,i} = \mathbf{x}_{r,i} + \Delta\mathbf{x}_{r,i}.
$$

### 3.6 Invariant (embedding) messages with learned attention

A scalar attention logit is read off the same modulated mix and softmaxed over sender frames:

$$
a_{rs} \;=\; \frac{\exp\bigl(\mathbf{w}_a^{\top}\tilde{\mathbf{m}}_{rs}\bigr)}{\sum_{s'} \exp\bigl(\mathbf{w}_a^{\top}\tilde{\mathbf{m}}_{rs'}\bigr)}.
$$

The invariant update to receiver embedding $\mathbf{h}_r$ is the attention-weighted mean of the invariant messages,

$$
\Delta \mathbf{h}_r \;=\; \frac{1}{T}\sum_{s=1}^{T} a_{rs}\,\boldsymbol{\mu}^{\text{inv}}_{rs},
\qquad
\mathbf{h}^{\text{out}}_r = \mathbf{h}_r + \Delta \mathbf{h}_r.
$$

After the block, $\mathbf{h}^{\text{out}}$ is standardized feature-wise as in §2.5. The frame axis is *not* trimmed by a message-passing block.

---

## 4. Full network

Let $\text{Conv}_\ell$ denote the $\ell$-th vector convolution block and $\text{MP}_\ell$ the $\ell$-th message-passing block. Let $\mathcal{N}$ denote the feature-wise standardization of §2.5. With input coordinates $\mathbf{X} \in \mathbb{R}^{T \times P \times 2}$ and input mask $\mathbf{M} \in \{0,1\}^{T \times P}$, the forward pass is

$$
\begin{aligned}
\mathbf{H}^{(0)} &= \mathbf{M},\\
(\mathbf{H}^{(1)}, \mathbf{X}^{(1)}) &= \mathcal{N}\!\circ\!\text{Conv}_1(\mathbf{H}^{(0)}, \mathbf{X}),\\
(\mathbf{H}^{(2)}, \mathbf{X}^{(2)}) &= \mathcal{N}\!\circ\!\text{MP}_1(\mathbf{H}^{(1)}, \mathbf{X}^{(1)}, \mathbf{E}^{\text{time}}),\\
(\mathbf{H}^{(3)}, \mathbf{X}^{(3)}) &= \mathcal{N}\!\circ\!\text{Conv}_2(\mathbf{H}^{(2)}, \mathbf{X}^{(2)}),\\
(\mathbf{H}^{(4)}, \mathbf{X}^{(4)}) &= \mathcal{N}\!\circ\!\text{MP}_2(\mathbf{H}^{(3)}, \mathbf{X}^{(3)}, \mathbf{E}^{\text{time}}),\\
\mathbf{X}^{(5)} &= \text{Conv}_3(\mathbf{H}^{(4)}, \mathbf{X}^{(4)}).
\end{aligned}
$$

The network returns the sequence $(\mathbf{X}^{(1)}, \mathbf{X}^{(2)}, \mathbf{X}^{(3)}, \mathbf{X}^{(4)}, \mathbf{X}^{(5)})$; $\mathbf{X}^{(5)}$ is the final corrected trajectory. Because the three convolution blocks each shrink the frame axis by $2$ and the message-passing blocks preserve it, $\mathbf{X}^{(5)} \in \mathbb{R}^{(T-6)\times P \times 2}$. The first block maps the binary mask to a 512-dim embedding ($d_\text{in}=P=14$, $d_\text{out}=512$); the middle blocks keep $d=512$; the last block uses $d_\text{out}=\varnothing$ and emits coordinates only. Time embeddings $\mathbf{E}^{\text{time}}$ are computed once and re-indexed after each convolution trims the frame axis.

---

## 5. Loss

Deep supervision is applied at every one of the five intermediate coordinate outputs. For each output $\mathbf{X}^{(\ell)}$ let $\mathbf{Y}^{(\ell)}$ and $\mathbf{M}^{(\ell)}_\text{out}$ denote the correspondingly trimmed ground-truth coordinates and validity mask; let $s_b$ denote a per-batch pixel scale (animal-size normalization) and let $\pi_i$ denote per-part loss weights. The layer loss is the sum of three terms.

**Huber positional loss.**  With $\tau = 25/s_b$ (roughly 10 pixels) and $e_{t,i} = \lVert\mathbf{x}^{(\ell)}_{t,i} - \mathbf{y}^{(\ell)}_{t,i}\rVert / s_b$,

$$
\mathcal{L}_\text{huber}^{(\ell)} \;=\; \operatorname{mean}_{t,i}\Bigl[\, m_{t,i}^\text{out}\,\pi_i\,\rho_\tau(e_{t,i})\,\Bigr],\qquad
\rho_\tau(e) = \begin{cases} \tfrac12 e^2, & e \le \tau, \\ \tau(e - \tfrac12 \tau), & e > \tau. \end{cases}
$$

**Skeletal smoothness loss.** Let $D^{(\ell)}_{(i,j),t} = \lVert\mathbf{x}^{(\ell)}_{t,i} - \mathbf{x}^{(\ell)}_{t,j}\rVert / s_b$. Denoting the first temporal difference by $\Delta_t$,

$$
\mathcal{L}_\text{skel}^{(\ell)} \;=\; \operatorname{mean}_t \bigl(\Delta_t D^{(\ell)}_{(11,8)}\bigr)^2
+ \operatorname{mean}_t \bigl(\Delta_t D^{(\ell)}_{(11,10)}\bigr)^2
+ \operatorname{mean}_t \bigl(\Delta_t D^{(\ell)}_{(11,12)}\bigr)^2
+ \operatorname{mean}_t \bigl(\Delta_t D^{(\ell)}_{(12,13)}\bigr)^2
+ 5\,\operatorname{mean}_t \bigl(\Delta_t D^{(\ell)}_{(2,3)}\bigr)^2.
$$

The keypoint indices correspond to the hip-tail and ear pairs; the larger factor on the ear pair compensates for its naturally small inter-ear distance.

**Motion smoothness loss.** With per-part acceleration weights $\alpha_i$ (the nose is down-weighted by 0.25, all others by 1),

$$
\mathcal{L}_\text{motion}^{(\ell)} \;=\; \operatorname{mean}_{t,i}\,\alpha_i^2\,\bigl\lVert\Delta_t^2\,\mathbf{x}^{(\ell)}_{t,i}/s_b\bigr\rVert_2^2.
$$

The total loss sums the three terms across layers with user-specified mixing coefficients $\lambda_\bullet$,

$$
\mathcal{L} \;=\; \sum_{\ell=1}^{5} \Bigl[\,\lambda_\text{huber}\,\mathcal{L}_\text{huber}^{(\ell)} + \lambda_\text{skel}\,\mathcal{L}_\text{skel}^{(\ell)} + \lambda_\text{motion}\,\mathcal{L}_\text{motion}^{(\ell)}\,\Bigr].
$$

---

## 6. Equivariance and invariance properties

Let $R \in O(2)$ be any 2-D rotation or reflection and $\mathbf{b} \in \mathbb{R}^2$ any translation. Denote the rigid transform $g(\mathbf{x}) = R\mathbf{x} + \mathbf{b}$, and let $g\cdot\mathbf{X}$ apply $g$ frame-wise to every keypoint. Then, by construction,

$$
\text{Conv}_\ell(\mathbf{H}, g\cdot\mathbf{X}) = (\mathbf{H}', g\cdot\mathbf{X}'), \qquad \text{MP}_\ell(\mathbf{H}, g\cdot\mathbf{X}, \mathbf{E}^{\text{time}}) = (\mathbf{H}', g\cdot\mathbf{X}'),
$$

i.e., frame embeddings $\mathbf{H}'$ are invariant to $g$ and corrected coordinates $\mathbf{X}'$ are $g$-equivariant. Invariance of embeddings follows because every scalar feature entering an MLP — pairwise distances $\tilde d$, $\mathbf{q}^{\text{recv}}$, $\mathbf{q}^{\text{send}}$, $\mathbf{q}^{\text{between}}$, and the frame embedding itself — is unchanged by $g$. Equivariance of coordinate updates follows because updates are weighted sums of difference vectors $\boldsymbol{\delta}$ and, for any $R\in O(2)$ and $\mathbf{b}\in\mathbb{R}^2$,

$$
(R\mathbf{x}_{t,i}+\mathbf{b}) - (R\mathbf{x}_{t+\tau,j}+\mathbf{b}) \;=\; R\,\boldsymbol{\delta}_{t,i,(j,\tau)},
$$

so $\Delta\mathbf{x}^{(g)} = R\,\Delta\mathbf{x}$, and the residual update $\mathbf{x} + \Delta\mathbf{x}$ commutes with $g$.

Additionally, because every distance is normalized by a per-window length scale $s_t$ or $\bar s$, the network is *approximately* scale-invariant at the representation level. This removes dependence on camera zoom and overall animal size while preserving the linear structure of the coordinate updates.

---

## 7. Summary

PointCorrectionNet is a compact geometric deep-learning model that enforces body-skeletal consistency on noisy image-based keypoint predictions. Its three architectural commitments — (i) representing frames by *learned features of pairwise distances* rather than raw coordinates, (ii) alternating *local temporal* convolution with *global temporal* message passing gated by a learned time embedding, and (iii) writing every coordinate update as a weighted sum of pairwise *difference vectors* — make the network manifestly translation-, rotation-, and reflection-equivariant, and approximately scale-invariant. Together with deep supervision at all five intermediate outputs and a composite Huber + skeletal + motion loss, this yields stable, artifact-free trajectories that serve as the input to all downstream micro-motif and module analyses in this manuscript.
