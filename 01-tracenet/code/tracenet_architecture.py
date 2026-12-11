# tracenet_architecture.py -- the TRACE-net network (PointCorrectionNet) and its loss.
#
# Copied from ../original_code/pointnet_architecture.py (the code used for the paper; "PointNet" was
# TRACE-net's working name).
# Changes:
#  - PointCorrectionNet passes the number of keypoints to its message-passing layers (the original left
#    them at 14, so other keypoint counts failed);
#  - layer_loss takes the keypoint-specific pairs and weights as arguments (from tracenet_settings.py);
#  - MessagePassingFrames.diffs_and_dists scales distances per clip instead of by one mean over the
#    whole batch, so results no longer depend on what else is in the batch. With one clip per call
#    (as in inference) the output is identical to the original; training batches (16 clips) differ.
# With 14 keypoints the parameters (and so saved weights) are the same as the original's.
#
# Inputs: xy (batch, frames, keypoints, 2) in pixels, input_mask (batch, frames, keypoints) 1 = valid.
# Outputs: a list of 5 corrected tracks, one per stage; each 3x3 "PointConv" stage loses one frame
# at each end, so the last output has 6 fewer frames than the input.

import torch
import torch.nn as nn
import numpy as np

# This module embeds a 1D time input using sinusoids of different frequencies.
# The frequency and phase of each sinusoid is learnable (probably doesn't need to be).
# The input M is the number of frequencies, the embedding with have dimension 2M (sine and cosine).
# init_max is largest value of t that you expect the network to encounter
class FourierEmbedding(nn.Module):
    def __init__(self, M, max_frames):
        super().__init__()
        
        init_log_wavelen = torch.arange(M) / (M-1) * np.log(max_frames)
        self.log_wavelen = nn.Parameter(init_log_wavelen)
        self.phase = nn.Parameter(torch.rand(M) - 0.5)  # learnable φ_k
        # parameterize frequencies in log space, so we can exponentiate to get all positive.
        # A uniform arangement will be exponentially spaced,
        # which can be good it init_max is much larger than M
        # self.log_freq = nn.Parameter(torch.arange(M) / M * init_max)    # learnable w_k
        # self.phase = nn.Parameter(torch.rand(M) - 0.5)  # learnable φ_k
        # self.max_frames = M

    def forward(self, dt):
        
        wavelen = torch.exp(self.log_wavelen)
        x = dt.unsqueeze(-1) * (torch.pi / wavelen)
        x = x + self.phase
        return torch.cat([x.cos(), x.sin()], dim=-1)  # (B,N,N,2M)


class MessagePassingFrames(nn.Module):
    def __init__(
      self,
      frame_emb_dim, proj_dim=256, mix_dim=768, mlp_middle_dim=1024, fourier_emb_dim=32, npoints=14
    ):
        super().__init__()
        
        self.relu = nn.LeakyReLU(0.01)
        
        self.proj_dim = proj_dim
        self.mix_dim = mix_dim
        
        self.sender_proj = nn.Linear(frame_emb_dim, proj_dim)
        self.receiver_proj = nn.Linear(frame_emb_dim, proj_dim)
        
        
        concat_dim = proj_dim*2 + npoints * (npoints-1) + npoints*npoints
        self.mix_lin = nn.Linear(concat_dim, mix_dim)
        
        self.gamma_lin = nn.Linear(fourier_emb_dim, mix_dim)
        self.beta_lin = nn.Linear(fourier_emb_dim, mix_dim)
        
        self.message_MLP = nn.Sequential(
          nn.Linear(mix_dim, mlp_middle_dim),
          nn.LeakyReLU(0.01),
          nn.Linear(mlp_middle_dim, frame_emb_dim + npoints*npoints*2)
        )
        
        self.attn_lin = nn.Linear(mix_dim, 1)

    
    def diffs_and_dists(self, xy):
        
        # Pairwise difference vectors and distances.
        # We keep the (nframes x npoints) shape instead of flattening it
        bsize, nframes, npoints = xy.shape[:3]
        diffs = xy[:,:,:,None,None] - xy[:,None,None,:,:]
        dists = diffs.norm(dim=-1)
        internal_dists = dists[:, range(nframes), :, range(nframes)]   # (frames, batch, points, points)
        # Scale-free distances: divide by each clip's mean within-frame distance.
        # (Changed from the original, which divided by one mean over the whole batch, so a clip's
        # result depended on the other clips in its batch. With one clip per call the two are identical.)
        scale = internal_dists.mean(dim=(0, 2, 3))                       # one value per clip
        dists = dists / scale[:, None, None, None, None]
        
        return diffs, dists


    def forward(self, frame_emb, xy, time_emb):
        
        
        bsize, nframes, npoints, _ = xy.shape
        diffs, dists = self.diffs_and_dists(xy)
        
        frame_dim = frame_emb.shape[-1]
        proj_dim = self.proj_dim
        receiver_emb = self.receiver_proj(frame_emb)
        sender_emb = self.sender_proj(frame_emb)
        
        # receiver varies along the first axis
        receiver_emb = receiver_emb.unsqueeze(2).expand((bsize, nframes, nframes, proj_dim))
        sender_emb = sender_emb.unsqueeze(1).expand((bsize, nframes, nframes, proj_dim))
        
        internal_dists = dists[:,range(nframes), :, range(nframes)].permute((1,0,2,3))
        internal_dists_receiver = internal_dists.unsqueeze(2).expand((bsize, nframes, nframes, npoints, npoints))
        internal_dists_sender = internal_dists.unsqueeze(1).expand((bsize, nframes, nframes, npoints, npoints))
        
        rows, cols = torch.triu_indices(npoints, npoints, offset=1)
        internal_dists_receiver = internal_dists_receiver[...,rows,cols]
        internal_dists_sender = internal_dists_sender[...,rows,cols]
        
        between_dists = dists.permute((0,1,3,2,4)).reshape((bsize, nframes, nframes, npoints*npoints))
        
        concat = torch.concatenate([
          receiver_emb, sender_emb, 
          internal_dists_receiver, internal_dists_sender, between_dists
        ], dim=-1)
        
        mixed = self.mix_lin(concat)
        
        
        gamma, beta = self.gamma_lin(time_emb), self.beta_lin(time_emb)
        
        gated_mlp_input = (1 + gamma) * mixed + beta

        
        message = self.message_MLP(gated_mlp_input)
        
        message_invar = message[...,:frame_dim]
        message_w = message[...,frame_dim:]
        message_w = message_w.reshape((bsize, nframes, nframes, npoints, npoints*2)).permute((0,1,3,2,4))
        
        
        internal_diffs_receiver = diffs[:,range(nframes), :, range(nframes)].permute((1,0,2,3,4))
        internal_diffs_receiver = internal_diffs_receiver.unsqueeze(3).expand((bsize, nframes, npoints, nframes, npoints, 2))
        diffs_receiver_sender = torch.concatenate([internal_diffs_receiver, diffs], dim=-2)
        
        
        weighted_diffs = message_w[...,None] * diffs_receiver_sender # torch.Size([1, 22, 14, 22, 28, 2])
        aggregated_vector_messages = torch.mean(weighted_diffs, dim=(-2,-3))
        
        a = self.attn_lin(gated_mlp_input)
        a = torch.softmax(a, dim=2)
        
        aggregated_invar_massages = torch.mean(message_invar * a, dim=-2)


        new_emb = frame_emb + aggregated_invar_massages
        new_xy = xy + aggregated_vector_messages
        
        return new_emb, new_xy

      
class PointConv(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, wsize=3, npoints=14, median_norm=False):
        super().__init__()
        
        self.wsize = wsize
        
        self.relu = nn.LeakyReLU(0.01)
        
        patch_dim = npoints*npoints*3
        
        mlp_output_dim = output_dim + patch_dim if output_dim is not None else patch_dim
        self.MLP = nn.Sequential(
          nn.Linear(input_dim*3 + patch_dim, hidden_dim),
          nn.LeakyReLU(0.01),
          nn.Linear(hidden_dim, mlp_output_dim)
        )
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.median_norm = median_norm
        
    
    def measure_diff_dist_patches(self, xy, wsize=3):
        
        bsize, nframes, npoints = xy.shape[:3]
        halfw = wsize//2
        tnew = nframes - halfw*2
        
        windows = xy.unfold(1, wsize, 1)
        centers = windows[...,1]
        windows = windows.permute((0,1,4,2,3)).reshape(bsize,tnew, npoints*wsize, 2)
        
        diffs = centers.unsqueeze(3) - windows.unsqueeze(2)
        dists = diffs.norm(dim=-1)
        
        if self.median_norm:
            frame_scales = torch.median(dists.flatten(-2), dim=-1)[0]
        else:
            frame_scales = torch.mean(dists.flatten(-2), dim=-1)

        dists = dists / frame_scales[...,None,None]
        dists = dists.reshape((bsize, tnew, npoints * npoints * wsize))
        
        # plt.clf()
        # plt.gca().set_aspect('equal')
        # plot_mouse_lines(num(xy[0,0]), linecol='black')
        # plt.show()

        return diffs, dists

        
    
    def forward(self, frame_emb, xy, time_emb):
        
        
        #dist_patches, diff_patches = self.extract_diff_dist_patches(dists, diffs, self.wsize)
        diff_patches, dist_patches = self.measure_diff_dist_patches(xy, self.wsize)
        
        bsize, nframes, npoints = diff_patches.shape[:3]
        input_dim = self.input_dim
        output_dim = self.output_dim
        
        emb_windows = frame_emb.unfold(1,self.wsize,1)
        emb_windows = emb_windows.reshape((bsize, nframes, input_dim * self.wsize))
        mlp_input = torch.concatenate([emb_windows, dist_patches], dim=-1)
        
        messages = self.MLP(mlp_input)
        if output_dim is not None:
            new_emb = messages[...,:output_dim]
            w = messages[...,output_dim:]
        else:
            w = messages
        
        w = w.reshape((bsize, nframes, npoints, npoints*self.wsize, 1))
        
        weighted_diffs = diff_patches * w
        vector_messages = torch.mean(weighted_diffs, dim=3)
        
        halfw = self.wsize//2
        new_xy = xy[:, halfw:-halfw] + vector_messages
        time_emb = time_emb[:,halfw:-halfw, halfw:-halfw]
        

        # If we are outputting a new embedding
        if output_dim is not None:
            if input_dim == output_dim:
                new_emb = frame_emb[:,halfw:-halfw] + new_emb
            
            return new_emb, new_xy, time_emb
        
        # Otherwise only return new coordinates
        return new_xy, time_emb



class PointCorrectionNet(nn.Module):
    def __init__(self, frame_emb_dim = 512, mlp_middle_dim = 512, mix_dim=512, max_frames=32, npoints=14):
        super().__init__()
        
        self.relu = nn.LeakyReLU(0.01)
        
        self.time_fourier_emb = FourierEmbedding(max_frames//2, max_frames)

        self.conv1 = PointConv(npoints, frame_emb_dim, mlp_middle_dim, 3, npoints, median_norm=True)
        
        self.MP1 = MessagePassingFrames(
          frame_emb_dim = frame_emb_dim,
          proj_dim = frame_emb_dim // 2,
          mix_dim = mix_dim, 
          mlp_middle_dim = mlp_middle_dim,
          fourier_emb_dim = max_frames,
          npoints = npoints   # (new: the original left this at its default of 14)
        )
        
        self.conv2 = PointConv(frame_emb_dim, frame_emb_dim, mlp_middle_dim, 3, npoints)
        
        self.MP2 = MessagePassingFrames(
          frame_emb_dim = frame_emb_dim,
          proj_dim = frame_emb_dim // 2,
          mix_dim = mix_dim, 
          mlp_middle_dim = mlp_middle_dim,
          fourier_emb_dim = max_frames,
          npoints = npoints   # (new: the original left this at its default of 14)
        )
        
        self.conv3 = PointConv(frame_emb_dim, None, mlp_middle_dim, 3, npoints)
        
    def normalize_embeddings(self, frame_emb):
        
        std, mean = torch.std_mean(frame_emb, dim=-1, keepdims=True)
        return (frame_emb - mean) / std

      
    def forward(self, xy, input_mask):
        
        # xy, xy_target, input_mask, output_mask = make_batch(train_data_list, bsize=1, nframes=24)
        # xy_old = xy.clone()

        bsize, nframes, npoints, _ = xy.shape
        
        # Pairwise time differences
        t = torch.arange(nframes, device=xy.device)
        delta_t = t[None] - t[:,None]
        # Embed the time with learnable fourier features
        time_emb = self.time_fourier_emb(delta_t)
        time_emb = time_emb.unsqueeze(0).expand((bsize, *time_emb.shape))
        
        # Initially, the embedding for each frame is just the valid/missing
        frame_emb, xy1, time_emb = self.conv1(input_mask, xy, time_emb)
        frame_emb = self.normalize_embeddings(frame_emb)

        frame_emb, xy2 = self.MP1(frame_emb, xy1, time_emb)
        frame_emb = self.normalize_embeddings(frame_emb)
        
        frame_emb, xy3, time_emb = self.conv2(frame_emb, xy2, time_emb)
        frame_emb = self.normalize_embeddings(frame_emb)

        frame_emb, xy4 = self.MP2(frame_emb, xy3, time_emb)
        frame_emb = self.normalize_embeddings(frame_emb)
        
        xy5, time_emb = self.conv3(frame_emb, xy4, time_emb)
        
        
        return [xy1, xy2, xy3, xy4, xy5]
        
        # i=i+1
        # plt.clf()
        # im = num(time_emb[0,:,0,:,0,i])
        # plt.imshow(im)
        # plt.show()


def layer_loss(xy_true, xy_pred, target_mask, part_weights, scales, rigid_pair_groups, accel_weights, huber_px=25):
    """
    Loss for one layer's output. Three terms, returned separately:
      main_loss:          Huber distance to the target points (quadratic up to huber_px video pixels,
                          then linear), weighted per keypoint (part_weights), only where targets exist
      smooth_dist_loss:   for groups of nearly rigid pairs, the squared frame-to-frame change of their
                          distances, weighted per group
      smooth_motion_loss: squared acceleration of every point, weighted per keypoint (accel_weights)
    All distances are divided by each example's body size (scales), so the loss is scale-free.

    part_weights:      tensor (1, 1, keypoints)
    rigid_pair_groups: list of (list of (i, j) index pairs, weight)
    accel_weights:     tensor (keypoints,)
    Adapted from the lab's original, which wrote the pairs (ears; hips and tail to tail base; tail
    segments) and weights (nose 0.25 in acceleration) as indices; they now come from
    tracenet_settings.py. The unused dist_weights argument was dropped. Same values give the same loss.
    """
    
    # scales is shaped (bsize,1,1)
    dists = torch.linalg.norm(xy_true - xy_pred, dim=-1) / scales
    
    # Huber loss is linear after a threshold tau (huber_px video pixels)
    tau = huber_px / scales
    huber = torch.where(
      dists <= tau,
      0.5 * dists**2,
      tau * (dists - 0.5 * tau)
    )
    
    main_loss = torch.mean(huber * target_mask * part_weights)
    
    # Distances between nearly rigid pairs of points shouldn't change too quickly
    smooth_dist_loss = 0
    for pairs, weight in rigid_pair_groups:
        pair_dists = torch.stack([torch.linalg.norm(xy_pred[:,:,a] - xy_pred[:,:,b], dim=-1) / scales[:,0]
                                  for a, b in pairs], dim=-1)
        dist_diff = torch.diff(pair_dists, dim=1)
        smooth_dist_loss = smooth_dist_loss + weight * torch.mean(dist_diff**2)
    
    # Points shouldn't jitter
    accel_weights = accel_weights.to(xy_pred.device)[None,None,:,None]
    accel = torch.diff(torch.diff(xy_pred, dim=1), dim=1) / scales[...,None] * accel_weights
    
    smooth_motion_loss = torch.mean(accel**2)
    
    return [main_loss, smooth_dist_loss, smooth_motion_loss]
