# keypoint_architecture.py -- copied from ../../original_code/keypoint/ (the code used for the paper).
# One change: KeypointMultiframeModel takes n_keypoints (default 14, as before) for the
# number of output maps. With 14, the model and its saved weights are identical to the original.
# The network halves the image 3 times, so the input side must be a multiple of 8
# (see crop_settings.py). In time, 19 input frames give 3 output frames (frames are lost
# at the edges of the time convolutions). The commented-out block at the end of this
# file is an older copy kept from the original; it is not used.



import torch
import torch.nn as nn
import torch.nn.functional as F

class VideoGaussianDownsample(nn.Module):
    """
    Applies spatiotemporal Gaussian smoothing followed by downsampling
    to a video tensor via depthwise 3D convolution.

    Args:
        ksize (int): Spatial kernel size (must be odd).
        sigma (float): Standard deviation of the spatial Gaussian.
        temporal_depth (int): Number of frames in the temporal kernel.
        stride (tuple of ints): Stride for (T, H, W) dimensions.
        pad (tuple of ints): Padding for (T, H, W) dimensions.
    """
    def __init__(
        self,
        ksize: int = 5,
        sigma: float = 1.0,
        temporal_depth: int = 3,
        stride: tuple[int, int, int] = (2, 2, 2),
        pad: tuple[int, int, int] = (1, 2, 2),
    ) -> None:
        super().__init__()
        # Save parameters for use in forward()
        self.ksize = ksize
        self.sigma = sigma
        self.temporal_depth = temporal_depth
        self.stride = stride
        self.pad = pad

        # --- Build spatial Gaussian kernel (1D) ---
        half = ksize // 2
        coords = torch.arange(-half, half + 1, dtype=torch.float32)
        gaussian_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        
        # --- Temporal averaging kernel (uniform) ---
        temporal_kernel = torch.ones(temporal_depth, dtype=torch.float32)
        
        # --- Combine to spatiotemporal kernel (T × H × W) ---
        # Three-way "outer product" of one temporal and two 1D spatial kernels
        kernel_3d = temporal_kernel[:,None,None] * gaussian_1d[None,:,None] * gaussian_1d[None,None,:]

        # Normalize so that the sum over all T×H×W = 1
        kernel_3d /= kernel_3d.sum()

        # Register as a buffer (not a parameter) so it's saved/moved with the module
        # Buffer shape: [1, 1, T, H, W] → ready for depthwise convolution
        self.register_buffer('kernel', kernel_3d.unsqueeze(0).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): Input video of shape [B, C, T, H, W].

        Returns:
            Tensor: Smoothed and downsampled video.
        """
        # batch, channels, time, height, width
        b, c, t, h, w = x.shape

        # Expand kernel across channels for depthwise conv:
        # weight shape becomes [C, 1, T, H, W]
        weight = self.kernel.expand(c, -1, -1, -1, -1)

        # Depthwise 3D convolution: each input channel is convolved
        # with its own kernel (groups=c)
        out = F.conv3d(
            x,
            weight,
            stride=self.stride,
            padding=self.pad,
            groups=c
        )

        return out

class ChannelBias(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1, 1))  # BCTHW

    def forward(self, x):
        return x + self.bias

class ConvEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, k_sizes=[(3,3,3), (1,3,3)], use_1x1=True, alpha=0.01):
        super().__init__()
        
        pads = [(0, w//2, h//2) for (t,w,h) in k_sizes]
        
        self.conv1 = nn.Conv3d(in_channels, out_channels, k_sizes[0], padding=pads[0], padding_mode='replicate')
        self.conv2 = nn.Conv3d(out_channels, out_channels, k_sizes[1], padding=pads[1], padding_mode='replicate')
        if use_1x1:
          self.conv0 = nn.Conv3d(in_channels, out_channels, (1,1,1))
        
        self.relu1 = nn.LeakyReLU(alpha)
        self.relu2 = nn.LeakyReLU(alpha)
        
        self.use_1x1 = use_1x1
        self.lost_t = sum([t//2 for (t,w,h) in k_sizes])

    def forward(self, x):
        
        y = self.relu1(self.conv1(x))
        y = self.conv2(y)
        
        t = self.lost_t
        x0 = x[:,:,t:-t]
        if self.use_1x1:
          x0 = self.conv0(x0)
          
        return self.relu2(x0 + y)

class ConvDecoderBlock(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, out_channels, ksize=(1,3,3), alpha=0.01):
        super().__init__()
        
        t, w, h = ksize
        pad = (0, w//2, h//2)
        
        self.conv = nn.Conv3d(encoder_channels + decoder_channels, out_channels, ksize, padding=pad, padding_mode='replicate')
        self.relu = nn.LeakyReLU(alpha)

    def forward(self, encoder_x, decoder_x):
        
        lost_t = (encoder_x.shape[2] - decoder_x.shape[2]) // 2
        
        y = torch.concatenate([encoder_x[:,:,lost_t:-lost_t], decoder_x], dim=1)
        y = self.relu(self.conv(y))
        
        return y

class ConvMiddleBlock(nn.Module):
    def __init__(self, dim, middle_dim, k_sizes=[(3,3,3), (1,3,3)], alpha=0.01):
        super().__init__()
        
        pads = [(0, w//2, h//2) for (t,w,h) in k_sizes]
        
        self.conv1 = nn.Conv3d(dim, middle_dim, k_sizes[0], padding=pads[0], padding_mode='replicate')
        self.conv2 = nn.Conv3d(middle_dim, dim, k_sizes[1], padding=pads[1], padding_mode='replicate')
        
        self.relu1 = nn.LeakyReLU(alpha)
        self.relu2 = nn.LeakyReLU(alpha)
        
        self.lost_t = sum([t//2 for (t,w,h) in k_sizes])

    def forward(self, x):
        
        y = self.relu1(self.conv1(x))
        y = self.conv2(y)
        
        t = self.lost_t
        x0 = x[:,:,t:-t] if t > 0 else x
          
        return self.relu2(x0 + y)


class KeypointMultiframeModel(nn.Module):
    def __init__(self, nch=[24, 32, 64, 160], final_nch=[96, 96, 96], leaky_alpha=0.01, n_keypoints=14):
        # n_keypoints (new): one output map per keypoint; pass skeleton.N_KEYPOINTS
        super().__init__()
       
        self.downsample_space_only = VideoGaussianDownsample(ksize=5, sigma=1.0, temporal_depth=1, stride=(1,2,2), pad=(0,2,2))
        self.downsample_all = VideoGaussianDownsample(ksize=5, sigma=1.0, temporal_depth=3, stride=(2,2,2), pad=(0,2,2))
        
        self.relu = nn.LeakyReLU(leaky_alpha)

        
        self.conv1 = nn.Conv3d(1, nch[0], (1,3,3), padding=(0,1,1), bias=False)
        self.relu1 = nn.Sequential(
          ChannelBias(nch[0]),
          nn.LeakyReLU(negative_slope=leaky_alpha)
        )
        self.conv2 = nn.Conv3d(nch[0], nch[0], (1,3,3), padding=(0,1,1))
        
        
        self.encoder1 = ConvEncoderBlock(nch[0], nch[1], alpha=leaky_alpha)
        self.encoder2 = ConvEncoderBlock(nch[1], nch[2], alpha=leaky_alpha)
        self.encoder3 = ConvEncoderBlock(nch[2], nch[3], alpha=leaky_alpha)
        
        middle_dim=224
        self.middle1 = ConvMiddleBlock(nch[3], middle_dim, [(3,3,3), (3,3,3)], alpha=leaky_alpha)
        self.middle2 = ConvMiddleBlock(nch[3], middle_dim, [(3,3,3), (1,3,3)], alpha=leaky_alpha)
        self.middle3 = ConvMiddleBlock(nch[3], middle_dim, [(3,3,3), (1,3,3)], alpha=leaky_alpha)
        self.middle4 = ConvMiddleBlock(nch[3], middle_dim, [(3,3,3), (1,3,3)], alpha=leaky_alpha)
        
        self.decoder2 = ConvDecoderBlock(nch[2], nch[3], final_nch[0], alpha=leaky_alpha)
        self.decoder1 = ConvDecoderBlock(nch[1], final_nch[0], final_nch[1], alpha=leaky_alpha)
        self.decoder0 = ConvDecoderBlock(nch[0], final_nch[1], final_nch[2], alpha=leaky_alpha)
        
        self.final_conv = nn.Conv3d(final_nch[2], n_keypoints, (1,1,1))
    
    def upsample(self, x):
        b, c, t, w, h = x.shape
        xr = torch.reshape(x, (b, c*t, w, h))
        xup = F.interpolate(xr, scale_factor=2.0, mode='bilinear', align_corners=False)
        return torch.reshape(xup, (b, c, t, w*2, h*2))

    def forward(self, x):
        
        e0 = self.conv1(x)
        std, mean = torch.std_mean(e0, dim=(2,3,4), keepdims=True)
        e0 = (e0 - mean) / std
        e0 = self.relu1(e0)
        e0 = self.relu(self.conv2(e0))
        e0_down = self.downsample_space_only(e0)
        
        e1 = self.encoder1(e0_down)
        e1_down = self.downsample_space_only(e1)
        e2 = self.encoder2(e1_down)
        e2_down = self.downsample_space_only(e2)
        e3 = self.encoder3(e2_down)
        
        m1 = self.middle1(e3)
        m2 = self.middle2(m1)
        m3 = self.middle3(m2)
        m4 = self.middle4(m3)
        
        d2up = self.upsample(m4)
        d2 = self.decoder2(e2, d2up)
        d1up = self.upsample(d2)
        d1 = self.decoder1(e1, d1up)
        d0up = self.upsample(d1)
        d0 = self.decoder0(e0, d0up)
        
        # plt.clf()
        # ch = np.random.choice(d2.shape[1], 3)
        # im = num(d2[0,ch,0]).transpose((1,2,0))
        # print(im.max())
        # im = (im - im.min()) / (im.max() - im.min())
        # plt.imshow(im)
        # plt.show()
        # 
        # plt.clf()
        # plt.imshow(num(x[0,0,10]), cmap='gray')
        # plt.show()
        
        d = self.final_conv(d0)
        d = self.relu(d)
        
        flip = -d + 1
        output = -torch.maximum(0.01 * flip, flip) + 1
        
        return output

#self = KeypointMultiframeModel()
#x, y, c, w = dataset.make_random_batch(bsize)


def multiframe_MSE(y, yhat, frame_weights):
    
    squares = (y - yhat)**2
    map_weight = y * 10 + 1
    frame_losses = torch.mean(squares * map_weight, dim=(1,3,4))
    loss = torch.mean(frame_losses * frame_weights)
    
    return loss

def coords_from_maps_topk(y_pred, wsize=15, k_guesses=3):
    """
    Computes sub-pixel predictions based on local weighted averages and top-k peaks.

    Args:
        y_pred: Tensor of predicted confidence maps, shape (batch_size, 14, 384, 512).
        wsize: Window size for local weighted average calculation.
        k_guesses: Number of top local peaks to consider.

    Returns:
        x_preds: Tensor of x-coordinates for top k guesses, shape (batch_size, 14, k_guesses).
        y_preds: Tensor of y-coordinates for top k guesses, shape (batch_size, 14, k_guesses).
        confs: Tensor of confidence values for top k guesses, shape (batch_size, 14, k_guesses).
    """

    batch_size, num_parts, height, width = y_pred.shape
    halfw = wsize // 2

    # Flatten the spatial dimensions for ease of top-k selection
    y_pred_flat = y_pred.view(batch_size, num_parts, -1)  # Shape: (batch_size, num_parts, height * width)

    # Find the top 200 values and their indices (oversampling for local peak filtering)
    top_vals, top_indices = torch.topk(y_pred_flat, k=200, dim=2)  # Shape: (batch_size, num_parts, 200)
    
    
    # Precompute neighbor offsets in flattened space
    neighbor_offsets = []
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            neighbor_offsets.append(dy * width + dx)
    
    # Calculate neighbor indices
    neighbor_offsets = torch.tensor(neighbor_offsets).to(y_pred.device)  # Shape: (8,)
    neighbor_indices = top_indices[..., None] + neighbor_offsets  # Shape: (batch_size, num_parts, 200, 8)
    
    # Remember which indices are oob to set their values to zero
    neighbor_indices = neighbor_indices.view(batch_size, num_parts, -1)
    oob = torch.logical_or(neighbor_indices < 0, neighbor_indices >= y_pred_flat.shape[2]-1)
    
    # Gather neighbor values
    neighbor_indices = torch.clamp(neighbor_indices, min=0, max=y_pred_flat.shape[2]-1)
    neighbor_values = torch.gather(y_pred_flat, 2, neighbor_indices)
    neighbor_values[oob] = 0
    neighbor_values = neighbor_values.view(batch_size, num_parts, 200, 8)
    
    # Compare pixels to neighbors to determine if a pixel is a local max
    neighbor_maxes, _ = torch.max(neighbor_values, dim=3)
    is_local_max = top_vals >= neighbor_maxes  # Shape: (batch_size, num_parts, 200)
    
    # Mask valid local maxima and select top-k valid peaks
    valid_top_vals = torch.where(is_local_max, top_vals, torch.tensor(float('-inf'), device=y_pred.device))
    valid_top_vals, valid_indices = torch.topk(valid_top_vals, k=k_guesses, dim=2)  # Shape: (batch_size, num_parts, k_guesses)
    
    # Apply valid indices to retrieve final coordinates
    top_indices = torch.gather(top_indices, 2, valid_indices)
    top_cols = top_indices % width
    top_rows = top_indices // width

    # Clamp the coordinates to ensure valid window bounds
    top_cols = torch.clamp(top_cols, min=halfw, max=width - halfw - 1)
    top_rows = torch.clamp(top_rows, min=halfw, max=height - halfw - 1)
    
    top_cols_cpu = top_cols.cpu().numpy()
    top_rows_cpu = top_rows.cpu().numpy()

    # Create coordinate grids for window calculations
    xwindow = torch.arange(-halfw, halfw + 1, device=y_pred.device).float() - 0.5
    ywindow = torch.arange(-halfw, halfw + 1, device=y_pred.device).float() - 0.5
    x_square, y_square = torch.meshgrid(xwindow, ywindow, indexing='xy')

    # Expand grids to match the batch and part dimensions
    x_squares = x_square[None, None, :, :]
    y_squares = y_square[None, None, :, :]

    # Collect local windows for all peaks
    windows = torch.zeros((batch_size, num_parts, k_guesses, wsize, wsize), device=y_pred.device)
    for ex in range(batch_size):
        for p in range(num_parts):
            for k in range(k_guesses):
                x, y = top_cols_cpu[ex, p, k], top_rows_cpu[ex, p, k]
                x_start, x_end = x - halfw, x + halfw + 1
                y_start, y_end = y - halfw, y + halfw + 1
                windows[ex, p, k] = y_pred[ex, p, y_start:y_end, x_start:x_end]
    
    # Clamp and normalize all windows in one operation
    windows = torch.clamp(windows, min=0, max=1)
    window_sums = windows.sum(dim=(-2, -1), keepdim=True)  # Sum over the last two dimensions
    windows = windows / (window_sums + (window_sums == 0).float())  # Avoid division by zero

    # Compute weighted averages for all peaks
    x_preds = torch.sum(windows * (x_squares + top_cols[:, :, :, None, None]), dim=(-2, -1))
    y_preds = torch.sum(windows * (y_squares + top_rows[:, :, :, None, None]), dim=(-2, -1))
    
    xy = torch.stack([x_preds, y_preds], dim=3)

    return xy, valid_top_vals
















# class Conv3dPartial(nn.Module):
#     def __init__(in_channels, out_channels, kernel_size, padding, bias):
#         super().__init__()
#         self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding, bias=bias)
#         
#         mask_kernel = torch.ones((in_channels, out_channels, *kernel_size))
#         
#         self.register_buffer('kernel', kernel_3d.unsqueeze(0).unsqueeze(0))
#     
# 
# 
# class VideoGaussianDownsample(nn.Module):
#     """
#     Applies spatiotemporal Gaussian smoothing followed by downsampling
#     to a video tensor via depthwise 3D convolution.
# 
#     Args:
#         ksize (int): Spatial kernel size (must be odd).
#         sigma (float): Standard deviation of the spatial Gaussian.
#         temporal_depth (int): Number of frames in the temporal kernel.
#         stride (tuple of ints): Stride for (T, H, W) dimensions.
#         pad (tuple of ints): Padding for (T, H, W) dimensions.
#     """
#     def __init__(
#         self,
#         ksize: int = 5,
#         sigma: float = 1.0,
#         temporal_depth: int = 3,
#         stride: tuple[int, int, int] = (2, 2, 2),
#         pad: tuple[int, int, int] = (1, 2, 2),
#     ) -> None:
#         super().__init__()
#         # Save parameters for use in forward()
#         self.ksize = ksize
#         self.sigma = sigma
#         self.temporal_depth = temporal_depth
#         self.stride = stride
#         self.pad = pad
# 
#         # --- Build spatial Gaussian kernel (1D) ---
#         half = ksize // 2
#         coords = torch.arange(-half, half + 1, dtype=torch.float32)
#         gaussian_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
#         
#         # --- Temporal averaging kernel (uniform) ---
#         temporal_kernel = torch.ones(temporal_depth, dtype=torch.float32)
#         
#         # --- Combine to spatiotemporal kernel (T × H × W) ---
#         # Three-way "outer product" of one temporal and two 1D spatial kernels
#         kernel_3d = temporal_kernel[:,None,None] * gaussian_1d[None,:,None] * gaussian_1d[None,None,:]
# 
#         # Normalize so that the sum over all T×H×W = 1
#         kernel_3d /= kernel_3d.sum()
# 
#         # Register as a buffer (not a parameter) so it's saved/moved with the module
#         # Buffer shape: [1, 1, T, H, W] → ready for depthwise convolution
#         self.register_buffer('kernel', kernel_3d.unsqueeze(0).unsqueeze(0))
# 
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             x (Tensor): Input video of shape [B, C, T, H, W].
# 
#         Returns:
#             Tensor: Smoothed and downsampled video.
#         """
#         # batch, channels, time, height, width
#         b, c, t, h, w = x.shape
# 
#         # Expand kernel across channels for depthwise conv:
#         # weight shape becomes [C, 1, T, H, W]
#         weight = self.kernel.expand(c, -1, -1, -1, -1)
# 
#         # Depthwise 3D convolution: each input channel is convolved
#         # with its own kernel (groups=c)
#         out = F.conv3d(
#             x,
#             weight,
#             stride=self.stride,
#             padding=self.pad,
#             groups=c
#         )
# 
#         return out
# 
# class ChannelBias(nn.Module):
#     def __init__(self, num_channels):
#         super().__init__()
#         self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1, 1))  # BCTHW
# 
#     def forward(self, x):
#         return x + self.bias
# 
# class ConvEncoderBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, k_sizes=[(3,3,3), (1,3,3)], use_1x1=True, alpha=0.01):
#         super().__init__()
#         
#         pads = [(0, w//2, h//2) for (t,w,h) in k_sizes]
#         
#         self.conv1 = nn.Conv3d(in_channels, out_channels, k_sizes[0], padding=pads[0])
#         self.conv2 = nn.Conv3d(out_channels, out_channels, k_sizes[1], padding=pads[1])
#         if use_1x1:
#           self.conv0 = nn.Conv3d(in_channels, out_channels, (1,1,1))
#         
#         self.relu1 = nn.LeakyReLU(alpha)
#         self.relu2 = nn.LeakyReLU(alpha)
#         
#         self.use_1x1 = use_1x1
#         self.lost_t = sum([t//2 for (t,w,h) in k_sizes])
# 
#     def forward(self, x):
#         
#         y = self.relu1(self.conv1(x))
#         y = self.conv2(y)
#         
#         t = self.lost_t
#         x0 = x[:,:,t:-t]
#         if self.use_1x1:
#           x0 = self.conv0(x0)
#           
#         return self.relu2(x0 + y)
# 
# class ConvDecoderBlock(nn.Module):
#     def __init__(self, encoder_channels, decoder_channels, out_channels, ksize=(1,3,3), alpha=0.01):
#         super().__init__()
#         
#         t, w, h = ksize
#         pad = (0, w//2, h//2)
#         
#         self.conv = nn.Conv3d(encoder_channels + decoder_channels, out_channels, ksize, padding=pad)
#         self.relu = nn.LeakyReLU(alpha)
# 
#     def forward(self, encoder_x, decoder_x):
#         
#         lost_t = (encoder_x.shape[2] - decoder_x.shape[2]) // 2
#         
#         y = torch.concatenate([encoder_x[:,:,lost_t:-lost_t], decoder_x], dim=1)
#         y = self.relu(self.conv(y))
#         
#         return y
# 
# class ConvMiddleBlock(nn.Module):
#     def __init__(self, dim, middle_dim, k_sizes=[(3,3,3), (1,3,3)], alpha=0.01):
#         super().__init__()
#         
#         pads = [(0, w//2, h//2) for (t,w,h) in k_sizes]
#         
#         self.conv1 = nn.Conv3d(dim, middle_dim, k_sizes[0], padding=pads[0])
#         self.conv2 = nn.Conv3d(middle_dim, dim, k_sizes[1], padding=pads[1])
#         
#         self.relu1 = nn.LeakyReLU(alpha)
#         self.relu2 = nn.LeakyReLU(alpha)
#         
#         self.lost_t = sum([t//2 for (t,w,h) in k_sizes])
# 
#     def forward(self, x):
#         
#         y = self.relu1(self.conv1(x))
#         y = self.conv2(y)
#         
#         t = self.lost_t
#         x0 = x[:,:,t:-t] if t > 0 else x
#           
#         return self.relu2(x0 + y)
# 
# 
# class KeypointMultiframeModel(nn.Module):
#     def __init__(self, nch=[24, 32, 64, 160], final_nch=[96, 96, 96], leaky_alpha=0.01):
#         super().__init__()
#        
#         self.downsample_space_only = VideoGaussianDownsample(ksize=5, sigma=1.0, temporal_depth=1, stride=(1,2,2), pad=(0,2,2))
#         self.downsample_all = VideoGaussianDownsample(ksize=5, sigma=1.0, temporal_depth=3, stride=(2,2,2), pad=(0,2,2))
#         
#         self.relu = nn.LeakyReLU(leaky_alpha)
# 
#         
#         self.conv1 = nn.Conv3d(1, nch[0], (1,3,3), padding=(0,1,1), bias=False)
#         self.relu1 = nn.Sequential(
#           ChannelBias(nch[0]),
#           nn.LeakyReLU(negative_slope=leaky_alpha)
#         )
#         self.conv2 = nn.Conv3d(nch[0], nch[0], (1,3,3), padding=(0,1,1))
#         
#         
#         self.encoder1 = ConvEncoderBlock(nch[0], nch[1], alpha=leaky_alpha)
#         self.encoder2 = ConvEncoderBlock(nch[1], nch[2], alpha=leaky_alpha)
#         self.encoder3 = ConvEncoderBlock(nch[2], nch[3], alpha=leaky_alpha)
#         
#         middle_dim=224
#         self.middle1 = ConvMiddleBlock(nch[3], middle_dim, [(3,3,3), (3,3,3)], alpha=leaky_alpha)
#         self.middle2 = ConvMiddleBlock(nch[3], middle_dim, [(3,3,3), (1,3,3)], alpha=leaky_alpha)
#         self.middle3 = ConvMiddleBlock(nch[3], middle_dim, [(3,3,3), (1,3,3)], alpha=leaky_alpha)
#         self.middle4 = ConvMiddleBlock(nch[3], middle_dim, [(3,3,3), (1,3,3)], alpha=leaky_alpha)
#         
#         self.decoder2 = ConvDecoderBlock(nch[2], nch[3], final_nch[0], alpha=leaky_alpha)
#         self.decoder1 = ConvDecoderBlock(nch[1], final_nch[0], final_nch[1], alpha=leaky_alpha)
#         self.decoder0 = ConvDecoderBlock(nch[0], final_nch[1], final_nch[2], alpha=leaky_alpha)
#         
#         self.final_conv = nn.Conv3d(final_nch[2], 14, (1,1,1))
#     
#     def upsample(self, x):
#         b, c, t, w, h = x.shape
#         xr = torch.reshape(x, (b, c*t, w, h))
#         xup = F.interpolate(xr, scale_factor=2.0, mode='bilinear', align_corners=False)
#         return torch.reshape(xup, (b, c, t, w*2, h*2))
# 
#     def forward(self, x):
#         
#         e0 = self.conv1(x)
#         std, mean = torch.std_mean(e0, dim=(2,3,4), keepdims=True)
#         e0 = (e0 - mean) / std
#         e0 = self.relu1(e0)
#         e0 = self.relu(self.conv2(e0))
#         e0_down = self.downsample_space_only(e0)
#         
#         e1 = self.encoder1(e0_down)
#         e1_down = self.downsample_space_only(e1)
#         e2 = self.encoder2(e1_down)
#         e2_down = self.downsample_space_only(e2)
#         e3 = self.encoder3(e2_down)
#         
#         m1 = self.middle1(e3)
#         m2 = self.middle2(m1)
#         m3 = self.middle3(m2)
#         m4 = self.middle4(m3)
#         
#         d2up = self.upsample(m4)
#         d2 = self.decoder2(e2, d2up)
#         d1up = self.upsample(d2)
#         d1 = self.decoder1(e1, d1up)
#         d0up = self.upsample(d1)
#         d0 = self.decoder0(e0, d0up)
#         
#         plt.clf()
#         ch = np.random.choice(d2.shape[1], 3)
#         im = num(d2[0,ch,0]).transpose((1,2,0))
#         print(im.max())
#         im = (im - im.min()) / (im.max() - im.min())
#         plt.imshow(im)
#         plt.show()
# 
#         # plt.clf()
#         # plt.imshow(num(x[0,0,9]), cmap='gray')
#         # plt.show()
#         
#         d = self.final_conv(d0)
#         d = self.relu(d)
#         
#         flip = -d + 1
#         output = -torch.maximum(0.01 * flip, flip) + 1
#         
#         return output
# 
# self = KeypointMultiframeModel()
# 
# x, y, c, w = dataset.make_random_batch(bsize)
# #x = torch.ones(x.shape)
# 
# 
# yhat = self(x)


