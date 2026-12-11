# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, (3,3), padding='same')
        self.conv2 = nn.Conv2d(out_channels, out_channels, (3,3), padding='same')
    
    def forward(self, x):
        
        h = self.conv1(x)
        h = torch.relu(h)
        h = self.conv2(h)
        h = torch.relu(h)
        
        return h


class SimpleConvModel(nn.Module):
    def __init__(self, nparts, filters = 16, rate = 2, nblocks = 4):
        super().__init__()
        
        
        
        self.first_conv = nn.Sequential(
          nn.Conv2d(1, filters, (3,3), padding='same'),
          nn.ReLU()
        )
        
        self.penult_conv = nn.Sequential(
          nn.Conv2d(filters * 2, filters, (3,3), padding='same'),
          nn.ReLU()
        )
        
        self.final_conv = nn.Conv2d(filters, nparts, (1,1), padding='same')
        
        self.maxpool = nn.MaxPool2d((3,3), stride=(2,2), padding=1)
        
        channel_counts = [int(filters * rate**i) for i in range(nblocks)]
        
        self.encoder_blocks = nn.ModuleList()
        for i in range(1, nblocks):
            in_channels = channel_counts[i-1]
            out_channels = channel_counts[i]
            block = ConvBlock(in_channels, out_channels)
            self.encoder_blocks.append(block)

        # Middle block
        middle_channels = int(out_channels * rate)
        self.middle = nn.Sequential(
          nn.Conv2d(channel_counts[-1], middle_channels, (3,3), padding='same'),
          nn.ReLU(),
          nn.Conv2d(middle_channels, channel_counts[-1], (3,3), padding='same'),
          nn.ReLU()
        )
        
        self.decoder_blocks = nn.ModuleList()
        for i in range(1, nblocks):
            in_channels = channel_counts[-i]
            out_channels = channel_counts[-(i+1)]
            block = ConvBlock(in_channels, out_channels)
            self.decoder_blocks.append(block)
    
    def forward(self, x):
        
        enc_first = self.first_conv(x)
        x = self.maxpool(enc_first)
        
        encoder_maps = []
        for block in self.encoder_blocks:
            
            h = block(x)
            encoder_maps += [h]
            x = self.maxpool(h)
        
        x = self.middle(x)
        
        for i, block in enumerate(self.decoder_blocks):
            
            enc_match = encoder_maps[-(i+1)]
            upsamp = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = upsamp + enc_match
            x = block(x)
        
        # Last skip connection between highest res maps
        upsamp = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = torch.concatenate([enc_first, upsamp], dim=1)
        x = self.penult_conv(x)
        
        
        x = self.final_conv(x)
        
        # Leaky clamp
        x = torch.maximum(x * 0.01, x)
        flip = -x + 1
        output = -torch.maximum(flip * 0.01, flip) + 1
        
        return output
            
        #self.upsample = F.interpolate(xr, scale_factor=2.0, mode='bilinear', align_corners=False)

# conv = SimpleConvModel(14)
# 
# x = torch.normal(0,1, (1, 1, 128,128))
# 
# y = conv(x)
