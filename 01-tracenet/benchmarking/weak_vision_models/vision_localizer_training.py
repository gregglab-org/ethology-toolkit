# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import time
import gc
import matplotlib.pyplot as plt
import importlib
import sys
import os
from collections import defaultdict

sys.path.append('C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/pointnet/metrics_and_demos/small_comparison_models/')


from dataset import (
  MouseMultiFrameDataset as MouseData,
  partition_dataset
)
from architecture import SimpleConvModel
from mouse_data_utils import (
  blur, count_parameters, num, plot_mouse_lines, plot,
  coords_from_maps_topk, single_frame_MSE
)

torch.set_float32_matmul_precision('high')
device='cuda'


label_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/new_labeled_dataset/'
data = MouseData(
  label_base_folder,
  final_img_size=128,
  nframes_input=1,
  nframes_output=1,
  crop_type='localizer'
)

train_count = 5000
train_prop = train_count / len(data)
val_prop = 5000 / len(data)
proportions = [train_prop, val_prop, 1 - (train_prop + val_prop)]

train_dataset, val_dataset, test_dataset = partition_dataset(
  data, 
  proportions=proportions,
  augment=(True, False, False),
  seed=train_count
)


localizer_model = SimpleConvModel(
  nparts=1, filters = 16, rate = 1.5, nblocks = 4
).to(device)

optimizer = torch.optim.Adam(localizer_model.parameters(), lr=0.0001)


bsize=4

x, y, c = data.make_batch(bsize)
x = x.to(device)
y = y.to(device)

localizer_model = torch.jit.trace(localizer_model, x)

# cy, conf = coords_from_maps_topk(y, wsize=3, k_guesses=14)
# cy = num(cy[0,0])
# pltx = num(x[0,0])
# plt.clf()
# plt.imshow(pltx, cmap='gray')
# plt.scatter(cy[:,0], cy[:,1])
# plt.show()

def plot_losses(losses, val_losses, val_intervals):
    
    start = 0 if len(losses) < 5000 else 2000
    plotx = np.array(range(len(losses)))[start:]
    plotloss = np.array(losses[start:])
    plotloss = np.log(plotloss)
    plotloss = blur(plotloss, window=150)
    
    plt.clf()
    plt.plot(plotx, plotloss)
    
    val_sub = [i for i, t in enumerate(val_intervals) if t > start]
    
    if len(val_sub) > 0:
        plotloss = np.array(val_losses)[val_sub]
        plotloss = np.log(plotloss)
        plotx = np.array(val_intervals)[val_sub]
        plt.scatter(plotx, plotloss, color='orange', s=0.2)
        plt.plot(plotx, plotloss, color='orange')
    
    plt.show()

    

model_save_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/pointnet/metrics_and_demos/small_comparison_models/saved_models/'
localizer_name = f'localizer_{len(train_dataset)}.pt'
localizer_path = os.path.join(model_save_folder, localizer_name)


train_loader = DataLoader(train_dataset, batch_size=bsize, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=bsize, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True)
#test_loader = DataLoader(test_dataset, batch_size=bsize, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True)

losses = []
val_losses = []
val_intervals = []
total_steps = 0


for epoch in range(100):
    
    for k in range(1):
        train_iter = iter(train_loader)
        
        tic = time.time()
        #iters = 300
        #w = torch.ones((bsize,), device=device, dtype=torch.float32)
        optimizer.zero_grad()
        for batch_idx in range(len(train_iter)):
            
            x, y, coords = train_iter._next_data()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            coords = coords.to(device, non_blocking=True)
            
            if np.random.uniform() < 0.75:
                noise = torch.normal(0, 0.02, x.shape, device=device)
                x = x + noise
                
            # plt.clf()
            # im = num(x[0,0])
            # im = np.clip(im*1.5, 0, 1)
            # plt.imshow(im, cmap='gray')
            # plt.show()
    
            yhat = localizer_model(x)
            
            
            loss = single_frame_MSE(y, yhat)
            loss.backward()
    
            if (batch_idx + 1) % 2 == 0:
                optimizer.step()
                optimizer.zero_grad()
                
                losses += [num(loss)]
                total_steps = total_steps + 1
                
            if (batch_idx + 1) % 10 == 0:
    
                pred_coords, conf = coords_from_maps_topk(yhat, wsize=3, k_guesses=14)
                pred_coords[conf < 0.5] = torch.nan
                conf[torch.isinf(conf)] = torch.nan
                
                true_com = torch.nanmean(coords, dim=1)
                pred_com = torch.nanmean(pred_coords[:,0], dim=1)
                
                dist = torch.mean(torch.linalg.norm(true_com - pred_com, dim=-1))
                mean_conf = torch.nanmean(conf)
    
                
                print(
                  f'[epoch {epoch}, batch {batch_idx}]: loss: {loss:.5f}, ' +
                  f'dist: {dist:.1f}, conf: {mean_conf:.2f}'
                )
                
                
                # b=-1
                # 
                # 
                # b=b+1
                # plt.clf()
                # plt.imshow(num(x[b,0]), cmap='gray')
                # xy = num(pred_coords[b,0])
                # pconf = num(conf[b,0])
                # xy[pconf < 0.2] = np.nan
                # comx,comy = num(pred_com[b])
                # plt.scatter(xy[:,0], xy[:,1], color='red', s=0.4)
                # plt.scatter(comx, comy, color='red')
                # plt.show()
    
            
            if (batch_idx + 1) % 100 == 0:
                
                plot_losses(losses, val_losses, val_intervals)
    
        
        
        toc = time.time() 
        t = (toc - tic) / len(train_iter) * 1000
        print(f'{t:.1f} ms')
    
    
    total_val_loss = 0
    val_iter = iter(val_loader)
    for batch_idx in range(len(val_iter)):
        
        x, y, coords = val_iter._next_data()
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        coords = coords.to(device, non_blocking=True)
        
        with torch.no_grad():
            yhat = localizer_model(x)
            loss = single_frame_MSE(y, yhat)
        
        total_val_loss += loss
        
        if (batch_idx + 1) % 100 == 0:
            print(batch_idx)
    
    avg_val_loss = num(total_val_loss / len(val_iter))
    
    # Check if we are overfitting
    if len(val_losses) > 0:
        if avg_val_loss / min(val_losses) > 1.05:
            print('done fitting')
            break
    
    # If not, save the model and continue training
    val_losses += [avg_val_loss]
    val_intervals += [total_steps]
    
    # Plot train losses
    plot_losses(losses, val_losses, val_intervals)

    
    torch.cuda.empty_cache()
    gc.collect()
    
    
    
    checkpt = {
      'model_state_dict': localizer_model.state_dict(),
      'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpt, localizer_path)
    
    

train_iter._shutdown_workers()
val_iter._shutdown_workers()
    
