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

sys.path.append("C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/vision_model/")

import keypoint.keypoint_dataset as Data
from keypoint.keypoint_architecture import KeypointMultiframeModel, coords_from_maps_topk, multiframe_MSE
from utils import blur, count_parameters, num, plot_mouse_lines, plot

torch.set_float32_matmul_precision('high')
device='cuda'

label_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/new_labeled_dataset/'
dataset = Data.MouseMultiframeKeypointDataset(
  label_base_folder, nframes_input=19, nframes_output=3, augment=True
)


# for i,key in enumerate(dataset.label_keys):
#     landmarks = dataset.landmark_labels[key[:3]]
#     center, radius = get_arena_circle(landmarks)
#     xy = dataset.keypoint_labels[key]['coords']
#     too_far = np.linalg.norm(xy - center, axis=1) > radius * 1.1
#     if too_far.any():
#         print(key)




keypoint_model = KeypointMultiframeModel().to(device)
optimizer = torch.optim.Adam(keypoint_model.parameters(), lr=0.0001)
#losses = []

bsize=2

x, y, c, w = dataset.make_batch(bsize)
x = x.to(device)
y = y.to(device)
w = w.to(device)

keypoint_model = torch.jit.trace(keypoint_model, x)


train_loader = DataLoader(dataset, batch_size=bsize, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True)

current_save_path = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/' + 
  'vision_model/saved_models/keypoint_current.pt'
)
checkpt_save_path = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/' +
  'vision_model/saved_models/keypoint.pt'
)

checkpt = torch.load(checkpt_save_path)

keypoint_model.load_state_dict(checkpt['model_state_dict'])
optimizer.load_state_dict(checkpt['optimizer_state_dict'])




for epoch in range(5):
    
    train_iter = iter(train_loader)
    
    tic = time.time()
    #iters = 300
    optimizer.zero_grad()
    for batch_idx in range(len(train_iter)):
        
        x, y, coords, w = train_iter._next_data()
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        coords, w = coords.to(device, non_blocking=True), w.to(device, non_blocking=True)
        
        if np.random.uniform() < 0.75:
            noise = torch.normal(0, 0.02, x.shape, device=device)
            x = x + noise
            
        # plt.clf()
        # im = num(x[2,0,10])
        # im = np.clip(im*1.5, 0, 1)
        # plt.imshow(im, cmap='gray')
        # plt.show()

        yhat = keypoint_model(x)
        
        
        loss = multiframe_MSE(y, yhat, w)
        loss.backward()
    
        if (batch_idx + 1) % 2 == 0:
            optimizer.step()
            optimizer.zero_grad()
            
            losses += [num(loss)]
            
        if (batch_idx + 1) % 10 == 0:
            
            coords_list = []
            conf_list = []
            for i in range(coords.shape[1]):
                pred_coords, conf = coords_from_maps_topk(yhat[:,:,i], k_guesses=1)
                coords_list += [pred_coords[:,:,0]]
                conf_list += [conf[:,:,0]]
            
            pred_coords = torch.stack(coords_list, dim=1)
            pred_conf = torch.stack(conf_list, dim=1)
            
            # b=0
            # i=-1
            # 
            # i=i+1
            # plt.clf()
            # plt.imshow(num(x[b,0,i+9]), cmap='gray')
            # xy = num(pred_coords[b,i])
            # pconf = num(pred_conf[b,i])
            # xy[pconf < 0.2] = np.nan
            # plot_mouse_lines(xy, linecol='red', lw=0.3)
            # plt.show()
            # #
            # # dists[b,i]
            # plt.clf()
            # im = np.max(num(y[b,:,i]), axis=0)
            # plt.imshow(im, cmap='gray')
            # plt.show()
            
            present = ~torch.isnan(coords[...,0])
            true_conf = present.float()
            true_conf[~w.bool()] = torch.nan
            conf_err = torch.abs(true_conf - pred_conf)
            
            pos_err = num(conf_err[present])
            neg_err = num(conf_err[~present])
    
            pos_mean = np.nanmean(pos_err)
            pos_max = np.nanmax(pos_err)
            neg_mean = np.nanmean(neg_err) 
            neg_max = np.nanmax(neg_err) if len(neg_err) > 0 else np.nan
            
            dists = num(torch.linalg.norm(pred_coords - coords, dim=-1))
            avg_dist = np.nanmean(dists)
            max_dist = np.nanmax(dists)
            
            # if max_dist > 50:
            #   break
            
            
            
            print(
              f'[epoch {epoch}, batch {batch_idx}]: loss: {loss:.5f}, dist: ({avg_dist:.1f}, {max_dist:.1f}), ' + 
              f' pos err: ({pos_mean:.2f}, {pos_max:.2f}),  neg err: ({neg_mean:.2f}, {neg_max:.2f})'
            )
        
        if (batch_idx + 1) % 100 == 0:
            
            plotloss = np.array(losses[-100000:])
            plotloss = np.log(plotloss)
            plotloss = blur(plotloss, window=500)
            plot(plotloss)
            
            torch.cuda.empty_cache()
            gc.collect()
    
    
    toc = time.time() 
    t = (toc - tic) / len(train_iter) * 1000
    print(f'{t:.1f} ms')

    
    checkpt = {
      'model_state_dict': keypoint_model.state_dict(),
      'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpt, current_save_path)
    
    print(f'finished with epoch {epoch}')
    
    


train_iter._shutdown_workers()


checkpt = {
  'model_state_dict': keypoint_model.state_dict(),
  'optimizer_state_dict': optimizer.state_dict()
}
torch.save(checkpt, checkpt_save_path)


# checkpt = torch.load(checkpt_save_path)
# 
# keypoint_model.load_state_dict(checkpt['model_state_dict'])
# optimizer.load_state_dict(checkpt['optimizer_state_dict'])



import pickle as pkl
loss_file = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/' + 
  'torch/june_vision/vision_model/saved_models/losses.pkl'
)
with open(loss_file, 'wb') as f:
  pkl.dump(losses, f)

with open(loss_file, 'rb') as f:
  losses = pkl.load(f)
