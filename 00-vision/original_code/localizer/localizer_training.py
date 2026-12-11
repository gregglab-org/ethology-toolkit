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


import localizer.localizer_dataset as Data
from localizer.localizer_architecture import LocalizerMultiframeModel, coords_from_maps_topk, multiframe_MSE
from utils import blur, count_parameters, num, plot_mouse_lines, plot

torch.set_float32_matmul_precision('high')
device='cuda'

label_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/new_labeled_dataset/'
dataset = Data.MouseMultiframeLocalizerDataset(
  label_base_folder, nframes_input=3, nframes_output=1, augment=True
)

current_save_path = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/' + 
  'vision_model/saved_models/localizer_current.pt'
)
checkpt_save_path = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/' +
  'vision_model/saved_models/localizer.pt'
)


localizer_model = LocalizerMultiframeModel().to(device)
optimizer = torch.optim.Adam(localizer_model.parameters(), lr=0.0001)

checkpt = torch.load(checkpt_save_path)

localizer_model.load_state_dict(checkpt['model_state_dict'])
optimizer.load_state_dict(checkpt['optimizer_state_dict'])

#losses = []

bsize=3

x, y, c, w = dataset.make_random_batch(bsize)
x = x.to(device)
y = y.to(device)
w = w.to(device)

localizer_model = torch.jit.trace(localizer_model, x)

train_loader = DataLoader(dataset, batch_size=bsize, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True)





for epoch in range(10):
    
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
        # plt.imshow(num(x[0,0,10]), cmap='gray')
        # plt.show()
    
        yhat = localizer_model(x)
        
        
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
                pred_coords, conf = coords_from_maps_topk(yhat[:,:,i], wsize=3, k_guesses=14)
                coords_list += [pred_coords[:,0,:]]
                conf_list += [conf[:,0,:]]
            
            pred_coords = torch.stack(coords_list, dim=1)
            pred_conf = torch.stack(conf_list, dim=1)
            pred_coords[pred_conf < 0.5] = torch.nan
            pred_conf[pred_conf < -1] = torch.nan
            
            true_com = torch.nanmean(coords, dim=2)
            pred_com = torch.nanmean(pred_coords, dim=2)
            
            dist = torch.mean((torch.linalg.norm(true_com - pred_com, dim=2)))
            mean_conf = torch.nanmean(pred_conf)
            
            # b=-1
            # 
            # 
            # b=b+1
            # plt.clf()
            # plt.imshow(num(x[b,0,0]), cmap='gray')
            # xy = num(pred_coords[b,i])
            # pconf = num(pred_conf[b,i])
            # xy[pconf < 0.2] = np.nan
            # comx,comy = num(pred_com[b,0])
            # plt.scatter(xy[:,0], xy[:,1], color='red', s=0.4)
            # plt.scatter(comx, comy, color='red')
            # plt.show()


            
            print(
              f'[epoch {epoch}, batch {batch_idx}]: loss: {loss:.5f}, ' +
              f'dist: {dist:.1f}, conf: {mean_conf:.2f}'
            )
        
        if (batch_idx + 1) % 100 == 0:
            
            plotloss = np.array(losses[20000:])
            plotloss = np.log(plotloss)
            plotloss = blur(plotloss, window=500)
            plot(plotloss)
            
            torch.cuda.empty_cache()
            gc.collect()
    
    
    toc = time.time() 
    t = (toc - tic) / len(train_iter) * 1000
    print(f'{t:.1f} ms')

    
    checkpt = {
      'model_state_dict': localizer_model.state_dict(),
      'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpt, current_save_path)
    
    print(f'finished with epoch {epoch}')
    

train_iter._shutdown_workers()


checkpt = {
  'model_state_dict': localizer_model.state_dict(),
  'optimizer_state_dict': optimizer.state_dict()
}
torch.save(checkpt, checkpt_save_path)



import pickle as pkl
loss_file = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/' + 
  'torch/june_vision/vision_model/saved_models/loc_losses.pkl'
)
with open(loss_file, 'wb') as f:
  pkl.dump(losses, f)

with open(loss_file, 'rb') as f:
  losses = pkl.load(f)
