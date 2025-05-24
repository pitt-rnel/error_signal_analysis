# -*- coding: utf-8 -*-
"""
Created on Tue Feb 25 16:18:11 2025

@author: CAG329
"""

# Plot all trials for a representative set for each participant

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from tqdm import tqdm
# %matplotlib qt

# Parameters ##################################################################

file_names_CRS02b = [
    'CRS02_2155_3_data.mat',
 ]

file_names_CRS07 = [
    'CRS07_204H_3_data.mat',
 ]

file_names_CRS08 = [
    'CRS08_73H_3_data.mat',
 ]

file_names_BCI03 = [
    'BCI03_235_7_data.mat',
 ]

# Plot initialization #########################################################

import matplotlib
font = {
        'size'   : 12}
matplotlib.rc('font', **font)
fig, axs = plt.subplots(1,4,sharex=True,sharey=True, figsize=(12,3))
    
colors = ['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown','tab:pink','tab:grey']

# Data reading ################################################################

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
    
    ax = axs.reshape(-1)[file_names_idx]
        
    for file_name in tqdm(file_names):
        
        if "BCI03" in  file_name:
            dir_path = pathlib.Path(os.getcwd(),"Data_Chicago",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            kin = mat["kin"]
            targ_pos = mat["targ_pos"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
        else:
            dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            kin = mat["kin"]
            targ_pos = mat["targ_pos"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
            
        idx= np.where(phase==3)[0]
        kin = kin[idx,:]
        targ_pos = targ_pos[idx,:]
            
        tgt_list = [[0.0,0.2],[0.14,0.14],[0.2,0.0],[-0.14,0.14],
                    [-0.2,0.0],[-0.14,-0.14],[0.0,-0.2],[0.14,-0.14]]

        for idx_tgt in range(8):
            idx = np.where((np.all(targ_pos == tgt_list[idx_tgt],axis=1)))[0]
            
            ax.plot(kin[idx,0],kin[idx,1],c=colors[idx_tgt])
            
    ax.scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k",zorder=10)

    for x,y in zip(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1):
        circle2 = plt.Circle((x, y), [0.03,0.02,0.03,0.02][file_names_idx], color='k', fill=False,zorder=10)
        ax.add_patch(circle2)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[['right', 'top','left','bottom']].set_visible(False)
    ax.set_title(["C2","P2","P3","P4"][file_names_idx])

fig.tight_layout()
plt.savefig("mean_trajectories.png",dpi=300)