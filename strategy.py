# -*- coding: utf-8 -*-
"""
Created on Wed Nov  6 10:04:26 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
# %matplotlib qt

# Parameters ##################################################################

file_names_CRS02b_mod = [
    # 'CRS02_2150_4_data.mat',
    # 'CRS02_2153_11_data.mat',
    # 'CRS02_2155_4_data.mat',
    # 'CRS02_2155_6_data.mat',      
    # 'CRS02_2157_4_data.mat',      
    # 'CRS02_2157_10_data.mat',
    # 'CRS02_2158_7_data.mat',    
    'CRS02_2179_8_data.mat',
    'CRS02_2181_15_data.mat',
  ]

file_names_BCI03_mod = [
        'BCI03_229_4_data.mat',
        # 'BCI03_231_4_data.mat',
        'BCI03_231_9_data.mat',
        'BCI03_231_11_data.mat',
        'BCI03_233_5_data.mat',
        'BCI03_233_7_data.mat',
        'BCI03_233_14_data.mat', 
        'BCI03_233_16_data.mat', 
        'BCI03_235_8_data.mat',
        'BCI03_235_10_data.mat',
  ]

file_names_CRS08_mod = [
    'CRS08_73H_4_data.mat',
    # 'CRS08_73H_6_data.mat',
    'CRS08_76H_5_data.mat',
    'CRS08_76H_7_data.mat',
    'CRS08_76H_9_data.mat',
    'CRS08_104L_5_data.mat',
    'CRS08_104L_6_data.mat',
    'CRS08_107L_4_data.mat',
    'CRS08_107L_6_data.mat',
    'CRS08_107L_8_data.mat',
    'CRS08_107L_10_data.mat',
    'CRS08_107L_12_data.mat',
  ]



# Init ########################################################################

res_CRS02 = {}
res_BCI03 = {}
res_CRS08 = {}

values_prob = {}

# Data reading ################################################################

for idx_file_names, file_names in enumerate([file_names_CRS02b_mod,file_names_BCI03_mod,file_names_CRS08_mod]):

    phase_idx = 0
    values_prob[idx_file_names] = []
    
    for file_name_idx,file_name in enumerate(file_names):
        if "BCI03" in  file_name:
            dir_path = pathlib.Path(os.getcwd(),"Data_online_Chicago",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            prob_error = mat["prob_error"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
        else:
            dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            prob_error = mat["prob_error"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
            
        # Handles cases where gain was modified
        prob_error = prob_error/max(prob_error)
            
        # Successful reach and center #########################################
        
        phase_change_idx = np.where(np.diff(phase) != 0)[0]
        idx_reach_start = []
        idx_reach_end = []
        idx_center_start = []
        idx_center_end = []
        for i_,i in enumerate(phase_change_idx):
            if phase_name[phase[i+1]-1][0] == 'Reach' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Presentation2':
                idx_reach_start.append(phase_change_idx[i_])
                idx_reach_end.append(phase_change_idx[i_+1])
        for i_,i in enumerate(phase_change_idx[:-1]):
            if phase_name[phase[i+1]-1][0] == 'Center' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Presentation':
                idx_center_start.append(phase_change_idx[i_])
                idx_center_end.append(phase_change_idx[i_+1])
                
        # Error prob #####################################################
        
        for i in range(len(idx_reach_start)):
            d = prob_error[idx_reach_start[i]:idx_reach_end[i]]
            values_prob[idx_file_names].append(d)
            D = np.zeros(1000)
            for j in range(1000):
                D[j] = d[int(len(d)*j/1000)]
            
            if idx_file_names == 0:                
                res_CRS02[phase_idx] = D
            elif idx_file_names == 1:                
                res_BCI03[phase_idx] = D
            elif idx_file_names == 2:
                res_CRS08[phase_idx] = D
            
            phase_idx = phase_idx +1
            
        for i in range(len(idx_center_start)):
            d = prob_error[idx_center_start[i]:idx_center_end[i]]
            values_prob[idx_file_names].append(d)
            D = np.zeros(1000)
            for j in range(1000):
                D[j] = d[int(len(d)*j/1000)]
            
            if idx_file_names == 0:                
                res_CRS02[phase_idx] = D
            elif idx_file_names == 1:                
                res_BCI03[phase_idx] = D
            elif idx_file_names == 2:
                res_CRS08[phase_idx] = D
            
            phase_idx = phase_idx +1
                
# Results #####################################################################

fig, ax = plt.subplots(2,3,figsize=(10,6))
for ix in range(3):
    if ix == 1:                
        res = res_CRS02
    elif ix == 0:                
        res = res_BCI03
    elif ix == 2:
        res = res_CRS08
        
    matrix = np.zeros((len(res),1000))
    for i in range(len(res)):
        matrix[i,:] = res[i]
        
    timemax = np.zeros(matrix.shape[0])
    for i in range(matrix.shape[0]):
        timemax[i] = np.argmax(matrix[i,:])
        
    im = ax[0,ix].imshow(matrix[np.argsort(timemax),:], aspect='auto', vmin=0, vmax=1)
    cbar_ax = fig.add_axes([1, 0.561, 0.02, 0.37])
    fig.colorbar(im, cax=cbar_ax)
    
    ax[0,ix].set_xticks([0,999], labels=["Begin","End"])
    ax[1,ix].plot(np.arange(0,100,0.1),np.mean(matrix,axis=0))
    ax[1,ix].fill_between(np.arange(0,100,0.1),
            np.mean(matrix,axis=0) + np.std(matrix,axis=0)/np.sqrt(matrix.shape[0]),
            np.mean(matrix,axis=0) - np.std(matrix,axis=0)/np.sqrt(matrix.shape[0]),
            alpha = 0.5)
    ax[0,ix].title.set_text(["C2","P2","P4"][ix])
    ax[1,ix].set_ylim(0.05,0.45)

ax[1,0].set_ylabel("Error probability")
ax[1,1].set_xlabel("% of reach phase")
ax[0,0].set_ylabel("Trials")

fig.tight_layout()

plt.savefig("strategy.png",dpi=300, bbox_inches='tight', pad_inches=0)

