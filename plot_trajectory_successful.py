# -*- coding: utf-8 -*-
"""
Created on Mon Jun 17 08:56:48 2024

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

fig, axs = plt.subplots(1,4,sharey=True,sharex=True,figsize=(10,3))

import matplotlib
font = {'family' : 'normal',
        'size'   : 12}
matplotlib.rc('font', **font)

file_names = [
    'CRS02_2155_3_data.mat',
    'CRS02_2155_4_data.mat',
 ]

# Data reading ################################################################

for file_name_idx,file_name in enumerate(file_names):
    
    dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
    mat = scipy.io.loadmat(dir_path.__str__())
    kin = mat["kin"]
    targ_pos = mat["targ_pos"]
    phase = mat["phase"][0]
    phase_name = mat["phase_name"][0]
            
    # Successful reach and center #########################################
    
    phase_change_idx = np.where(np.diff(phase) != 0)[0]
    idx_reach_start = []
    idx_reach_end = []
    idx_center_start = []
    idx_center_end = []
    for i_,i in enumerate(phase_change_idx):
        if phase_name[phase[i+1]-1][0] == 'Reach':
            idx_reach_start.append(phase_change_idx[i_])
            idx_reach_end.append(phase_change_idx[i_+1])
    for i_,i in enumerate(phase_change_idx[:-1]):
        if phase_name[phase[i+1]-1][0] == 'Center':
            idx_center_start.append(phase_change_idx[i_])
            idx_center_end.append(phase_change_idx[i_+1])
            
    tt = 8*0
            
    idx = np.where(phase==3)[0]
    if file_name_idx == 0:
        axs[0].plot(kin[idx_reach_start[tt]:idx_center_end[tt+7],0],kin[idx_reach_start[tt]:idx_center_end[tt+7],1])
    elif file_name_idx == 1:
        axs[1].plot(kin[idx_reach_start[tt]:idx_center_end[tt+7],0],kin[idx_reach_start[tt]:idx_center_end[tt+7],1],c='tab:orange')    
           
axs[0].scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k")
axs[1].scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k") 

# Parameters ##################################################################

file_names = [
        'CRS08_107L_7_data.mat',
        'CRS08_107L_8_data.mat',
 ]

# Data reading ################################################################

for file_name_idx,file_name in enumerate(file_names):
    
    dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
    mat = scipy.io.loadmat(dir_path.__str__())
    kin = mat["kin"]
    targ_pos = mat["targ_pos"]
    phase = mat["phase"][0]
    phase_name = mat["phase_name"][0]
    
    # Successful reach and center #########################################
    
    phase_change_idx = np.where(np.diff(phase) != 0)[0]
    idx_reach_start = []
    idx_reach_end = []
    idx_center_start = []
    idx_center_end = []
    for i_,i in enumerate(phase_change_idx):
        if phase_name[phase[i+1]-1][0] == 'Reach':
            idx_reach_start.append(phase_change_idx[i_])
            idx_reach_end.append(phase_change_idx[i_+1])
    for i_,i in enumerate(phase_change_idx[:-1]):
        if phase_name[phase[i+1]-1][0] == 'Center':
            idx_center_start.append(phase_change_idx[i_])
            idx_center_end.append(phase_change_idx[i_+1])
            
    tt = 8*0
            
    idx = np.where(phase==3)[0]
    if file_name_idx == 0:
        axs[2].plot(kin[idx_reach_start[tt]:idx_center_end[tt+7],0],kin[idx_reach_start[tt]:idx_center_end[tt+7],1],
                    label = "Mod. OFF")
    elif file_name_idx == 1:
        axs[3].plot(kin[idx_reach_start[tt]:idx_center_end[tt+7],0],kin[idx_reach_start[tt]:idx_center_end[tt+7],1],c='tab:orange',
                    label = "Mod. ON")    
   
axs[2].scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k")
axs[3].scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k")

axs[0].spines[['right', 'top','left','bottom']].set_visible(False)
axs[1].spines[['right', 'top','left','bottom']].set_visible(False)
axs[2].spines[['right', 'top','left','bottom']].set_visible(False)
axs[3].spines[['right', 'top','left','bottom']].set_visible(False)

for ax in axs:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal', adjustable='box')  

plt.figtext(0.31, 0.79, 'Participant P2', ha='center', va='center')
plt.figtext(0.72, 0.79, 'Participant P4', ha='center', va='center')

lines_labels = [ax.get_legend_handles_labels() for ax in fig.axes]
lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
fig.legend(lines, labels, loc=(0.8,0.75))

for ax in axs:
    for x,y in zip(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1):
        circle2 = plt.Circle((x, y), 0.03, color='k', fill=False)
        ax.add_patch(circle2)
        
plt.savefig('plot_trajectory_successful.png', dpi=300)

