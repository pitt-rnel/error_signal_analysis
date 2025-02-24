# -*- coding: utf-8 -*-
"""
Created on Mon Jan  6 13:42:16 2025

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
# %matplotlib qt

import matplotlib
font = {'family' : 'normal',
        'size'   : 12}
matplotlib.rc('font', **font)

# Parameters ##################################################################

file_names = [ 
        'CRS02_2010_16_data.mat',
              ]

d = 10
f = 0.05
alpha = 0.25

# Data reading ############################################################

file_name = file_names[0]
dir_path = pathlib.Path(os.getcwd(),"data",file_name)
mat = scipy.io.loadmat(dir_path.__str__())
kin = mat["kin"]
targ_pos = mat["targ_pos"]
phase = mat["phase"][0]
phase_name = mat["phase_name"][0]

# Distance computation ####################################################
    
distance = np.zeros((kin.shape[0],2))
for i in range(kin.shape[0]):
    distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)

# Epochs definition #######################################################

idx_error   = np.where(np.logical_and(np.diff(abs_distance)>0,np.diff(abs_distance)<0.1))[0]
idx_error = [i for i in idx_error if phase_name[phase[i]-1][0]=='Reach']

idx_correct = np.where(np.diff(abs_distance)<=0)[0]
idx_correct = [i for i in idx_correct if phase_name[phase[i]-1][0]=='Reach']
        
# Identification of phase changes #############################################

phase_change_idx = np.where(np.diff(phase) != 0)[0]

# Plots #######################################################################

tmin = round(3228.49)
tmax = round(3340.49)
fig,axs=plt.subplots(figsize=(6.4,2.5))
t = [i/50 for i in range(len(abs_distance))] 

# idx_switch_green = [i for i in range(len(idx_correct)-1) if np.diff(idx_correct)[i] > 1]
# for i in range(len(idx_switch_green)-1):
#     if i == 0:
#         axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha,label='Ground-truth error increase')
#     else:
#         axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha)    
# axs.axvspan(idx_correct[idx_switch_green[-1]+1], idx_correct[-1], color='green', alpha=0.2)
        
# idx_switch_red = [i for i in range(len(idx_error)-1) if np.diff(idx_error)[i] > 1]
# idx_switch_red.insert(0,0)
# for i in range(len(idx_switch_red)-1):
#     if i == 0:
#         axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha,label='Ground-truth error increase')
#     else:
#         axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha)
# axs.axvspan(idx_error[idx_switch_red[-1]+1], idx_error[-1], color='red', alpha=0.2)

axs.axvspan(0, 3284.5, color='green', alpha=0.2)
axs.axvspan(3284.5, 3312.5, color='red', alpha=0.2)
axs.axvspan(3312.5, 5000, color='green', alpha=0.2)

axs.plot(abs_distance,linewidth=2)

for i in range(len(abs_distance)):
    if i%7 == 0 :
        axs.scatter(i-2,abs_distance[i-2],c='tab:blue',marker='o',s=50)
    # if i%28 == 0 :
    #     axs.axvline(x=i+8.27,c='k',linestyle='--')
        
axs.annotate('Error detected \nGain damping', xy=(3312.5, 0.13), xytext=(3312.5, 0.16),
            arrowprops=dict(facecolor='black', shrink=0.05),
            bbox = dict(boxstyle="round", fc="0.8"))
# axs.annotate('Error \n detected', xy=(65.67*50, 0.11), xytext=(65.67*50, 0.14),
#             arrowprops=dict(facecolor='orange', shrink=0.05),
#             bbox = dict(boxstyle="round", fc="0.8"))

axs.set_xlim([tmin, tmax])
axs.set_ylim([0.05, 0.21])
plt.axis('off')
plt.title(r'$d=0$ ms')
fig.tight_layout()
plt.savefig('example_traj3.png',dpi=300)

# Plots #######################################################################

tmin = round(3228.49)
tmax = round(3340.49)
fig,axs=plt.subplots(figsize=(6.4,2.5))
t = [i/50 for i in range(len(abs_distance))] 

# idx_switch_green = [i for i in range(len(idx_correct)-1) if np.diff(idx_correct)[i] > 1]
# for i in range(len(idx_switch_green)-1):
#     if i == 0:
#         axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha,label='Ground-truth error increase')
#     else:
#         axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha)    
# axs.axvspan(idx_correct[idx_switch_green[-1]+1], idx_correct[-1], color='green', alpha=0.2)
        
# idx_switch_red = [i for i in range(len(idx_error)-1) if np.diff(idx_error)[i] > 1]
# idx_switch_red.insert(0,0)
# for i in range(len(idx_switch_red)-1):
#     if i == 0:
#         axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha,label='Ground-truth error increase')
#     else:
#         axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha)
# axs.axvspan(idx_error[idx_switch_red[-1]+1], idx_error[-1], color='red', alpha=0.2)

axs.axvspan(0, 3284.5-28, color='green', alpha=0.2)
axs.axvspan(3284.5-28, 3284.5, color='yellow', alpha=0.2)
axs.axvspan(3284.5, 3312.5, color='red', alpha=0.2)
axs.axvspan(3312.5, 5000, color='green', alpha=0.2)

axs.plot(abs_distance,linewidth=2)

for i in range(len(abs_distance)):
    if i%7 == 0 :
        axs.scatter(i-2,abs_distance[i-2],c='tab:blue',marker='o',s=50)
    # if i%28 == 0 :
    #     axs.axvline(x=i+8.27,c='k',linestyle='--')
        
# axs.annotate('Error \n detected', xy=(66.22*50, 0.13), xytext=(66.22*50, 0.16),
#             arrowprops=dict(facecolor='black', shrink=0.05),
#             bbox = dict(boxstyle="round", fc="0.8"))
axs.annotate('Error detected \nGain damping', xy=(3284.5, 0.11), xytext=(3284.5, 0.14),
            arrowprops=dict(facecolor='orange', shrink=0.05),
            bbox = dict(boxstyle="round", fc="0.8"))

axs.set_xlim([tmin, tmax])
axs.set_ylim([0.05, 0.21])
plt.axis('off')
plt.title(r'$d=$'+str(4*20)+' ms')
fig.tight_layout()
plt.savefig('example_traj4.png',dpi=300)