# -*- coding: utf-8 -*-
"""
Created on Wed Feb  7 09:33:07 2024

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

idx_pre_error = [i for i in idx_correct if bool(set(idx_error) & set(range(i,i+d+1)))]
idx_correct = [i for i in idx_correct if i not in idx_pre_error]
        
# Identification of phase changes #############################################

phase_change_idx = np.where(np.diff(phase) != 0)[0]

# Plots #######################################################################

tmin = round(64.65*50)
tmax = round(67.5*50)
fig,axs=plt.subplots(figsize=(6.4,3.5))
t = [i/50 for i in range(len(abs_distance))] 
axs.plot(abs_distance,linewidth=2)

for i in phase_change_idx:
    if phase[i] != 1:
        if i in range(tmin,tmax):
            axs.axvline(x=i,c='k',linestyle='--')
            if phase_name[phase[i+1]-1][0]!= "Presentation2":
                axs.text(i+1, 0.01, phase_name[phase[i+1]-1][0],rotation='vertical')

idx_switch_green = [i for i in range(len(idx_correct)-1) if np.diff(idx_correct)[i] > 1]
for i in range(len(idx_switch_green)-1):
    if i == 0:
        axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha,label='Ground-truth error increase')
    else:
        axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha)    
axs.axvspan(idx_correct[idx_switch_green[-1]+1], idx_correct[-1], color='green', alpha=0.2)
        
idx_switch_red = [i for i in range(len(idx_error)-1) if np.diff(idx_error)[i] > 1]
idx_switch_red.insert(0,0)
for i in range(len(idx_switch_red)-1):
    if i == 0:
        axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha,label='Ground-truth error increase')
    else:
        axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha)
axs.axvspan(idx_error[idx_switch_red[-1]+1], idx_error[-1], color='red', alpha=0.2)

idx_switch_yellow = [i for i in range(len(idx_pre_error)-1) if np.diff(idx_pre_error)[i] > 1]
idx_switch_yellow.insert(0,0)
for i in range(len(idx_switch_yellow)-1):
    if i == 0:
        axs.axvspan(idx_pre_error[idx_switch_yellow[i]+1], idx_pre_error[idx_switch_yellow[i+1]], color='yellow', alpha=alpha,label='Ground-truth error increase')
    else:
        axs.axvspan(idx_pre_error[idx_switch_yellow[i]+1], idx_pre_error[idx_switch_yellow[i+1]], color='yellow', alpha=alpha)
axs.axvspan(idx_pre_error[idx_switch_yellow[-1]+1], idx_pre_error[-1], color='yellow', alpha=0.2)

axs.set_xlabel("Time (s)")
axs.set_ylabel("Distance (m)")
axs.set_xlim([tmin, tmax])
axs.set_ylim([-0.007, 0.23])
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x/50 - 64.65))
axs.xaxis.set_major_formatter(ticks_x)
fig.tight_layout()
plt.savefig('example_traj2.png',dpi=300)

# Single trajectory ###########################################################

font = {'family' : 'normal',
        'size'   : 12}
matplotlib.rc('font', **font)

tmin = round(64.62*50)
tmax = round(67.54*50)
fig,axs=plt.subplots(figsize=(6,6))
idx_flags_red = np.intersect1d(np.array(range(tmin,tmax)),np.array(idx_error,dtype=int))
idx_flags_green = np.intersect1d(np.array(range(tmin,tmax)),np.array(idx_correct))
idx_flags_yellow = np.intersect1d(np.array(range(tmin,tmax)),np.array(idx_pre_error))
axs.scatter(-kin[tmin:tmax,1],kin[tmin:tmax,0],marker='.')
axs.scatter([-targ_pos[tmin:tmax,0]],[targ_pos[tmin:tmax,1]],c='r',marker='o',s=100)
axs.scatter(-kin[idx_flags_red,1],kin[idx_flags_red,0],c='r')
axs.scatter(-kin[idx_flags_yellow,1],kin[idx_flags_yellow,0],c='y')
axs.scatter(-kin[idx_flags_green,1],kin[idx_flags_green,0],c='g')
axs.scatter([0],[0],c='k',marker='o',s=100)
axs.grid()
axs.set_xlabel(r"$y$")
axs.set_ylabel(r"$x$")
axs.get_xaxis().set_ticks([])
axs.get_yaxis().set_ticks([])

axs.annotate('Start', xy=(0, 0), xytext=(0, -0.05),
            arrowprops=dict(facecolor='black', shrink=0.05),
            bbox = dict(boxstyle="round", fc="0.8"))
axs.annotate('Target', xy=(-targ_pos[tmin,0], targ_pos[tmin,1]), 
             xytext=(-targ_pos[tmin,0], targ_pos[tmin,1]-0.03),
            arrowprops=dict(facecolor='orange', shrink=0.05),
            bbox = dict(boxstyle="round", fc="0.8"))

ax = plt.gca()
ax.set_aspect('equal', adjustable='box')
plt.savefig('example_traj1.png',dpi=300)

