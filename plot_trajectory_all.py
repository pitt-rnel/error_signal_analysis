# -*- coding: utf-8 -*-
"""
Created on Fri Nov 22 16:24:43 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from scipy import stats
# %matplotlib qt

# Parameters ##################################################################

file_names = [
        'BCI03_231_8_data.mat',
        'BCI03_231_9_data.mat',
  ]

# Data reading ################################################################

fig, axs = plt.subplots()

for file_name_idx,file_name in enumerate(file_names):
     
    if "BCI03" in  file_name:
        dir_path = pathlib.Path(os.getcwd(),"Data_online_Chicago",file_name)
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
            
    idx = np.where(phase==3)[0]
    if file_name_idx == 0:
        axs.plot(kin[idx,0],kin[idx,1],label='w/o error modulation')
        distance_no_mod = np.sqrt(kin[:,0]**2+kin[:,1]**2)
    elif file_name_idx == 1:
        axs.plot(kin[idx,0],kin[idx,1],label='With error modulation')   
        distance_mod = np.sqrt(kin[:,0]**2+kin[:,1]**2)
   
axs.scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k")
circle2 = plt.Circle((0, 0), 0.2, color='r', fill=False, linewidth=2, linestyle='--')
axs.add_patch(circle2)
plt.xticks([], [])
plt.yticks([], [])
plt.title("Participant C2")
axs.set_aspect('equal', adjustable='box')  
plt.savefig('trajectory_BCI03.png', dpi=200)

fig, axs = plt.subplots()
axs.hist(distance_no_mod,density=True,alpha = 0.5)
axs.hist(distance_mod,density=True,alpha = 0.5)
axs.set_xlabel("Distance [-]")
plt.axvline(x=0.2,linestyle="--",c='r')
res_stats = stats.ttest_ind(distance_no_mod, distance_mod,alternative="greater")
y_max = 5
x_pos_1 = np.mean(distance_mod)
x_pos_2 = np.mean(distance_no_mod)

if res_stats.pvalue < 0.001:
    axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
    axs.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
elif res_stats.pvalue < 0.01:
    axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
    axs.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
elif res_stats.pvalue < 0.05:
    axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
    axs.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
plt.savefig('trajectory_BCI03_2.png', dpi=200)
