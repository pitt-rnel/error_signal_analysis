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

file_names = [
    'CRS02_2158_6_data.mat',
    'CRS02_2158_7_data.mat',
 ]

# Data reading ################################################################

fig, axs = plt.subplots()

for file_name_idx,file_name in enumerate(file_names):
    
    dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
    mat = scipy.io.loadmat(dir_path.__str__())
    kin = mat["kin"]
    targ_pos = mat["targ_pos"]
    phase = mat["phase"][0]
    phase_name = mat["phase_name"][0]
    number_success = mat["number_success"]
    number_trials = mat["number_trials"]
            
    idx = np.where(phase==3)[0]
    if file_name_idx == 0:
        axs.plot(kin[idx,0],kin[idx,1],label='w/o error modulation')
    elif file_name_idx == 1:
        axs.plot(kin[idx,0],kin[idx,1],label='With error modulation')    
   
axs.scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k")
plt.xticks([], [])
plt.yticks([], [])
plt.title("Participant P2")
axs.set_aspect('equal', adjustable='box')  
plt.savefig('trajectory_CRS02b.png', dpi=200)

# Parameters ##################################################################

file_names = [
        'CRS08_73H_3_data.mat',
        'CRS08_73H_4_data.mat',
 ]

# Data reading ################################################################

fig, axs = plt.subplots()

for file_name_idx,file_name in enumerate(file_names):
    
    dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
    mat = scipy.io.loadmat(dir_path.__str__())
    kin = mat["kin"]
    targ_pos = mat["targ_pos"]
    phase = mat["phase"][0]
    phase_name = mat["phase_name"][0]
    number_success = mat["number_success"]
    number_trials = mat["number_trials"]
            
    idx = np.where(phase==3)[0]
    if file_name_idx == 0:
        axs.plot(kin[idx,0],kin[idx,1],label='w/o error modulation')
    elif file_name_idx == 1:
        axs.plot(kin[idx,0],kin[idx,1],label='With error modulation')    
   
axs.scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k")
plt.xticks([], [])
plt.yticks([], [])
plt.title("Participant P4")
axs.set_aspect('equal', adjustable='box')  
plt.savefig('trajectory_CRS08.png', dpi=200)
