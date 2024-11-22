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
from scipy import stats

# %matplotlib qt

# Parameters ##################################################################

file_names = [
        # 'CRS02_2150_3_data.mat',
        # 'CRS02_2150_4_data.mat',

        # 'CRS02_2153_10_data.mat',
        # 'CRS02_2153_11_data.mat',

       # 'CRS02_2155_3_data.mat',
       # 'CRS02_2155_4_data.mat',
    
       # 'CRS02_2155_5_data.mat',
       # 'CRS02_2155_6_data.mat',


        # 'CRS02_2157_9_data.mat',
        # 'CRS02_2157_10_data.mat',

    'CRS02_2158_6_data.mat',
    'CRS02_2158_7_data.mat',


    # 'CRS02_2161_9_data.mat',
    # 'CRS02_2161_10_data.mat',
    
        # 'CRS08_73H_3_data.mat',
        # 'CRS08_73H_4_data.mat',
       
        # 'CRS08_76H_4_data.mat',
        # 'CRS08_76H_5_data.mat',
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
# axs.grid()
# axs.legend()
plt.xticks([], [])
plt.yticks([], [])
plt.title("Participant P2")
axs.set_aspect('equal', adjustable='box')  
plt.savefig('CRS02.png', dpi=200)
