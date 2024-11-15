# -*- coding: utf-8 -*-
"""
Created on Fri Nov 15 10:34:48 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import stats
# %matplotlib qt

# Parameters ##################################################################

file_names_BCI03 = [
    'BCI03_229_3_data.mat',
    'BCI03_231_3_data.mat',
    'BCI03_231_8_data.mat',
    'BCI03_231_10_data.mat',
    'BCI03_233_4_data.mat',
    'BCI03_233_6_data.mat',
    'BCI03_233_13_data.mat',
    'BCI03_233_15_data.mat',
    'BCI03_235_7_data.mat',
    'BCI03_235_9_data.mat',
 ]

file_names_CRS02b = [
    'CRS02_1849_5_data.mat', 
    'CRS02_1883_3_data.mat',
    'CRS02_1906_5_data.mat',
    'CRS02_2028_3_data.mat',
    'CRS02_2030_8_data.mat',
    'CRS02_2043_15_data.mat',
    'CRS02_2051_21_data.mat',
 ]

file_names_CRS07 = [
    'CRS07_102H_4_data.mat',
    'CRS07_157L_3_data.mat',
    'CRS07_176H_3_data.mat',
    'CRS07_179H_3_data.mat',
 ]

file_names_CRS08 = [
    'CRS08_28L_11_data.mat',
    'CRS08_35L_6_data.mat',
    'CRS08_35L_10_data.mat',
    'CRS08_22H_4_data.mat', 
    'CRS08_47H_7_data.mat',
    'CRS08_51H_3_data.mat',
    'CRS08_53H_9_data.mat',
 ]

# Data reading ################################################################

number_active_electrodes = {}
number_total_electrodes = {}

for file_names_idx, file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
    number_active_electrodes[file_names_idx] = []
    number_total_electrodes[file_names_idx] = []
    
    for file_name_idx, file_name in enumerate(tqdm(file_names)):
    
        if "BCI03" in file_name:
            dir_path = pathlib.Path(os.getcwd(),"data_Chicago",file_name)
        else:
            dir_path = pathlib.Path(os.getcwd(),"data",file_name)
        mat = scipy.io.loadmat(dir_path.__str__())
        frm = mat["frm"]
        
        number_total_electrodes[file_names_idx].append(frm.shape[1])
        idx_to_be_removed = np.where((frm>np.mean(frm)).sum(axis=0)<0.05*frm.shape[0])     
        number_active_electrodes[file_names_idx].append(frm.shape[1] - len(idx_to_be_removed[0]))
        
# Results #####################################################################

fig, axs = plt.subplots()
ticks = ['C2', 'P2', 'P3', 'P4']
x = np.arange(len(ticks)) 

axs.bar(x,[np.mean(number_active_electrodes[0]),
           np.mean(number_active_electrodes[1]),
           np.mean(number_active_electrodes[2]),
           np.mean(number_active_electrodes[3])],
        yerr=[np.std(number_active_electrodes[0])/np.sqrt(len(number_active_electrodes[0])),
              np.std(number_active_electrodes[1])/np.sqrt(len(number_active_electrodes[1])),
              np.std(number_active_electrodes[2])/np.sqrt(len(number_active_electrodes[2])),
              np.std(number_active_electrodes[3])/np.sqrt(len(number_active_electrodes[3]))])

axs.set_ylabel("Number of active electrodes [-]")
axs.set_xticks(x,ticks)
    
# Automatize stat results #####################################################
            
def stat_results(values1, values2, x_pos_1, x_pos_2, y_pos):
    res_stats = stats.ttest_ind(values1, values2)
    y_max = y_pos
    if res_stats.pvalue < 0.001:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    
stat_results(number_active_electrodes[0], number_active_electrodes[1], 0,1, 120)
stat_results(number_active_electrodes[0], number_active_electrodes[2], 0,2, 130)
stat_results(number_active_electrodes[0], number_active_electrodes[3], 0,3, 170)

stat_results(number_active_electrodes[1], number_active_electrodes[2], 1,2, 120)
stat_results(number_active_electrodes[1], number_active_electrodes[3], 1,3, 180)

stat_results(number_active_electrodes[2], number_active_electrodes[3], 2,3, 190)

fig.tight_layout()
plt.savefig('number_active_electrodes.png', dpi=200)
    
