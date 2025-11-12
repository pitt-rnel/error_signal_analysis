# -*- coding: utf-8 -*-
"""
Created on Fri Nov 15 10:34:48 2024

@author: CAG329
"""

# Number of active electrodes for signal quality and performance analysis

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import stats
# %matplotlib qt

import matplotlib
font = {
        'size'   : 15}
matplotlib.rc('font', **font)

# Parameters ##################################################################

file_names_CRS02b = [
    'CRS02_1849_5_data.mat', 
    'CRS02_1849_13_data.mat',
    'CRS02_1858_9_data.mat',
    'CRS02_1865_3_data.mat',
    'CRS02_1877_5_data.mat',
    'CRS02_1883_3_data.mat',
    'CRS02_1883_6_data.mat',
    'CRS02_1906_5_data.mat',
    'CRS02_1935_7_data.mat',
    'CRS02_1959_5_data.mat',
    'CRS02_1961_7_data.mat',
    'CRS02_2007_10_data.mat',
    'CRS02_2028_3_data.mat',
    'CRS02_2030_8_data.mat',
    'CRS02_2041_5_data.mat',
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

file_names_BCI03 = [
    'BCI03_229_3_data.mat',
    'BCI03_229_5_data.mat',
    'BCI03_231_3_data.mat',
    'BCI03_231_5_data.mat',
    'BCI03_231_8_data.mat',
    'BCI03_231_10_data.mat',
    'BCI03_231_12_data.mat',
    'BCI03_233_3_data.mat',
    'BCI03_233_4_data.mat',
    'BCI03_233_6_data.mat',
    'BCI03_233_13_data.mat',
    'BCI03_233_15_data.mat',
    'BCI03_233_17_data.mat',
    'BCI03_235_6_data.mat',
    'BCI03_235_7_data.mat',
    'BCI03_235_9_data.mat',
 ]

# Data reading ################################################################

number_active_electrodes = {}
number_active_electrodes1 = {}
number_active_electrodes2 = {}
number_total_electrodes = {}
mean_FR1 = {}
mean_FR2 = {}
number_silent_electrodes = {}

for file_names_idx, file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
    number_active_electrodes[file_names_idx] = []
    number_total_electrodes[file_names_idx] = []
    number_active_electrodes1[file_names_idx] = []
    number_active_electrodes2[file_names_idx] = []
    mean_FR1[file_names_idx] = []
    mean_FR2[file_names_idx] = []
    number_silent_electrodes[file_names_idx] = []

    
    for file_name_idx, file_name in enumerate(tqdm(file_names)):
    
        if "BCI03" in file_name:
            dir_path = pathlib.Path(os.getcwd(),"Data_Chicago",file_name)
        else:
            dir_path = pathlib.Path(os.getcwd(),"Data",file_name)
        mat = scipy.io.loadmat(dir_path.__str__())
        frm = mat["frm"]
        
        number_total_electrodes[file_names_idx].append(frm.shape[1])
        
        # Removes electrodes for which the firing rate is above the mean
        # (on both arrays) less than 5% of the time
        idx_to_be_removed = np.where((frm>np.mean(frm)).sum(axis=0)<0.05*frm.shape[0])
        
        # Removes electrodes with a mean firing rate below a certain threshold
        # idx_to_be_removed = np.where(np.mean(frm,axis=0) < 1.5/50) 
        
        number_active_electrodes[file_names_idx].append(frm.shape[1] - len(idx_to_be_removed[0]))
        number_active_electrodes1[file_names_idx].append(frm.shape[1]/2 -  (idx_to_be_removed[0] < frm.shape[1]/2).sum())
        number_active_electrodes2[file_names_idx].append(frm.shape[1]/2 -  (idx_to_be_removed[0] > frm.shape[1]/2).sum())
        
        mean_FR1[file_names_idx].append(50*np.mean(frm[:,:int(frm.shape[1]/2)]))
        mean_FR2[file_names_idx].append(50*np.mean(frm[:,int(frm.shape[1]/2):]))
        
        number_silent_electrodes[file_names_idx].append(len(idx_to_be_removed[0]))
        
# Results #####################################################################

def stat_results(values1, values2, x_pos_1, x_pos_2, y_pos):
    res_stats = stats.ttest_ind(values1, values2, alternative='greater')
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

fig, axs = plt.subplots()
ticks = ['C2', 'P2', 'P3', 'P4']
x = np.arange(len(ticks)) 

axs.bar(x,[np.mean(number_silent_electrodes[0]),
           np.mean(number_silent_electrodes[1]),
           np.mean(number_silent_electrodes[2]),
           np.mean(number_silent_electrodes[3])],
        yerr=[np.std(number_silent_electrodes[0])/np.sqrt(len(number_silent_electrodes[0])),
              np.std(number_silent_electrodes[1])/np.sqrt(len(number_silent_electrodes[1])),
              np.std(number_silent_electrodes[2])/np.sqrt(len(number_silent_electrodes[2])),
              np.std(number_silent_electrodes[3])/np.sqrt(len(number_silent_electrodes[3]))])

stat_results(number_silent_electrodes[0], number_silent_electrodes[1], 0,1, 130)
stat_results(number_silent_electrodes[0], number_silent_electrodes[2], 0,2, 140)
stat_results(number_silent_electrodes[0], number_silent_electrodes[3], 0,3, 150)

axs.set_ylabel("Number of silent electrodes (-)")
axs.set_xticks(x,ticks)
axs.spines[['right', 'top']].set_visible(False)
fig.tight_layout()
plt.savefig('number_silent_electrodes.svg', dpi=300)
        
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
    res_stats = stats.ttest_rel(values1, values2)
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
    
# stat_results(number_active_electrodes[0], number_active_electrodes[1], 0,1, 120)
# stat_results(number_active_electrodes[0], number_active_electrodes[2], 0,2, 130)
# stat_results(number_active_electrodes[0], number_active_electrodes[3], 0,3, 170)

# stat_results(number_active_electrodes[1], number_active_electrodes[2], 1,2, 120)
# stat_results(number_active_electrodes[1], number_active_electrodes[3], 1,3, 180)

# stat_results(number_active_electrodes[2], number_active_electrodes[3], 2,3, 190)

fig.tight_layout()
plt.savefig('number_active_electrodes.png', dpi=200)

# Results per array ###########################################################

fig, axs = plt.subplots()
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0]

axs.bar(x1,[np.mean(number_active_electrodes1[0]),
           np.mean(number_active_electrodes1[1]),
           np.mean(number_active_electrodes1[2]),
           np.mean(number_active_electrodes1[3])],
        yerr=[np.std(number_active_electrodes1[0])/np.sqrt(len(number_active_electrodes1[0])),
              np.std(number_active_electrodes1[1])/np.sqrt(len(number_active_electrodes1[1])),
              np.std(number_active_electrodes1[2])/np.sqrt(len(number_active_electrodes1[2])),
              np.std(number_active_electrodes1[3])/np.sqrt(len(number_active_electrodes1[3]))],
        label = "Medial array", width = barWidth)

axs.bar(x2,[np.mean(number_active_electrodes2[0]),
           np.mean(number_active_electrodes2[1]),
           np.mean(number_active_electrodes2[2]),
           np.mean(number_active_electrodes2[3])],
        yerr=[np.std(number_active_electrodes2[0])/np.sqrt(len(number_active_electrodes2[0])),
              np.std(number_active_electrodes2[1])/np.sqrt(len(number_active_electrodes2[1])),
              np.std(number_active_electrodes2[2])/np.sqrt(len(number_active_electrodes2[2])),
              np.std(number_active_electrodes2[3])/np.sqrt(len(number_active_electrodes2[3]))],
        label = "Lateral array", width = barWidth)
    
axs.set_ylabel("Number of active electrodes (-)")
axs.set_xticks([r + barWidth for r in range(len(ticks))],ticks)

stat_results(number_active_electrodes1[0], number_active_electrodes2[0], 0.175,0.525, 80)
stat_results(number_active_electrodes1[1], number_active_electrodes2[1], 1.175,1.525, 80)
stat_results(number_active_electrodes1[2], number_active_electrodes2[2], 2.175,2.525, 80)
stat_results(number_active_electrodes1[3], number_active_electrodes2[3], 3.175,3.525, 80)

axs.legend()
axs.spines[['right', 'top']].set_visible(False)

fig.tight_layout()
plt.savefig('number_active_electrodes2.svg', dpi=300)

###############################################################################

fig, axs = plt.subplots()
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0]

axs.bar(x1,[np.mean(mean_FR1[0]),
           np.mean(mean_FR1[1]),
           np.mean(mean_FR1[2]),
           np.mean(mean_FR1[3])],
        yerr=[np.std(mean_FR1[0])/np.sqrt(len(mean_FR1[0])),
              np.std(mean_FR1[1])/np.sqrt(len(mean_FR1[1])),
              np.std(mean_FR1[2])/np.sqrt(len(mean_FR1[2])),
              np.std(mean_FR1[3])/np.sqrt(len(mean_FR1[3]))],
        label = "Medial array", width = barWidth)

axs.bar(x2,[np.mean(mean_FR2[0]),
           np.mean(mean_FR2[1]),
           np.mean(mean_FR2[2]),
           np.mean(mean_FR2[3])],
        yerr=[np.std(mean_FR2[0])/np.sqrt(len(mean_FR2[0])),
              np.std(mean_FR2[1])/np.sqrt(len(mean_FR2[1])),
              np.std(mean_FR2[2])/np.sqrt(len(mean_FR2[2])),
              np.std(mean_FR2[3])/np.sqrt(len(mean_FR2[3]))],
        label = "Lateral array", width = barWidth)
    
axs.set_ylabel("Average firing rates (Hz)")
axs.set_xticks([r + barWidth for r in range(len(ticks))],ticks)

stat_results(mean_FR1[0], mean_FR2[0], 0.175,0.525, 25)
stat_results(mean_FR1[1], mean_FR2[1], 1.175,1.525, 80)
stat_results(mean_FR1[2], mean_FR2[2], 2.175,2.525, 80)
stat_results(mean_FR1[3], mean_FR2[3], 3.175,3.525, 30)

axs.legend()
axs.spines[['right', 'top']].set_visible(False)

fig.tight_layout()
plt.savefig('mean_firing_rates.svg', dpi=300)