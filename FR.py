# -*- coding: utf-8 -*-
"""
Created on Fri May 24 18:10:41 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm
# %matplotlib qt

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
    'CRS07_102H_4_data.mat',#######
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

# Size of pre-error window
d = 10

# Loop over recordings ########################################################

FR_correct = {}
FR_error = {}
FR_pre_error = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    FR_correct[file_names_idx] = []
    FR_error[file_names_idx] = []
    FR_pre_error[file_names_idx] = []

    for file_name in tqdm(file_names):
        
        # Data reading ############################################################
    
        if "BCI03" in file_name:
            dir_path = pathlib.Path(os.getcwd(),"data_Chicago",file_name)
        else:
            dir_path = pathlib.Path(os.getcwd(),"data",file_name)
        mat = scipy.io.loadmat(dir_path.__str__())
        frm = mat["frm"]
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
    
        idx_correct = np.where(np.diff(abs_distance)<0)[0]
        idx_correct = [i for i in idx_correct if phase_name[phase[i]-1][0]=='Reach']
    
        idx_pre_error = []
        for i in range(len(np.diff(abs_distance))):
            if i in idx_correct and bool(set(idx_error) & set(range(i,i+d))):
                idx_pre_error.append(i)
        idx_correct = [i for i in idx_correct if i not in idx_pre_error]
        
        types = np.zeros(len(abs_distance))
        for i in range(len(abs_distance)):
            if i in idx_error:            
                types[i] = -1
            elif i in idx_pre_error:            
                types[i] = 1
            elif i in idx_correct:            
                types[i] = 2
        
        # FR computation ##########################################################
        
        FR_correct[file_names_idx].append(np.mean(frm[idx_correct,:]))
        FR_error[file_names_idx].append(np.mean(frm[idx_error,:]))
        FR_pre_error[file_names_idx].append(np.mean(frm[idx_pre_error,:]))
        
# Automatize stat results #####################################################
            
def stat_results(values1, values2, x_pos_1, x_pos_2,y_max,alt):
    if len(values1) == len(values2):
        res_stats = stats.ttest_rel(values1, values2,alternative=alt)
    else:
        res_stats = stats.ttest_ind(values1, values2,alternative=alt)
    if res_stats.pvalue < 0.001:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
# Results #####################################################################

dist = 0.29
fig,axs=plt.subplots()
ticks = ['C2', 'P2', 'P3', 'P4']
correct_plot = plt.boxplot([FR_correct[0],FR_correct[1],FR_correct[2],FR_correct[3]],
                               positions=np.array(np.arange(4))-0.29, 
                               widths=0.25,showfliers=False)
pre_error_plot = plt.boxplot([FR_pre_error[0],FR_pre_error[1],FR_pre_error[2],FR_pre_error[3]],
                               positions=np.array(np.arange(4)), 
                               widths=0.25,showfliers=False)
error_plot = plt.boxplot([FR_error[0],FR_error[1],FR_error[2],FR_error[3]],
                               positions=np.array(np.arange(4))+0.29, 
                               widths=0.25,showfliers=False)
def define_box_properties(plot_name, color_code, label):
    for k, v in plot_name.items():
        plt.setp(plot_name.get(k), color=color_code)
         
    # use plot function to draw a small line to name the legend.
    plt.plot([], c=color_code, label=label)
    plt.legend()
 
define_box_properties(correct_plot, 'tab:green', 'Correct')
define_box_properties(pre_error_plot, 'tab:orange', 'Pre-error')
define_box_properties(error_plot, 'tab:red', 'Error')
 
plt.xticks(np.arange(0, len(ticks)), ticks)

plt.ylabel('Firing rate [-/s]')
plt.grid()

for i in range(4):

    stat_results(FR_correct[i], FR_pre_error[i], i-dist,i, 0.3,'two-sided')
    stat_results(FR_correct[i], FR_error[i], i-dist,i+dist, 0.33,'two-sided')
    stat_results(FR_pre_error[i], FR_error[i], i,i+dist, 0.3,'two-sided')

plt.savefig("FR.png",dpi=300)
