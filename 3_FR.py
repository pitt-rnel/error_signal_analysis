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
    'CRS02_2037_4_data.mat',
    'CRS02_2037_5_data.mat',
    'CRS02_2037_13_data.mat',
    'CRS02_2038_8_data.mat',
    'CRS02_2038_11_data.mat',
    'CRS02_2038_12_data.mat',
    'CRS02_2038_15_data.mat',
    'CRS02_2038_16_data.mat',
    'CRS02_2040_14_data.mat',
    'CRS02_2060_8_data.mat',
    'CRS02_2060_10_data.mat',
    'CRS02_2060_11_data.mat',
    'CRS02_2060_12_data.mat',
    'CRS02_2060_13_data.mat',
    'CRS02_2010_15_data.mat',
    'CRS02_2010_16_data.mat',
    'CRS02_2014_21_data.mat',
    'CRS02_2014_22_data.mat',
    'CRS02_2014_23_data.mat',
    'CRS02_2017_8_data.mat',
    'CRS02_2017_9_data.mat',
    'CRS02_2017_17_data.mat',
    'CRS02_2017_18_data.mat'
 ]

file_names_CRS07 = [
   'CRS07_147L_3_data.mat',    
   'CRS07_102H_4_data.mat',
    'CRS07_157L_3_data.mat',
    'CRS07_118H_4_data.mat',
    'CRS07_147H_3_data.mat',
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

# Size of pre-error window
d = 10

# Loop over recordings ########################################################

FR_correct = {}
FR_error = {}
FR_pre_error = {}

for file_names_idx,file_names in enumerate([file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    FR_correct[file_names_idx] = []
    FR_error[file_names_idx] = []
    FR_pre_error[file_names_idx] = []


    for file_name in tqdm(file_names):
        
        # Data reading ############################################################
    
        # dir_path = pathlib.Path(os.getcwd(),"Data",file_name)
        dir_path = pathlib.Path(os.getcwd(),"Data_causal_kernel",file_name)   
        mat = scipy.io.loadmat(dir_path.__str__())
        frm = mat["frm"]
        frs = mat["frs"]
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
        
# Results #####################################################################

ticks = ['P2', 'P3', 'P4']
correct_plot = plt.boxplot([FR_correct[0],FR_correct[1],FR_correct[2]],
                               positions=np.array(np.arange(3))-0.29, 
                               widths=0.25,showfliers=False)
pre_error_plot = plt.boxplot([FR_pre_error[0],FR_pre_error[1],FR_pre_error[2]],
                               positions=np.array(np.arange(3)), 
                               widths=0.25,showfliers=False)
error_plot = plt.boxplot([FR_error[0],FR_error[1],FR_error[2]],
                               positions=np.array(np.arange(3))+0.29, 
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

idx = 2
np.mean(FR_correct[idx])
np.mean(FR_pre_error[idx])
np.mean(FR_error[idx])
res_stats = stats.ttest_rel(FR_correct[idx], FR_pre_error[idx])
res_stats = stats.ttest_rel(FR_correct[idx], FR_error[idx])
res_stats = stats.ttest_rel(FR_pre_error[idx], FR_error[idx])

plt.plot([-0.29,0.29],[0.25,0.25],c='k')
plt.annotate("*",xy = (0,0.25), ha='center')
plt.plot([-0.29,-0.05],[0.23,0.23],c='k')
plt.annotate("*",xy = (-0.125,0.23), ha='center')
plt.plot([0.05,0.29],[0.23,0.23],c='k')
plt.annotate("*",xy = (0.125,0.23), ha='center')

plt.savefig("FR_non_causal.png",dpi=200)

