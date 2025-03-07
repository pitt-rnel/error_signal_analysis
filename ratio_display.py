# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 17:36:01 2025

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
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

d = 10

# Initialization ##############################################################

ratios = {}
set_duration = {}

# Data reading ################################################################

for idx_file_names, file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
    
    ratios[idx_file_names] = []
    set_duration[idx_file_names] = []
    
    for file_name_idx,file_name in enumerate(tqdm(file_names)):
        
        if "BCI03" in  file_name:
            dir_path = pathlib.Path(os.getcwd(),"data_Chicago",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            kin = mat["kin"]
            targ_pos = mat["targ_pos"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
        else:

            dir_path = pathlib.Path(os.getcwd(),"data",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            kin = mat["kin"]
            targ_pos = mat["targ_pos"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
            
        # Distance computation ################################################
            
        distance = np.zeros((kin.shape[0],2))
        for i in range(kin.shape[0]):
            distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
        abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)
    
        # Epochs definition ###################################################

        idx_error   = np.where(np.logical_and(np.diff(abs_distance)>0,np.diff(abs_distance)<0.1))[0]
        idx_error = [i for i in idx_error if phase_name[phase[i]-1][0]=='Reach']

        idx_correct = np.where(np.diff(abs_distance)<0)[0]
        idx_correct = [i for i in idx_correct if phase_name[phase[i]-1][0]=='Reach']

        idx_pre_error = [i for i in idx_correct if bool(set(idx_error) & set(range(i,i+d+1)))]
        idx_correct = [i for i in idx_correct if i not in idx_pre_error]
                
        types = np.zeros(len(abs_distance))
        types[idx_error] = -1
        types[idx_pre_error] = 1
        types[idx_correct] = 2
        
        # Results #############################################################
        
        ratios[idx_file_names].append(round(100*(len(np.where(types == -1)[0])/(len(np.where(types == -1)[0])+len(np.where(types == 2)[0]))),2))
        set_duration[idx_file_names].append(len(np.where(types != 0)[0])/50)
        
        # print(" & " + file_name[:-9] + " & " + str(len(distance)/50) + 's & ' + 
        #       str(round(100*(len(np.where(types == -1)[0])/(len(np.where(types == -1)[0])+len(np.where(types == 2)[0]))),2)) +
        #       '\\% \\\\')
        
for i in range(4):
    print(len(ratios[i]))
    print(np.mean(set_duration[i]))
    print(np.std(set_duration[i]))
    print(np.mean(ratios[i]))
    print(np.std(ratios[i]))
        
            