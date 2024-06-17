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

file_names_1 = [
  'CRS02_2150_3_data.mat',
   'CRS02_2150_11_data.mat',
 ]

file_names_2 = [
  'CRS02_2150_4_data.mat',
   'CRS02_2150_12_data.mat',
  ]

f = 50
d = 0.2

# Metrics initialization ######################################################

percent_correct     = np.zeros((len(file_names_1),2))
acq_rate            = np.zeros((len(file_names_1),2))
path_efficiency     = np.zeros((len(file_names_1),2))
angular_error       = np.zeros((len(file_names_1),2))

# Data reading ################################################################

for file_names_idx,file_names in enumerate([file_names_1,file_names_2]):
    for file_name_idx,file_name in enumerate(file_names):

        dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
        mat = scipy.io.loadmat(dir_path.__str__())
        kin = mat["kin"]
        targ_pos = mat["targ_pos"]
        phase = mat["phase"][0]
        phase_name = mat["phase_name"][0]
        number_success = mat["number_success"]
        number_trials = mat["number_trials"]
        
        # Successful reach and center #########################################
        
        phase_change_idx = np.where(np.diff(phase) != 0)[0]
        idx_reach_start = []
        idx_reach_end = []
        idx_center_start = []
        idx_center_end = []
        for i_,i in enumerate(phase_change_idx):
            if phase[i+1] == 3 and phase[phase_change_idx[i_+1]+1] == 4:
                idx_reach_start.append(phase_change_idx[i_])
                idx_reach_end.append(phase_change_idx[i_+1])
        for i_,i in enumerate(phase_change_idx[:-1]):
            if phase[i+1] == 5 and phase[phase_change_idx[i_+1]+1] == 2:
                idx_center_start.append(phase_change_idx[i_])
                idx_center_end.append(phase_change_idx[i_+1])
                
        # Percent correct #####################################################
        
        percent_correct[file_name_idx,file_names_idx] = 100*(number_success/number_trials)
        
        # Acquisition rate ####################################################
        
        T = kin.shape[0]/f
        acq_rate[file_name_idx,file_names_idx] = number_success/T
        
        # Path efficiency #####################################################
        
        path_efficiency_temp = []
        
                        
        for i in range(len(idx_reach_start)):
            D = np.sum(np.linalg.norm(np.diff(kin[idx_reach_start[i]:idx_reach_end[i],:],axis=0),axis=1))
            path_efficiency_temp.append(D/d)
        # for i in range(len(idx_center_start)):
        #     D = np.sum(np.linalg.norm(np.diff(kin[idx_center_start[i]:idx_center_end[i],:],axis=0),axis=1))
        #     path_efficiency_temp.append(D/d)
            
        path_efficiency[file_name_idx,file_names_idx] = np.mean(path_efficiency_temp)

                    
        # Angular error #######################################################
        
# Plot results ################################################################
