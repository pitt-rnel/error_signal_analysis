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
   # 'CRS02_2150_7_data.mat',
    'CRS02_2150_11_data.mat',
 ]

file_names_2 = [
   'CRS02_2150_4_data.mat',
   # 'CRS02_2150_8_data.mat',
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
            if phase_name[phase[i+1]-1][0] == 'Reach' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Presentation2':
                idx_reach_start.append(phase_change_idx[i_])
                idx_reach_end.append(phase_change_idx[i_+1])
        for i_,i in enumerate(phase_change_idx[:-1]):
            if phase_name[phase[i+1]-1][0] == 'Center' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Presentation':
                idx_center_start.append(phase_change_idx[i_])
                idx_center_end.append(phase_change_idx[i_+1])
                
        # Percent correct #####################################################
        
        percent_correct[file_name_idx,file_names_idx] = 100*(number_success/number_trials)
        
        # Acquisition rate ####################################################
        
        T = 0
        t = 0
        for i in range(len(idx_reach_start)):
            T = T + (idx_reach_end[i]-idx_reach_start[i])/f
        t = t + len(idx_reach_start)
        for i in range(len(idx_center_start)):
            T = T + (idx_center_end[i]-idx_center_start[i])/f
        t = t + len(idx_center_start)
        acq_rate[file_name_idx,file_names_idx] = t/T
        
        # Path efficiency #####################################################
        
        path_efficiency_temp = []        
                        
        for i in range(len(idx_reach_start)):
            D = np.sum(np.linalg.norm(np.diff(kin[idx_reach_start[i]:idx_reach_end[i],:],axis=0),axis=1))
            path_efficiency_temp.append(D/d)
        for i in range(len(idx_center_start)):
            D = np.sum(np.linalg.norm(np.diff(kin[idx_center_start[i]:idx_center_end[i],:],axis=0),axis=1))
            path_efficiency_temp.append(D/d)
            
        path_efficiency[file_name_idx,file_names_idx] = np.mean(path_efficiency_temp)
                    
        # Angular error #######################################################
        
        angular_error_temp = []
        for i in range(len(idx_reach_start)):
            alpha = np.diff(kin[idx_reach_start[i]:idx_reach_end[i],:],axis=0)
            beta = -np.array([kin[idx_reach_start[i]:idx_reach_end[i],0] - targ_pos[idx_reach_start[i]:idx_reach_end[i],1],kin[idx_reach_start[i]:idx_reach_end[i],1] - targ_pos[idx_reach_start[i]:idx_reach_end[i],0]])[:,1:].T
            for j in range(alpha.shape[0]):
                angular_error_temp.append(np.arccos((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))*180/np.pi)
        for i in range(len(idx_center_start)):
            alpha = np.diff(kin[idx_center_start[i]:idx_center_end[i],:],axis=0)
            beta = -np.array([kin[idx_center_start[i]:idx_center_end[i],0] - targ_pos[idx_center_start[i]:idx_center_end[i],1],kin[idx_center_start[i]:idx_center_end[i],1] - targ_pos[idx_center_start[i]:idx_center_end[i],0]])[:,1:].T
            for j in range(alpha.shape[0]):
                angular_error_temp.append(np.arccos((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))*180/np.pi)
                
        angular_error[file_name_idx,file_names_idx] = np.nanmean(angular_error_temp)
        
# Plot results ################################################################

fig, axs = plt.subplots(2, 2)

axs[0,0].bar([0,1],[np.mean(percent_correct[:,0]),np.mean(percent_correct[:,1])],
        yerr=[np.std(percent_correct[:,0]),np.std(percent_correct[:,1])]/np.sqrt(len(file_names_1)))
axs[0,0].set_ylabel("Percent correct [%]")
axs[0,0].set_xticks([0,1], ["",""])
axs[0,0].grid()

axs[0,1].bar([0,1],[np.mean(acq_rate[:,0]),np.mean(acq_rate[:,1])],
        yerr=[np.std(acq_rate[:,0]),np.std(acq_rate[:,1])]/np.sqrt(len(file_names_1)))
axs[0,1].set_ylabel("Acquisition rate [-/s]")
axs[0,1].set_xticks([0,1], ["",""])
axs[0,1].grid()

axs[1,0].bar([0,1],[np.mean(path_efficiency[:,0]),np.mean(path_efficiency[:,1])],
        yerr=[np.std(path_efficiency[:,0]),np.std(path_efficiency[:,1])]/np.sqrt(len(file_names_1)))
axs[1,0].set_ylabel("Path efficiency [-]")
axs[1,0].set_xticks([0,1], ["No correction","Correction"], rotation=25)
axs[1,0].grid()

axs[1,1].bar([0,1],[np.mean(angular_error[:,0]),np.mean(angular_error[:,1])],
        yerr=[np.std(angular_error[:,0]),np.std(angular_error[:,1])]/np.sqrt(len(file_names_1)))
axs[1,1].set_ylabel("Angular error [°]")
axs[1,1].set_xticks([0,1], ["No correction","Correction"], rotation=25)
axs[1,1].grid()

fig.tight_layout()