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
import matplotlib
# %matplotlib qt

# Parameters ##################################################################

file_names_BCI03_no_mod = [
      'BCI03_229_3_data.mat',
      'BCI03_229_5_data.mat',



 ]

file_names_BCI03_mod = [
      'BCI03_229_4_data.mat',


  ]


file_names_BCI03 = [file_names_BCI03_no_mod,file_names_BCI03_mod]

f = 50
d = 0.2

def lineseg_dists(p, a, b):
    d_ba = b - a
    d = np.divide(d_ba, (np.hypot(d_ba[:, 0], d_ba[:, 1])
                           .reshape(-1, 1)))
    s = np.multiply(a - p, d).sum(axis=1)
    t = np.multiply(p - b, d).sum(axis=1)
    h = np.maximum.reduce([s, t, np.zeros(len(s))])
    d_pa = p - a
    c = d_pa[:, 0] * d[:, 1] - d_pa[:, 1] * d[:, 0]
    return np.hypot(h, c)

# Metrics initialization ######################################################

percent_correct_no_mod = {}
acq_rate_no_mod = {}
path_efficiency_no_mod = {}
angular_error_no_mod = {}
cov_trace_no_mod = {}
cov_det_no_mod = {}
max_deviation_no_mod = {}
variance_deviation_no_mod = {}

percent_correct_mod = {}
acq_rate_mod = {}
path_efficiency_mod = {}
angular_error_mod = {}
cov_trace_mod = {}
cov_det_mod = {}
max_deviation_mod = {}
variance_deviation_mod = {}

# Data reading ################################################################

for idx_part, part in enumerate([file_names_BCI03]):
    
    percent_correct_no_mod[idx_part] = []
    acq_rate_no_mod[idx_part] = []
    path_efficiency_no_mod[idx_part] = []
    angular_error_no_mod[idx_part] = []
    cov_trace_no_mod[idx_part] = []
    cov_det_no_mod[idx_part] = []
    max_deviation_no_mod[idx_part] = []
    variance_deviation_no_mod[idx_part] = []

    percent_correct_mod[idx_part] = []
    acq_rate_mod[idx_part] = []
    path_efficiency_mod[idx_part] = []
    angular_error_mod[idx_part] = []
    cov_trace_mod[idx_part] = []
    cov_det_mod[idx_part] = []
    max_deviation_mod[idx_part] = []
    variance_deviation_mod[idx_part] = []
    
    for mod_idx, mod in enumerate([0,1]):
        file_names = part[mod]

        for file_name_idx,file_name in enumerate(file_names):
    
            dir_path = pathlib.Path(os.getcwd(),"Data_online_Chicago",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            kin = mat["kin"]
            targ_pos = mat["targ_pos"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
            # number_success = mat["number_success"]
            # number_trials = mat["number_trials"]
            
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
            
            # if mod == 0:                
            #     percent_correct_no_mod[idx_part].append(100*(number_success/number_trials))
            # elif mod == 1:                
            #     percent_correct_mod[idx_part].append(100*(number_success/number_trials))
                
            # Acquisition rate ####################################################
            
            T = 0
            t = 0
            for i in range(len(idx_reach_start)):
                T = T + (idx_reach_end[i]-idx_reach_start[i])/f
            t = t + len(idx_reach_start)
            for i in range(len(idx_center_start)):
                T = T + (idx_center_end[i]-idx_center_start[i])/f
            t = t + len(idx_center_start)
            
            if mod == 0:                
                acq_rate_no_mod[idx_part].append(t/T)
            elif mod == 1:                
                acq_rate_mod[idx_part].append(t/T)
            
            # Path efficiency #####################################################
            
            path_efficiency_temp = []        
                            
            for i in range(len(idx_reach_start)):
                D = np.sum(np.linalg.norm(np.diff(kin[idx_reach_start[i]:idx_reach_end[i],:],axis=0),axis=1))
                path_efficiency_temp.append(D/d)
            for i in range(len(idx_center_start)):
                D = np.sum(np.linalg.norm(np.diff(kin[idx_center_start[i]:idx_center_end[i],:],axis=0),axis=1))
                path_efficiency_temp.append(D/d)
                
            
            if mod == 0:                
                path_efficiency_no_mod[idx_part].append(np.mean(path_efficiency_temp))
            elif mod == 1:                
                path_efficiency_mod[idx_part].append(np.mean(path_efficiency_temp))
                        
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
                    
            
            if mod == 0:                
                angular_error_no_mod[idx_part].append(np.nanmean(angular_error_temp))
            elif mod == 1:                
                angular_error_mod[idx_part].append(np.nanmean(angular_error_temp))
                
            # Trace of the covariance matrix ##################################
            
            for i in range(1,len(phase_name)):
                if phase_name[i][0] == 'Reach':
                    idx_reach = i + 1
                if phase_name[i][0] == 'Center':
                    idx_center = i + 1
                    
            idx = np.sort(np.concatenate((np.where(phase==idx_reach)[0],np.where(phase==idx_center)[0])))
            C = np.cov(kin[idx,:].T)
            if mod == 0:                
                cov_trace_no_mod[idx_part].append(np.trace(C))
                cov_det_no_mod[idx_part].append(np.linalg.det(C))
            elif mod == 1:                
                cov_trace_mod[idx_part].append(np.trace(C))
                cov_det_mod[idx_part].append(np.linalg.det(C))
                
            # Max deviation ###################################################
            
            distance = np.array([0])
            for i in range(len(idx_reach_start)):
                position = kin[idx_reach_start[i]:idx_reach_end[i],:]
                target = targ_pos[idx_reach_start[i]:idx_reach_end[i],[1,0]]
                distance = np.concatenate((distance,lineseg_dists(position, target, np.zeros(target.shape))))
            for i in range(len(idx_center_start)):
                position = kin[idx_center_start[i]:idx_center_end[i],:]
                target = np.stack((targ_pos[idx_reach_start[i],[1,0]],)*position.shape[0],axis=0)
                distance = np.concatenate((distance,lineseg_dists(position, target, np.zeros(target.shape))))

            if mod == 0:                
                max_deviation_no_mod[idx_part].append(np.max(distance))
                variance_deviation_no_mod[idx_part].append(np.mean(distance))
            elif mod == 1:                
                max_deviation_mod[idx_part].append(np.max(distance))
                variance_deviation_mod[idx_part].append(np.mean(distance))
                
            
            
   