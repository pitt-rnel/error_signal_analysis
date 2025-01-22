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

file_names_CRS02b_no_mod = [
    'CRS02_2150_3_data.mat',
    'CRS02_2153_10_data.mat',
    'CRS02_2155_3_data.mat',
    'CRS02_2155_5_data.mat',      
    'CRS02_2157_3_data.mat',
  # 'CRS02_2157_5_data.mat',      
    'CRS02_2157_9_data.mat',
    'CRS02_2158_6_data.mat',    
    'CRS02_2179_7_data.mat',
    'CRS02_2181_14_data.mat',
  # 'CRS02_2181_16_data.mat',
 ]

file_names_CRS02b_mod = [
    'CRS02_2150_4_data.mat',
    'CRS02_2153_11_data.mat',
    'CRS02_2155_4_data.mat',
    'CRS02_2155_6_data.mat',      
    'CRS02_2157_4_data.mat',      
    'CRS02_2157_10_data.mat',
    'CRS02_2158_7_data.mat',    
    'CRS02_2179_8_data.mat',
    'CRS02_2181_15_data.mat',
  ]

file_names_BCI03_no_mod = [
    'BCI03_229_3_data.mat',
  # 'BCI03_229_5_data.mat',
    # 'BCI03_231_3_data.mat',
  # 'BCI03_231_5_data.mat',
    'BCI03_231_8_data.mat',
    'BCI03_231_10_data.mat',
  # 'BCI03_231_12_data.mat',
  # 'BCI03_233_3_data.mat',
    'BCI03_233_4_data.mat',
    'BCI03_233_6_data.mat',
    'BCI03_233_13_data.mat',
    'BCI03_233_15_data.mat',
  # 'BCI03_233_17_data.mat',
  # 'BCI03_235_6_data.mat',
    'BCI03_235_7_data.mat',
    'BCI03_235_9_data.mat',
    
    'BCI03_277_8_data.mat',
    'BCI03_277_10_data.mat',
    'BCI03_277_12_data.mat',
    'BCI03_277_16_data.mat',
    'BCI03_277_18_data.mat',
 ]

file_names_BCI03_mod = [
        'BCI03_229_4_data.mat',
        # 'BCI03_231_4_data.mat',
        'BCI03_231_9_data.mat',
        'BCI03_231_11_data.mat',
        'BCI03_233_5_data.mat',
        'BCI03_233_7_data.mat',
        'BCI03_233_14_data.mat', #
        'BCI03_233_16_data.mat', #
        'BCI03_235_8_data.mat',
        'BCI03_235_10_data.mat',
        
        'BCI03_277_7_data.mat',
        'BCI03_277_9_data.mat',
        'BCI03_277_11_data.mat',
        'BCI03_277_17_data.mat',
        'BCI03_277_19_data.mat',
  ]

no_mod_success_number = [13,17,20,25,14,17,17,26,14,   20 ,10,12,6,3]
mod_success_number =    [22,29,27,25,17,17,17,32,12,   26, 7 ,8, 6,4]

file_names_CRS08_no_mod = [
    'CRS08_73H_3_data.mat',
    # 'CRS08_73H_5_data.mat',
    'CRS08_76H_4_data.mat',
    'CRS08_76H_6_data.mat',
    'CRS08_76H_8_data.mat',
    'CRS08_104L_3_data.mat',
    'CRS08_104L_4_data.mat',
    'CRS08_107L_3_data.mat',
    'CRS08_107L_5_data.mat',
    'CRS08_107L_7_data.mat',
    'CRS08_107L_9_data.mat',
    'CRS08_107L_11_data.mat',
  ]

file_names_CRS08_mod = [
    'CRS08_73H_4_data.mat',
    # 'CRS08_73H_6_data.mat',
    'CRS08_76H_5_data.mat',
    'CRS08_76H_7_data.mat',
    'CRS08_76H_9_data.mat',
    'CRS08_104L_5_data.mat',
    'CRS08_104L_6_data.mat',
    'CRS08_107L_4_data.mat',
    'CRS08_107L_6_data.mat',
    'CRS08_107L_8_data.mat',
    'CRS08_107L_10_data.mat',
    'CRS08_107L_12_data.mat',
  ]

file_names_CRS02b = [file_names_CRS02b_no_mod,file_names_CRS02b_mod]
file_names_BCI03 = [file_names_BCI03_no_mod,file_names_BCI03_mod]
file_names_CRS08 = [file_names_CRS08_no_mod,file_names_CRS08_mod]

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
distance_no_mod = {}

percent_correct_mod = {}
acq_rate_mod = {}
path_efficiency_mod = {}
angular_error_mod = {}
cov_trace_mod = {}
cov_det_mod = {}
max_deviation_mod = {}
variance_deviation_mod = {}
distance_mod = {}

# Data reading ################################################################

# for idx_part, part in enumerate([file_names_CRS02b]):
for idx_part, part in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS08]):
    
    percent_correct_no_mod[idx_part] = []
    acq_rate_no_mod[idx_part] = []
    path_efficiency_no_mod[idx_part] = []
    angular_error_no_mod[idx_part] = []
    cov_trace_no_mod[idx_part] = []
    cov_det_no_mod[idx_part] = []
    max_deviation_no_mod[idx_part] = []
    variance_deviation_no_mod[idx_part] = []
    distance_no_mod[idx_part] = []

    percent_correct_mod[idx_part] = []
    acq_rate_mod[idx_part] = []
    path_efficiency_mod[idx_part] = []
    angular_error_mod[idx_part] = []
    cov_trace_mod[idx_part] = []
    cov_det_mod[idx_part] = []
    max_deviation_mod[idx_part] = []
    variance_deviation_mod[idx_part] = []
    distance_mod[idx_part] = []
    
    for mod_idx, mod in enumerate([0,1]):
        file_names = part[mod]

        for file_name_idx,file_name in enumerate(file_names):
            
            if "BCI03" in  file_name:
                dir_path = pathlib.Path(os.getcwd(),"Data_online_Chicago",file_name)
                mat = scipy.io.loadmat(dir_path.__str__())
                kin = mat["kin"]
                targ_pos = mat["targ_pos"]
                phase = mat["phase"][0]
                phase_name = mat["phase_name"][0]
                if mod_idx == 0:
                    number_success = no_mod_success_number[file_name_idx]
                else:
                    number_success = mod_success_number[file_name_idx]
                number_trials = 40
            else:
    
                dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
                mat = scipy.io.loadmat(dir_path.__str__())
                kin = mat["kin"]
                targ_pos = mat["targ_pos"]
                phase = mat["phase"][0]
                phase_name = mat["phase_name"][0]
                number_success = mat["number_success"][0][0]
                number_trials = mat["number_trials"][0][0]
            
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
            
            if mod == 0:                
                percent_correct_no_mod[idx_part].append(100*(number_success/number_trials))
            elif mod == 1:                
                percent_correct_mod[idx_part].append(100*(number_success/number_trials))
                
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
                acq_rate_no_mod[idx_part].append(T/t)
            elif mod == 1:                
                acq_rate_mod[idx_part].append(T/t)
            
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
                    if np.all(alpha[j] == [0., 0.]) or np.all(beta[j] == [-0., -0.]):
                        angular_error_temp.append(0)
                    elif np.any(np.isnan(kin[j+1,:])):
                        angular_error_temp.append(0)
                    elif np.abs(((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))) > 1:
                        angular_error_temp.append(0)
                    else:
                        angular_error_temp.append(np.arccos((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))*180/np.pi)
            for i in range(len(idx_center_start)):
                alpha = np.diff(kin[idx_center_start[i]:idx_center_end[i],:],axis=0)
                beta = -np.array([kin[idx_center_start[i]:idx_center_end[i],0] - targ_pos[idx_center_start[i]:idx_center_end[i],1],kin[idx_center_start[i]:idx_center_end[i],1] - targ_pos[idx_center_start[i]:idx_center_end[i],0]])[:,1:].T
                for j in range(alpha.shape[0]):
                    if np.all(alpha[j] == [0., 0.]) or np.all(beta[j] == [-0., -0.]):
                        angular_error_temp.append(0)
                    elif np.any(np.isnan(kin[j+1,:])):
                        angular_error_temp.append(0)
                    elif np.abs(((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))) > 1:
                        angular_error_temp.append(0)
                    else:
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
                
            # Distance ########################################################
            
            distance = np.sqrt(kin[:,0]**2+kin[:,1]**2)
            if mod == 0:                
                distance_no_mod[idx_part].append(np.mean(distance))
            elif mod == 1:                
                distance_mod[idx_part].append(np.mean(distance))
                                
# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2,y_max,axis,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    # y_max = max([np.mean(no_mod_values),np.mean(mod_values)])*1.1
    if res_stats.pvalue < 0.001:
        axs[axis].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis].annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs[axis].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis].annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs[axis].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis].annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
# Plot results ################################################################

fig,axs=plt.subplots(1,6,figsize=(15,3))
ticks = ['C2', 'P2', 'P4']
dist = 0.15
barWidth = 0.25

###############################################################################

no_mod_plot = axs[0].boxplot([percent_correct_no_mod[0],percent_correct_no_mod[1],percent_correct_no_mod[2]],
                               positions=np.array(np.arange(3))-dist, 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[0].boxplot([percent_correct_mod[0],percent_correct_mod[1],percent_correct_mod[2]],
                               positions=np.array(np.arange(3)+dist), 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
# axs[0].legend([no_mod_plot["boxes"][0], 
#             mod_plot["boxes"][0]], 
#            ['Mod. OFF', 'Mod. ON'], 
#            loc='upper left')
axs[0].set_ylabel('Percent correct (%)')
stat_results(percent_correct_no_mod[0], percent_correct_mod[0], 0-dist,0+dist,max(percent_correct_mod[0])*1.05,0,'less')
stat_results(percent_correct_no_mod[1], percent_correct_mod[1], 1-dist,1+dist,max(percent_correct_mod[1])*1.05,0,'less')
stat_results(percent_correct_no_mod[2], percent_correct_mod[2], 2-dist,2+dist,max(percent_correct_mod[2])*1.05,0,'less')

CRS02_no_mod = [3.75,2   ,2   ,1,1.5,3,4.5,1]
CRS02_mod =    [1.25,1.25,1.25,1,1.5,2,2.5,1]
BCI03_mod =    [5,6.5,6,7.5,8,8,4  ,6,  7,6,  9,9,  9]
BCI03_no_mod = [7,8  ,6,8  ,8,8,6.5,7.5,8,8.5,9,8.5,9]
CRS08_no_mod = [4,3,4,4,2.25,7,7,5,7,4,6,4]
CRS08_mod =    [3,3,3,3,2   ,7,5,6,4,5,5,5]
no_mod_plot = axs[1].boxplot([BCI03_no_mod,CRS02_no_mod,CRS08_no_mod],
                               positions=np.array(np.arange(3))-dist, 
                               widths=barWidth,showfliers=False,patch_artist=True)
mod_plot = axs[1].boxplot([BCI03_mod,CRS02_mod,CRS08_mod],
                               positions=np.array(np.arange(3)+dist), 
                               widths=barWidth,showfliers=False,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
axs[1].set_ylabel('Reported difficulty (-)')
stat_results(BCI03_no_mod, BCI03_mod, 0-dist,0+dist,max(BCI03_mod)*1.05,1,'greater')
stat_results(CRS02_no_mod, CRS02_mod, 1-dist,1+dist,max(CRS02_no_mod)*1.05,1,'greater')
stat_results(CRS08_no_mod, CRS08_mod, 2-dist,2+dist,max(CRS08_mod)*1.05,1,'greater')

no_mod_plot = axs[2].boxplot([acq_rate_no_mod[0],acq_rate_no_mod[1],acq_rate_no_mod[2]],
                               positions=np.array(np.arange(3))-dist, 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[2].boxplot([acq_rate_mod[0],acq_rate_mod[1],acq_rate_mod[2]],
                               positions=np.array(np.arange(3)+dist), 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
axs[2].set_ylabel('Completion time (s)')
stat_results(acq_rate_no_mod[0], acq_rate_mod[0], 0-dist,0+dist,max(acq_rate_mod[0])*1.1,2,'less')
stat_results(acq_rate_no_mod[1], acq_rate_mod[1], 1-dist,1+dist,max(acq_rate_mod[1])*1.1,2,'less')
stat_results(acq_rate_no_mod[2], acq_rate_mod[2], 2-dist,2+dist,max(acq_rate_mod[2])*1.2,2,'less')

no_mod_plot = axs[3].boxplot([path_efficiency_no_mod[0],path_efficiency_no_mod[1],path_efficiency_no_mod[2]],
                               positions=np.array(np.arange(3))-dist, 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[3].boxplot([path_efficiency_mod[0],path_efficiency_mod[1],path_efficiency_mod[2]],
                               positions=np.array(np.arange(3)+dist), 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
axs[3].set_ylabel('Normalized path length (-)')
stat_results(path_efficiency_no_mod[0], path_efficiency_mod[0], 0-dist,0+dist,max(path_efficiency_no_mod[0])*1.05,3,'greater')
stat_results(path_efficiency_no_mod[1], path_efficiency_mod[1], 1-dist,1+dist,max(path_efficiency_no_mod[1])*1.05,3,'greater')
stat_results(path_efficiency_no_mod[2], path_efficiency_mod[2], 2-dist,2+dist,max(path_efficiency_no_mod[2])*1.05,3,'greater')

no_mod_plot = axs[4].boxplot([angular_error_no_mod[0],angular_error_no_mod[1],angular_error_no_mod[2]],
                               positions=np.array(np.arange(3))-dist, 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[4].boxplot([angular_error_mod[0],angular_error_mod[1],angular_error_mod[2]],
                               positions=np.array(np.arange(3)+dist), 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
axs[4].set_ylabel('Angular error (°)')
stat_results(angular_error_no_mod[0], angular_error_mod[0], 0-dist,0+dist,max(angular_error_no_mod[0])*1.05,4,'greater')
stat_results(angular_error_no_mod[1], angular_error_mod[1], 1-dist,1+dist,max(angular_error_no_mod[1])*1.05,4,'greater')
stat_results(angular_error_no_mod[2], angular_error_mod[2], 2-dist,2+dist,max(angular_error_no_mod[2])*1.05,4,'greater')

no_mod_plot = axs[5].boxplot([variance_deviation_no_mod[0],variance_deviation_no_mod[1],variance_deviation_no_mod[2]],
                               positions=np.array(np.arange(3))-dist, 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[5].boxplot([variance_deviation_mod[0],variance_deviation_mod[1],variance_deviation_mod[2]],
                               positions=np.array(np.arange(3)+dist), 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
axs[5].set_ylabel('Mean deviation (-)')
stat_results(variance_deviation_no_mod[0], variance_deviation_mod[0], 0-dist,0+dist,max(variance_deviation_no_mod[0])*1.05,5,'greater')
stat_results(variance_deviation_no_mod[1], variance_deviation_mod[1], 1-dist,1+dist,max(variance_deviation_no_mod[1])*1.05,5,'greater')
stat_results(variance_deviation_no_mod[2], variance_deviation_mod[2], 2-dist,2+dist,max(variance_deviation_no_mod[2])*1.05,5,'greater')

###############################################################################

for ax in axs:
    ax.set_xticks(np.arange(0, len(ticks)), ticks)
    ax.axvline(x=0.5,linestyle='--',c='k')
    ax.axvline(x=1.5,linestyle='--',c='k')
    ax.axvline(x=2.5,linestyle='--',c='k')
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_xlim(-0.5, 2.6)

# Plot results ################################################################

fig.tight_layout()
plt.savefig('experiment_performance.png', dpi=300)

# Scatter plots ###############################################################

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(percent_correct_no_mod[idx_part],percent_correct_mod[idx_part],label=part)
    axs.axline((0, 0), slope=1, color='black')
    axs.set_aspect('equal', adjustable='box')
axs.set_xlabel('Precent correct (no modulation)')
axs.set_ylabel('Precent correct (modulation)')
fig.legend()
fig.tight_layout()

fig,axs=plt.subplots()
axs.scatter(BCI03_no_mod,BCI03_mod)
axs.scatter(CRS02_no_mod,CRS02_mod)
axs.scatter(CRS08_no_mod,CRS08_mod)
axs.axline((1, 1), slope=1, color='black')
axs.set_aspect('equal', adjustable='box')
fig.tight_layout()

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(acq_rate_no_mod[idx_part],acq_rate_mod[idx_part],label=part)
    axs.axline((1, 1), slope=1, color='black')
    axs.set_aspect('equal', adjustable='box')
fig.legend()
fig.tight_layout()

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(path_efficiency_no_mod[idx_part],path_efficiency_mod[idx_part],label=part)
    axs.axline((1, 1), slope=1, color='black')
    axs.set_aspect('equal', adjustable='box')
fig.tight_layout()

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(angular_error_no_mod[idx_part],angular_error_mod[idx_part],label=part)
    axs.axline((30, 30), slope=1, color='black')
    axs.set_aspect('equal', adjustable='box')
fig.tight_layout()

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(variance_deviation_no_mod[idx_part],variance_deviation_mod[idx_part],label=part)
    axs.axline((0, 0), slope=1, color='black')
    axs.set_aspect('equal', adjustable='box')
fig.tight_layout()

# Swarm plots #################################################################

def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2,y_max,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    # y_max = max([np.mean(no_mod_values),np.mean(mod_values)])*1.1
    if res_stats.pvalue < 0.001:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')

dist = 0.3
ticks = ["C2","P2","P4"]

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(idx_part*np.ones(len(percent_correct_no_mod[idx_part]))-dist,percent_correct_no_mod[idx_part],c='tab:blue')
    axs.scatter(idx_part*np.ones(len(percent_correct_mod[idx_part]))+dist,percent_correct_mod[idx_part],c='tab:orange')
    for i in range(len(percent_correct_no_mod[idx_part])):
        axs.plot([idx_part-dist,idx_part+dist],[percent_correct_no_mod[idx_part][i],percent_correct_mod[idx_part][i]],c='k')
    stat_results(percent_correct_no_mod[idx_part], percent_correct_mod[idx_part], 
                 idx_part-dist,idx_part+dist,110,'less')
plt.xticks(np.arange(0, len(ticks)), ticks)
axs.set_ylabel('Precent correct')
fig.tight_layout()

fig,axs=plt.subplots()
axs.scatter(BCI03_no_mod,BCI03_mod)
axs.scatter(CRS02_no_mod,CRS02_mod)
axs.scatter(CRS08_no_mod,CRS08_mod)
axs.axline((1, 1), slope=1, color='black')
axs.set_aspect('equal', adjustable='box')
fig.tight_layout()

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(idx_part*np.ones(len(acq_rate_no_mod[idx_part]))-dist,acq_rate_no_mod[idx_part],c='tab:blue')
    axs.scatter(idx_part*np.ones(len(acq_rate_mod[idx_part]))+dist,acq_rate_mod[idx_part],c='tab:orange')
    for i in range(len(acq_rate_no_mod[idx_part])):
        axs.plot([idx_part-dist,idx_part+dist],[acq_rate_no_mod[idx_part][i],acq_rate_mod[idx_part][i]],c='k')
fig.tight_layout()

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(idx_part*np.ones(len(path_efficiency_no_mod[idx_part]))-dist,path_efficiency_no_mod[idx_part],c='tab:blue')
    axs.scatter(idx_part*np.ones(len(path_efficiency_mod[idx_part]))+dist,path_efficiency_mod[idx_part],c='tab:orange')
    for i in range(len(path_efficiency_no_mod[idx_part])):
        axs.plot([idx_part-dist,idx_part+dist],[path_efficiency_no_mod[idx_part][i],path_efficiency_mod[idx_part][i]],c='k')
fig.tight_layout()

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(idx_part*np.ones(len(angular_error_no_mod[idx_part]))-dist,angular_error_no_mod[idx_part],c='tab:blue')
    axs.scatter(idx_part*np.ones(len(angular_error_mod[idx_part]))+dist,angular_error_mod[idx_part],c='tab:orange')
    for i in range(len(angular_error_no_mod[idx_part])):
        axs.plot([idx_part-dist,idx_part+dist],[angular_error_no_mod[idx_part][i],angular_error_mod[idx_part][i]],c='k')
fig.tight_layout()

fig,axs=plt.subplots()
for idx_part,part in enumerate(['C2','P2','P4']):
    axs.scatter(idx_part*np.ones(len(variance_deviation_no_mod[idx_part]))-dist,variance_deviation_no_mod[idx_part],c='tab:blue')
    axs.scatter(idx_part*np.ones(len(variance_deviation_mod[idx_part]))+dist,variance_deviation_mod[idx_part],c='tab:orange')
    for i in range(len(variance_deviation_no_mod[idx_part])):
        axs.plot([idx_part-dist,idx_part+dist],[variance_deviation_no_mod[idx_part][i],variance_deviation_mod[idx_part][i]],c='k')
fig.tight_layout()


