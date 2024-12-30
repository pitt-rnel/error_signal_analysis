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
                
            # Distance ########################################################
            
            distance = np.sqrt(kin[:,0]**2+kin[:,1]**2)
            if mod == 0:                
                distance_no_mod[idx_part].append(np.mean(distance))
            elif mod == 1:                
                distance_mod[idx_part].append(np.mean(distance))
                                
# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    y_max = max([np.mean(no_mod_values),np.mean(mod_values)])*1.1
    if res_stats.pvalue < 0.001:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
# Plot results ################################################################

fig,axs=plt.subplots(figsize=(5.8,4.8))
ticks = ['C2', 'P2', 'P4']
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0] 
axs.bar(x1,[np.mean(distance_no_mod[0]),np.mean(distance_no_mod[1]),np.mean(distance_no_mod[2])],
        yerr=[np.std(distance_no_mod[0])/np.sqrt(len(distance_no_mod[0])),
              np.std(distance_no_mod[1])/np.sqrt(len(distance_no_mod[1])),
              np.std(distance_no_mod[2])/np.sqrt(len(distance_no_mod[2]))], width = barWidth, label = "Modulation OFF")
axs.bar(x2,[np.mean(distance_mod[0]),np.mean(distance_mod[1]),np.mean(distance_mod[2])],
        yerr=[np.std(distance_mod[0])/np.sqrt(len(distance_mod[0])),
              np.std(distance_mod[1])/np.sqrt(len(distance_mod[1])),
              np.std(distance_mod[2])/np.sqrt(len(distance_mod[2]))], width = barWidth, label = "Modulation ON")
plt.ylabel('Mean distance to center [-]')
axs.set_xticks([r + barWidth for r in range(len(ticks))],ticks)

stat_results(distance_no_mod[0], distance_mod[0], 0.175,0.525,'greater')
stat_results(distance_no_mod[1], distance_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5,'greater')
stat_results(distance_no_mod[2], distance_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5,'greater')

axs.legend()
fig.tight_layout()

plt.savefig('distance_to_center.png', dpi=200)

# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2, axis_1,axis_2,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    y_max = max([np.mean(no_mod_values),np.mean(mod_values)])*1.1
    if res_stats.pvalue < 0.001:
        axs[axis_1,axis_2].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis_1,axis_2].annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs[axis_1,axis_2].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis_1,axis_2].annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs[axis_1,axis_2].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis_1,axis_2].annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
# Plot results ################################################################
                    
# Plot results ################################################################
matplotlib.rcParams.update({'font.size': 12})

fig, axs = plt.subplots(2, 2,figsize=(6, 6))
ticks = ['C2', 'P2', 'P4']
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0] 

axs[0,0].bar(x1,[np.mean(percent_correct_no_mod[0]),np.mean(percent_correct_no_mod[1]),np.mean(percent_correct_no_mod[2])],
        yerr=[np.std(percent_correct_no_mod[0])/np.sqrt(len(percent_correct_no_mod[0])),
              np.std(percent_correct_no_mod[1])/np.sqrt(len(percent_correct_no_mod[1])),
              np.std(percent_correct_no_mod[2])/np.sqrt(len(percent_correct_no_mod[2]))], width = barWidth)
axs[0,0].bar(x2,[np.mean(percent_correct_mod[0]),np.mean(percent_correct_mod[1]),np.mean(percent_correct_mod[2])],
        yerr=[np.std(percent_correct_mod[0])/np.sqrt(len(percent_correct_mod[0])),
              np.std(percent_correct_mod[1])/np.sqrt(len(percent_correct_mod[1])),
              np.std(percent_correct_mod[2])/np.sqrt(len(percent_correct_mod[2]))], width = barWidth)
axs[0,0].set_ylabel("Percent correct [%]")
axs[0,0].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
# axs[0,0].grid()
axs[0,0].set_xticklabels([])

stat_results(percent_correct_no_mod[0], percent_correct_mod[0], 0.175,0.525, 0,0,'less')
stat_results(percent_correct_no_mod[1], percent_correct_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5, 0,0,'less')
stat_results(percent_correct_no_mod[2], percent_correct_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5, 0,0,'less')

axs[0,1].bar(x1,[np.mean(acq_rate_no_mod[0]),np.mean(acq_rate_no_mod[1]),np.mean(acq_rate_no_mod[2])],
        yerr=[np.std(acq_rate_no_mod[0])/np.sqrt(len(acq_rate_no_mod[0])),
              np.std(acq_rate_no_mod[1])/np.sqrt(len(acq_rate_no_mod[1])),
              np.std(acq_rate_no_mod[2])/np.sqrt(len(acq_rate_no_mod[2]))], width = barWidth)
axs[0,1].bar(x2,[np.mean(acq_rate_mod[0]),np.mean(acq_rate_mod[1]),np.mean(acq_rate_mod[2])],
        yerr=[np.std(acq_rate_mod[0])/np.sqrt(len(acq_rate_mod[0])),
              np.std(acq_rate_mod[1])/np.sqrt(len(acq_rate_mod[1])),
              np.std(acq_rate_mod[2])/np.sqrt(len(acq_rate_mod[2]))], width = barWidth)
axs[0,1].set_ylabel("Acquisition rate [-/s]")
axs[0,1].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
# axs[0,1].grid()
axs[0,1].set_xticklabels([])

stat_results(acq_rate_no_mod[0], acq_rate_mod[0], 0.175,0.525, 0,1,'less')
stat_results(acq_rate_no_mod[1], acq_rate_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5, 0,1,'less')
stat_results(acq_rate_no_mod[2], acq_rate_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5, 0,1,'less')

axs[1,0].bar(x1,[np.mean(path_efficiency_no_mod[0]),np.mean(path_efficiency_no_mod[1]),np.mean(path_efficiency_no_mod[2])],
        yerr=[np.std(path_efficiency_no_mod[0])/np.sqrt(len(path_efficiency_no_mod[0])),
              np.std(path_efficiency_no_mod[1])/np.sqrt(len(path_efficiency_no_mod[1])),
              np.std(path_efficiency_no_mod[2])/np.sqrt(len(path_efficiency_no_mod[2]))], width = barWidth)
axs[1,0].bar(x2,[np.mean(path_efficiency_mod[0]),np.mean(path_efficiency_mod[1]),np.mean(path_efficiency_mod[2])],
        yerr=[np.std(path_efficiency_mod[0])/np.sqrt(len(path_efficiency_mod[0])),
              np.std(path_efficiency_mod[1])/np.sqrt(len(path_efficiency_mod[1])),
              np.std(path_efficiency_mod[2])/np.sqrt(len(path_efficiency_mod[2]))], width = barWidth)
axs[1,0].set_ylabel("Path (in)efficiency [-]")
axs[1,0].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
# axs[1,0].grid()

stat_results(path_efficiency_no_mod[0], path_efficiency_mod[0], 0.175,0.525, 1,0,'greater')
stat_results(path_efficiency_no_mod[1], path_efficiency_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5, 1,0,'greater')
stat_results(path_efficiency_no_mod[2], path_efficiency_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5, 1,0,'greater')

axs[1,1].bar(x1,[np.mean(angular_error_no_mod[0]),np.mean(angular_error_no_mod[1]),np.mean(angular_error_no_mod[2])],
        yerr=[np.std(angular_error_no_mod[0])/np.sqrt(len(angular_error_no_mod[0])),
              np.std(angular_error_no_mod[1])/np.sqrt(len(angular_error_no_mod[1])),
              np.std(angular_error_no_mod[2])/np.sqrt(len(angular_error_no_mod[2]))], width = barWidth,label='w/o correction')
axs[1,1].bar(x2,[np.mean(angular_error_mod[0]),np.mean(angular_error_mod[1]),np.mean(angular_error_mod[2])],
        yerr=[np.std(angular_error_mod[0])/np.sqrt(len(angular_error_mod[0])),
              np.std(angular_error_mod[1])/np.sqrt(len(angular_error_mod[1])),
              np.std(angular_error_mod[2])/np.sqrt(len(angular_error_mod[2]))], width = barWidth,label='With correction')
axs[1,1].set_ylabel("Angular error [°]")
axs[1,1].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
# axs[1,1].grid()

stat_results(angular_error_no_mod[0], angular_error_mod[0], 0.175,0.525, 1,1,'greater')
stat_results(angular_error_no_mod[1], angular_error_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5, 1,1,'greater')
stat_results(angular_error_no_mod[2], angular_error_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5, 1,1,'greater')

fig.tight_layout()

plt.savefig('experiment_performance.png', dpi=200)

# Plot results ################################################################

fig, axs = plt.subplots(2, 2,figsize=(6, 6))
ticks = ['C2', 'P2', 'P4']
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0] 

axs[0,0].bar(x1,[np.mean(cov_trace_no_mod[0]),np.mean(cov_trace_no_mod[1]),np.mean(cov_trace_no_mod[2])],
        yerr=[np.std(cov_trace_no_mod[0])/np.sqrt(len(cov_trace_no_mod[0])),
              np.std(cov_trace_no_mod[1])/np.sqrt(len(cov_trace_no_mod[1])),
              np.std(cov_trace_no_mod[2])/np.sqrt(len(cov_trace_no_mod[2]))], width = barWidth)
axs[0,0].bar(x2,[np.mean(cov_trace_mod[0]),np.mean(cov_trace_mod[1]),np.mean(cov_trace_mod[2])],
        yerr=[np.std(cov_trace_mod[0])/np.sqrt(len(cov_trace_mod[0])),
              np.std(cov_trace_mod[1])/np.sqrt(len(cov_trace_mod[1])),
              np.std(cov_trace_mod[2])/np.sqrt(len(cov_trace_mod[2]))], width = barWidth)
axs[0,0].set_ylabel("Covariance trace [-]")
axs[0,0].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
# axs[0,0].grid()
axs[0,0].set_xticklabels([])

stat_results(cov_trace_no_mod[0], cov_trace_mod[0], 0.175,0.525, 0,0,'greater')
stat_results(cov_trace_no_mod[1], cov_trace_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5, 0,0,'greater')
stat_results(cov_trace_no_mod[2], cov_trace_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5, 0,0,'greater')

cov_det_no_mod[0] = [i * 10000 for i in cov_det_no_mod[0]]
cov_det_mod[0] = [i * 10000 for i in cov_det_mod[0]]
cov_det_no_mod[1] = [i * 10000 for i in cov_det_no_mod[1]]
cov_det_mod[1] = [i * 10000 for i in cov_det_mod[1]]
cov_det_no_mod[2] = [i * 10000 for i in cov_det_no_mod[2]]
cov_det_mod[2] = [i * 10000 for i in cov_det_mod[2]]

axs[0,1].bar(x1,[np.mean(cov_det_no_mod[0]),np.mean(cov_det_no_mod[1]),np.mean(cov_det_no_mod[2])],
        yerr=[np.std(cov_det_no_mod[0])/np.sqrt(len(cov_det_no_mod[0])),
              np.std(cov_det_no_mod[1])/np.sqrt(len(cov_det_no_mod[1])),
              np.std(cov_det_no_mod[2])/np.sqrt(len(cov_det_no_mod[2]))], width = barWidth)
axs[0,1].bar(x2,[np.mean(cov_det_mod[0]),np.mean(cov_det_mod[1]),np.mean(cov_det_mod[2])],
        yerr=[np.std(cov_det_mod[0])/np.sqrt(len(cov_det_mod[0])),
              np.std(cov_det_mod[1])/np.sqrt(len(cov_det_mod[1])),
              np.std(cov_det_mod[2])/np.sqrt(len(cov_det_mod[2]))], width = barWidth)
axs[0,1].set_ylabel("Covariance det. [-]")
axs[0,1].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
axs[0,1].set_xticklabels([])
# axs[0,1].grid()

stat_results(cov_det_no_mod[0], cov_det_mod[0], 0.175,0.525, 0,1,'greater')
stat_results(cov_det_no_mod[1], cov_det_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5, 0,1,'greater')
stat_results(cov_det_no_mod[2], cov_det_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5, 0,1,'greater')

axs[1,0].bar(x1,[np.mean(max_deviation_no_mod[0]),np.mean(max_deviation_no_mod[1]),np.mean(max_deviation_no_mod[2])],
        yerr=[np.std(max_deviation_no_mod[0])/np.sqrt(len(max_deviation_no_mod[0])),
              np.std(max_deviation_no_mod[1])/np.sqrt(len(max_deviation_no_mod[1])),
              np.std(max_deviation_no_mod[2])/np.sqrt(len(max_deviation_no_mod[2]))], width = barWidth)
axs[1,0].bar(x2,[np.mean(max_deviation_mod[0]),np.mean(max_deviation_mod[1]),np.mean(max_deviation_mod[2])],
        yerr=[np.std(max_deviation_mod[0])/np.sqrt(len(max_deviation_mod[0])),
              np.std(max_deviation_mod[1])/np.sqrt(len(max_deviation_mod[1])),
              np.std(max_deviation_mod[2])/np.sqrt(len(max_deviation_mod[2]))], width = barWidth)
axs[1,0].set_ylabel("Max. deviation [-]")
axs[1,0].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
# axs[1,0].grid()

stat_results(max_deviation_no_mod[0], max_deviation_mod[0], 0.175,0.525, 1,0,'greater')
stat_results(max_deviation_no_mod[1], max_deviation_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5, 1,0,'greater')
stat_results(max_deviation_no_mod[2], max_deviation_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5, 1,0,'greater')

axs[1,1].bar(x1,[np.mean(variance_deviation_no_mod[0]),np.mean(variance_deviation_no_mod[1]),np.mean(variance_deviation_no_mod[2])],
        yerr=[np.std(variance_deviation_no_mod[0])/np.sqrt(len(variance_deviation_no_mod[0])),
              np.std(variance_deviation_no_mod[1])/np.sqrt(len(variance_deviation_no_mod[1])),
              np.std(variance_deviation_no_mod[2])/np.sqrt(len(variance_deviation_no_mod[2]))], width = barWidth,label='w/o correction')
axs[1,1].bar(x2,[np.mean(variance_deviation_mod[0]),np.mean(variance_deviation_mod[1]),np.mean(variance_deviation_mod[2])],
        yerr=[np.std(variance_deviation_mod[0])/np.sqrt(len(variance_deviation_mod[0])),
              np.std(variance_deviation_mod[1])/np.sqrt(len(variance_deviation_mod[1])),
              np.std(variance_deviation_mod[2])/np.sqrt(len(variance_deviation_mod[2]))], width = barWidth,label='With correction')
axs[1,1].set_ylabel("Mean deviation [-]")
axs[1,1].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
# axs[1,1].grid()

stat_results(variance_deviation_no_mod[0], variance_deviation_mod[0], 0.175,0.525, 1,1,'greater')
stat_results(variance_deviation_no_mod[1], variance_deviation_mod[1], 1.35-0.35*0.5,1.35+0.35*0.5, 1,1,'greater')
stat_results(variance_deviation_no_mod[2], variance_deviation_mod[2], 2.35-0.35*0.5,2.35+0.35*0.5, 1,1,'greater')

fig.tight_layout()
    
plt.savefig('experiment_performance2.png', dpi=200)
