# -*- coding: utf-8 -*-
"""
Created on Mon Jun 17 08:56:48 2024

@author: CAG329
"""

# Analysis of the performances during the Helicopter Rescue task.

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
from scipy import stats
import matplotlib.pyplot as plt
# %matplotlib qt

# import matplotlib
# font = {'family' : 'normal',
#         'size'   : 17}
# matplotlib.rc('font', **font)

# Parameters ##################################################################

file_names_CRS02b_no_mod = [
      'CRS02_2184_6_data.mat',
      'CRS02_2184_8_data.mat',
      'CRS02_2187_6_data.mat',
      'CRS02_2187_8_data.mat',
 ]

file_names_CRS02b_mod = [
      'CRS02_2184_7_data.mat',
      'CRS02_2187_7_data.mat',
      'CRS02_2187_9_data.mat',
  ]

file_names_CRS02b = [file_names_CRS02b_no_mod,file_names_CRS02b_mod]

# Sampling frequency [Hz]
f = 50
# Ideal path length 
d = 0.2

# Distance between cursor and ideal path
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

for idx_part, part in enumerate([file_names_CRS02b]):
    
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
                if phase_name[phase[i+1]-1][0] == 'Reach' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Click':
                    idx_reach_start.append(phase_change_idx[i_])
                    idx_reach_end.append(phase_change_idx[i_+1])
            for i_,i in enumerate(phase_change_idx[:-1]):
                if phase_name[phase[i+1]-1][0] == 'Center' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Release':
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
                position = kin[(idx_reach_start[i]+1):idx_reach_end[i],:]
                target = targ_pos[(idx_reach_start[i]+1):idx_reach_end[i],[1,0]]
                distance = np.concatenate((distance,lineseg_dists(position, target, np.zeros(target.shape))))
            for i in range(len(idx_center_start)):
                position = kin[idx_center_start[i]:idx_center_end[i],:]
                target = np.stack((targ_pos[(idx_reach_start[i]+1),[1,0]],)*position.shape[0],axis=0)
                distance = np.concatenate((distance,lineseg_dists(position, target, np.zeros(target.shape))))

            if mod == 0:                
                max_deviation_no_mod[idx_part].append(np.max(distance))
                variance_deviation_no_mod[idx_part].append(np.mean(distance))
            elif mod == 1:                
                max_deviation_mod[idx_part].append(np.max(distance))
                variance_deviation_mod[idx_part].append(np.mean(distance))
                
# Reported difficulty #########################################################

diff_no_mod = [2,2.5,2.5,2]
diff_mod = [1,1.5,1.5]
                           
# Plot results ################################################################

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

# matplotlib.rcParams.update({'font.size': 12})

fig, axs = plt.subplots(1, 2,figsize=(6, 3))
ticks = ['P2']
barWidth = 0.35
dist = 0.25

no_mod_plot = axs[0].boxplot(acq_rate_no_mod[0],
                               positions=[0-dist], 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[0].boxplot(acq_rate_mod[0],
                               positions=[0+dist], 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
# axs[0].legend([no_mod_plot["boxes"][0], 
#             mod_plot["boxes"][0]], 
#             ['Mod. OFF', 'Mod. ON'], 
#             loc='upper left')
axs[0].set_ylabel("Completion time (s)")
stat_results(acq_rate_no_mod[0], acq_rate_mod[0], 0-dist,0+dist,max(acq_rate_no_mod[0])*1.05,0,'greater')
axs[0].spines[['right', 'top']].set_visible(False)
axs[0].set_xticks(np.arange(0, len(ticks)), ticks)

no_mod_plot = axs[1].boxplot(diff_no_mod,
                               positions=[0-dist], 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[1].boxplot(diff_mod,
                               positions=[0+dist], 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
# axs[0].legend([no_mod_plot["boxes"][0], 
#             mod_plot["boxes"][0]], 
#             ['Mod. OFF', 'Mod. ON'], 
#             loc='upper left')
axs[1].set_ylabel("Reported difficulty (-)")
stat_results(diff_no_mod, diff_mod, 0-dist,0+dist,max(diff_no_mod)*1.05,1,'greater')
axs[1].spines[['right', 'top']].set_visible(False)
axs[1].set_xticks(np.arange(0, len(ticks)), ticks)

fig.tight_layout()

plt.savefig('experiment_performanceHR.png', dpi=300)

# Plot results ################################################################

# matplotlib.rcParams.update({'font.size': 12})

fig, axs = plt.subplots(1, 8,figsize=(15, 3))
ticks = ['P2']
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0] 

axs[0].bar(x1,[np.mean(percent_correct_no_mod[0])],
        yerr=[np.std(percent_correct_no_mod[0])/np.sqrt(len(percent_correct_no_mod[0]))], width = barWidth, label = "Modulation OFF")
axs[0].bar(x2,[np.mean(percent_correct_mod[0])],
        yerr=[np.std(percent_correct_mod[0])/np.sqrt(len(percent_correct_mod[0]))], width = barWidth, label = "Modulation ON")
axs[0].set_ylabel("Percent correct [%]")
axs[0].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

axs[1].bar(x1,[np.mean(acq_rate_no_mod[0])],
        yerr=[np.std(acq_rate_no_mod[0])/np.sqrt(len(acq_rate_no_mod[0]))], width = barWidth, label = "Modulation OFF")
axs[1].bar(x2,[np.mean(acq_rate_mod[0])],
        yerr=[np.std(acq_rate_mod[0])/np.sqrt(len(acq_rate_mod[0]))], width = barWidth, label = "Modulation ON")
axs[1].set_ylabel("Acquisition rate [-/s]")
axs[1].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

axs[2].bar(x1,[np.mean(path_efficiency_no_mod[0])],
        yerr=[np.std(path_efficiency_no_mod[0])/np.sqrt(len(path_efficiency_no_mod[0]))], width = barWidth, label = "Modulation OFF")
axs[2].bar(x2,[np.mean(path_efficiency_mod[0])],
        yerr=[np.std(path_efficiency_mod[0])/np.sqrt(len(path_efficiency_mod[0]))], width = barWidth, label = "Modulation ON")
axs[2].set_ylabel("Path (in)efficiency [-]")
axs[2].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

axs[3].bar(x1,[np.mean(angular_error_no_mod[0])],
        yerr=[np.std(angular_error_no_mod[0])/np.sqrt(len(angular_error_no_mod[0]))], width = barWidth, label = "Modulation OFF")
axs[3].bar(x2,[np.mean(angular_error_mod[0])],
        yerr=[np.std(angular_error_mod[0])/np.sqrt(len(angular_error_mod[0]))], width = barWidth, label = "Modulation ON")
axs[3].set_ylabel("Angular error [°]")
axs[3].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

axs[4].bar(x1,[np.mean(cov_trace_no_mod[0])],
        yerr=[np.std(cov_trace_no_mod[0])/np.sqrt(len(cov_trace_no_mod[0]))], width = barWidth, label = "Modulation OFF")
axs[4].bar(x2,[np.mean(cov_trace_mod[0])],
        yerr=[np.std(cov_trace_mod[0])/np.sqrt(len(cov_trace_mod[0]))], width = barWidth, label = "Modulation ON")
axs[4].set_ylabel("Covariance trace [-]")
axs[4].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

axs[5].bar(x1,[np.mean(cov_det_no_mod[0])],
        yerr=[np.std(cov_det_no_mod[0])/np.sqrt(len(cov_det_no_mod[0]))], width = barWidth, label = "Modulation OFF")
axs[5].bar(x2,[np.mean(cov_det_mod[0])],
        yerr=[np.std(cov_det_mod[0])/np.sqrt(len(cov_det_mod[0]))], width = barWidth, label = "Modulation ON")
axs[5].set_ylabel("Covariance det. [-]")
axs[5].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

axs[6].bar(x1,[np.mean(max_deviation_no_mod[0])],
        yerr=[np.std(max_deviation_no_mod[0])/np.sqrt(len(max_deviation_no_mod[0]))], width = barWidth, label = "Modulation OFF")
axs[6].bar(x2,[np.mean(max_deviation_mod[0])],
        yerr=[np.std(max_deviation_mod[0])/np.sqrt(len(max_deviation_mod[0]))], width = barWidth, label = "Modulation ON")
axs[6].set_ylabel("Max. deviation [-]")
axs[6].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

axs[7].bar(x1,[np.mean(variance_deviation_no_mod[0])],
        yerr=[np.std(variance_deviation_no_mod[0])/np.sqrt(len(variance_deviation_no_mod[0]))], width = barWidth, label = "Modulation OFF")
axs[7].bar(x2,[np.mean(variance_deviation_mod[0])],
        yerr=[np.std(variance_deviation_mod[0])/np.sqrt(len(variance_deviation_mod[0]))], width = barWidth, label = "Modulation ON")
axs[7].set_ylabel("Mean deviation [-]")
axs[7].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

fig.tight_layout()

# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2, axis_1,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    y_max = max([np.mean(no_mod_values),np.mean(mod_values)])*1.1
    if res_stats.pvalue < 0.001:
        axs[axis_1].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis_1].annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs[axis_1].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis_1].annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs[axis_1].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis_1].annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
stat_results(percent_correct_no_mod[0], percent_correct_mod[0], 0.175,0.525, 0,'less')
stat_results(acq_rate_no_mod[0], acq_rate_mod[0], 0.175,0.525, 1,'less')
stat_results(path_efficiency_no_mod[0], path_efficiency_mod[0], 0.175,0.525, 2,'greater')
stat_results(angular_error_no_mod[0], angular_error_mod[0], 0.175,0.525, 3,'greater')
stat_results(cov_trace_no_mod[0], cov_trace_mod[0], 0.175,0.525, 4,'greater')
stat_results(cov_det_no_mod[0], cov_det_mod[0], 0.175,0.525, 5,'greater')
stat_results(max_deviation_no_mod[0], max_deviation_mod[0], 0.175,0.525, 6,'greater')
stat_results(variance_deviation_no_mod[0], variance_deviation_mod[0], 0.175,0.525, 7,'greater')

plt.savefig('experiment_performanceHR2.png', dpi=200)










