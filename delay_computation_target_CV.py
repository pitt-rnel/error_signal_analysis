# -*- coding: utf-8 -*-
"""
Created on Thu Sep 11 16:49:26 2025

@author: camille
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from sklearn.decomposition import FactorAnalysis
from sklearn.naive_bayes import GaussianNB
from tqdm import tqdm
from scipy import stats
import matplotlib
# %matplotlib qt

font = {'family' : 'normal',
        'size'   : 15}
matplotlib.rc('font', **font)

# Parameters ##################################################################

file_names_CRS02b = [
    'CRS02_1849_5_data.mat', 
    'CRS02_1849_13_data.mat',####### XXX
    'CRS02_1858_9_data.mat',#######
    'CRS02_1865_3_data.mat',#######
    'CRS02_1877_5_data.mat',#######
    'CRS02_1883_3_data.mat',
    'CRS02_1883_6_data.mat',####### XXX
    'CRS02_1906_5_data.mat',
    'CRS02_1935_7_data.mat',####### XXX
    'CRS02_1959_5_data.mat',####### XXX
    'CRS02_1961_7_data.mat',####### EEG
    'CRS02_2007_10_data.mat',#######
    'CRS02_2028_3_data.mat',
    'CRS02_2030_8_data.mat',
    'CRS02_2041_5_data.mat',####### XXX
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
    'CRS08_22H_4_data.mat', #####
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

# Pre-error window length
d = 4
# Delay between data and behavior
dd = d
# Length of windows to be analyzed
D = 4
# Threshold
nu = 0.02

def target_idx_id(targ_pos):
    if np.all(targ_pos == [0.0,0.2]):
        return 0
    elif np.all(targ_pos == [0.14,0.14]):
        return 1
    elif np.all(targ_pos == [0.2,0.0]):
        return 2
    elif np.all(targ_pos == [-0.14,0.14]):
        return 3
    elif np.all(targ_pos == [-0.2,0.0]):
        return 4
    elif np.all(targ_pos == [-0.14,-0.14]):
        return 5
    elif np.all(targ_pos == [0.0,-0.2]):
        return 6
    elif np.all(targ_pos == [0.14,-0.14]):
        return 7

# Data reading ################################################################

delay_normal = {}
delay_improved = {}
accuracies_normal = {}
accuracies_improved = {}
chance_levels = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    delay_normal[file_names_idx] = []
    delay_improved[file_names_idx] = []
    accuracies_normal[file_names_idx] = []
    accuracies_improved[file_names_idx] = []
    chance_levels[file_names_idx] = []

    for file_name_idx, file_name in enumerate(tqdm(file_names)):
    
        if "BCI03" in file_name:
            dir_path = pathlib.Path(os.getcwd(),"Data_Chicago",file_name)
        else:
            dir_path = pathlib.Path(os.getcwd(),"Data",file_name)
        mat = scipy.io.loadmat(dir_path.__str__())
        frm = mat["frm"]
        kin = mat["kin"]
        targ_pos = mat["targ_pos"]
        phase = mat["phase"][0]
        phase_name = mat["phase_name"][0]
        phase_change_idx = np.where(np.diff(phase) != 0)[0]
        
        # Distance computation ########################################################
            
        distance = np.zeros((kin.shape[0],2))
        for i in range(kin.shape[0]):
            distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
        abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)
        
        # Epochs definition ###########################################################
        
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
        
        idx_switch_red = [i for i in range(len(idx_error)-1) if np.diff(idx_error)[i] > 1]
        idx_switch_red.insert(0,0)
        
        # Removal of silent electrodes ################################################

        idx_to_be_removed = np.where((frm>0).sum(axis=0)<0.05*frm.shape[0])     
        frm = np.delete(frm,idx_to_be_removed,1)
                        
        # Batching ####################################################################
        
        targ_indexes = []
        y = []
        idx_plot = []
        for i in range(round(len(types)/D)):
            if np.all(types[(i*D):((i+1)*D)] == -1):
                y.append(-1)
                idx_plot.append(i*D)
                targ_indexes.append(target_idx_id(targ_pos[i*D,:]))
            elif np.all(types[(i*D):((i+1)*D)] == 2):
                y.append(2)
                idx_plot.append(i*D)
                targ_indexes.append(target_idx_id(targ_pos[i*D,:]))
       
        targ_indexes = np.array(targ_indexes)
        y = np.array(y)
        idx_plot = np.array(idx_plot)
        
        # Dim reduction ###########################################################
        
        transformer = FactorAnalysis(n_components=20)
        transformer.fit(frm)
        frm_ = transformer.transform(frm)
    
        # CV Bayes ####################################################################
        
        X_r_global_normal = []
        idx_test_global_normal = np.empty(0,dtype=int)
        X_r_global_improved = []
        idx_test_global_improved = np.empty(0,dtype=int)
        
        X_normal = []
        X_improved = []
        
        for i in range(round(len(types)/D)):
            if np.all(types[(i*D):((i+1)*D)] == -1):
                X_improved.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
                X_normal.append((frm_[(i*D):((i+1)*D),:]).reshape(D*frm_.shape[1]))
            elif np.all(types[(i*D):((i+1)*D)] == 2):
                X_improved.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
                X_normal.append((frm_[(i*D):((i+1)*D),:]).reshape(D*frm_.shape[1]))
                
        X_improved = np.array(X_improved)
        X_normal = np.array(X_normal)
        
        
        
        # kf = KFold(n_splits=K)
        
        sum_total_normal = 0
        sum_correct_normal = 0
        sum_total_improved = 0
        sum_correct_improved = 0
        
        for i_ in range(8):

            idx_train = np.where(targ_indexes != i_)[0]
            idx_test = np.where(targ_indexes == i_)[0]
            
            gnb = GaussianNB(priors=[len(np.where(y == -1)[0])/len(y),len(np.where(y == 2)[0])/len(y)])
            
            # Normal ########################################################
            X_train = X_normal[idx_train]
            y_train = y[idx_train]
            y_train[y_train==-1]=0
            y_train[y_train==2]=1
            
            gnb.fit(X_train, y_train)
            c = gnb.predict_proba(X_normal[idx_test])
            X_r = np.zeros(len(idx_test))
            for i in range(len(idx_test)):
                if c[i,1] > nu:
                    X_r[i] = 1
                            
            y_test = y[idx_test]
            y_test[y_test==-1]=0
            y_test[y_test==2]=1
            
            sum_total_normal += len(y_test)
            sum_correct_normal += len(np.where(X_r == y_test)[0])
            
            X_r_global_normal = np.hstack((X_r_global_normal,X_r)) 
            idx_test_global_normal = np.hstack((idx_test_global_normal,idx_test)) 
 
            # Improved ########################################################
            X_train = X_improved[idx_train]
            y_train = y[idx_train]
            y_train[y_train==-1]=0
            y_train[y_train==2]=1
            
            gnb.fit(X_train, y_train)
            c = gnb.predict_proba(X_improved[idx_test])
            X_r = np.zeros(len(idx_test))
            for i in range(len(idx_test)):
                if c[i,1] > nu:
                    X_r[i] = 1
                            
            y_test = y[idx_test]
            y_test[y_test==-1]=0
            y_test[y_test==2]=1
            
            sum_total_improved += len(y_test)
            sum_correct_improved += len(np.where(X_r == y_test)[0])
            
            X_r_global_improved = np.hstack((X_r_global_improved,X_r)) 
            idx_test_global_improved = np.hstack((idx_test_global_improved,idx_test)) 
            
        accuracies_improved[file_names_idx].append(sum_correct_improved/sum_total_improved)
        accuracies_normal[file_names_idx].append(sum_correct_normal/sum_total_normal)
        chance_level = max([(y == np.repeat(-1,len(y))).sum()/len(y),
                            (y == np.repeat(2,len(y))).sum()/len(y)])
        chance_levels[file_names_idx].append(chance_level)    
            
        idx_thr_normal = np.where(X_r_global_normal ==0)[0]
        idx_thr_improved = np.where(X_r_global_improved ==0)[0]

        delay = []
        for i in range(len(idx_switch_red)-1):
                correct_detection_idx = np.where((idx_plot[idx_test_global_normal[idx_thr_normal]] >= idx_error[idx_switch_red[i]+1])&
                                                 (idx_plot[idx_test_global_normal[idx_thr_normal]] <= idx_error[idx_switch_red[i+1]]))[0]
                if len(correct_detection_idx) > 0:
                    delay.append(idx_plot[idx_test_global_normal[idx_thr_normal]][correct_detection_idx[0]]/50 - idx_error[idx_switch_red[i]+1]/50 + dd/50)
        delay_normal[file_names_idx].append(np.mean(delay))
        delay = []
        for i in range(len(idx_switch_red)-1):
                correct_detection_idx = np.where((idx_plot[idx_test_global_improved[idx_thr_improved]] >= idx_error[idx_switch_red[i]+1])&
                                                 (idx_plot[idx_test_global_improved[idx_thr_improved]] <= idx_error[idx_switch_red[i+1]]))[0]
                if len(correct_detection_idx) > 0:
                    delay.append(idx_plot[idx_test_global_improved[idx_thr_improved]][correct_detection_idx[0]]/50 - idx_error[idx_switch_red[i]+1]/50)
        delay_improved[file_names_idx].append(np.mean(delay))  

# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    y_max = max([max(no_mod_values),max(mod_values)])*1.1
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

matplotlib.rcParams.update({'font.size': 18})

dist = 0.15
fig,axs=plt.subplots(figsize=(6.4,4))

ticks = ['C2','P2', 'P3', 'P4']
plot1 = plt.boxplot([delay_normal[0],delay_normal[1],delay_normal[2],delay_normal[3]],
                               positions=np.array(np.arange(4))-dist, 
                               widths=0.25,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
plot2 = plt.boxplot([delay_improved[0],delay_improved[1],delay_improved[2],delay_improved[3]],
                               positions=np.array(np.arange(4))+dist,  
                               widths=0.25,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
for patch in plot1['boxes']:
    patch.set_facecolor("tab:blue")
for patch in plot2['boxes']:
    patch.set_facecolor("tab:orange")
plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Detection delay (s)')
# plt.grid()
axs.legend([plot1["boxes"][0], plot2["boxes"][0]], ['Error only', 'Error + Pre-error'], loc='lower left')
axs.spines[['right', 'top']].set_visible(False)
stat_results(delay_normal[0], delay_improved[0], 0-dist,0+dist, 'greater')
stat_results(delay_normal[1], delay_improved[1], 1-dist,1+dist, 'greater')
stat_results(delay_normal[2], delay_improved[2], 2-dist,2+dist, 'greater')
stat_results(delay_normal[3], delay_improved[3], 3-dist,3+dist, 'greater')
axs.spines[['right', 'top']].set_visible(False)
plt.axvline(x=0.5,linestyle='--',c='k')
plt.axvline(x=1.5,linestyle='--',c='k')
plt.axvline(x=2.5,linestyle='--',c='k')
fig.tight_layout()
plt.savefig('detection_delay_target_CV.svg', dpi=300)

# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2,alt,y_max):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    # y_max = max([max(no_mod_values),max(mod_values)])*1.1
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

dist = 0.25
fig,axs=plt.subplots(figsize=(6.4,4))
plot1 = plt.boxplot([chance_levels[0],chance_levels[1],chance_levels[2],chance_levels[3]],
                               positions=np.array(np.arange(4))-dist, 
                               widths=0.2,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
plot2 = plt.boxplot([accuracies_normal[0],accuracies_normal[1],accuracies_normal[2],accuracies_normal[3]],
                               positions=np.array(np.arange(4)),  
                               widths=0.2,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
plot3 = plt.boxplot([accuracies_improved[0],accuracies_improved[1],accuracies_improved[2],accuracies_improved[3]],
                               positions=np.array(np.arange(4))+dist,  
                               widths=0.2,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))

for patch in plot1['boxes']:
    patch.set_facecolor("gainsboro")
for patch in plot2['boxes']:
    patch.set_facecolor("tab:blue")
for patch in plot3['boxes']:
    patch.set_facecolor("tab:orange")
    
plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Classification accuracy (-)')
axs.legend([plot1["boxes"][0], plot2["boxes"][0], plot3["boxes"][0]], ['Chance level', 'Error only', 'Error + Pre-error'], loc='lower right')
axs.spines[['right', 'top']].set_visible(False)

stat_results(chance_levels[0], accuracies_normal[0], 0-dist,0, 'less', 0.67)
stat_results(chance_levels[1], accuracies_normal[1], 1-dist,1, 'less', 0.77)
stat_results(chance_levels[2], accuracies_normal[2], 2-dist,2, 'less', 0.81)
stat_results(chance_levels[3], accuracies_normal[3], 3-dist,3, 'less', 0.87)

stat_results(chance_levels[0], accuracies_improved[0], 0-dist,0+dist, 'less', 0.7)
stat_results(chance_levels[1], accuracies_improved[1], 1-dist,1+dist, 'less', 0.8)
stat_results(chance_levels[2], accuracies_improved[2], 2-dist,2+dist, 'less', 0.84)
stat_results(chance_levels[3], accuracies_improved[3], 3-dist,3+dist, 'less', 0.9)

# stat_results(accuracies_normal[0], accuracies_improved[0], 0,0+dist, 'two-sided', 0.67)
# stat_results(accuracies_normal[1], accuracies_improved[1], 1,1+dist, 'two-sided', 0.77)
# stat_results(accuracies_normal[2], accuracies_improved[2], 2,2+dist, 'two-sided', 0.82)
# stat_results(accuracies_normal[3], accuracies_improved[3], 3,3+dist, 'two-sided', 0.87)

axs.spines[['right', 'top']].set_visible(False)
plt.axvline(x=0.5,linestyle='--',c='k')
plt.axvline(x=1.5,linestyle='--',c='k')
plt.axvline(x=2.5,linestyle='--',c='k')
axs.set_xlim(-0.5, 3.5)
fig.tight_layout()
plt.savefig('classification_target_CV.svg', dpi=300)