# -*- coding: utf-8 -*-
"""
Created on Mon Jul  8 14:32:15 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.decomposition import FactorAnalysis
from sklearn.naive_bayes import GaussianNB
from tqdm import tqdm
from scipy import stats
import matplotlib
# %matplotlib qt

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

# Delay between data and behavior
d = 10
# Length of windows to be analyzed
D = 10
# K_fold
K = 8
# Plotting parameter
alpha = 0.5
nu = 0.02

# Data reading ################################################################

accuracies = {}
chance_levels = {}
ang_error_detected = {}
ang_error_not_detected = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    accuracies[file_names_idx] = []
    chance_levels[file_names_idx] = []
    ang_error_detected[file_names_idx] = []
    ang_error_not_detected[file_names_idx] = []

    for file_name_idx, file_name in enumerate(tqdm(file_names)):
    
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
        phase_change_idx = np.where(np.diff(phase) != 0)[0]
        
        # Distance computation ########################################################
            
        distance = np.zeros((kin.shape[0],2))
        for i in range(kin.shape[0]):
            distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
        abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)
        
        # Computation of angular error ###############################################
        
        angular_error = []
        alpha = np.diff(kin,axis=0)
        beta = -np.array([kin[:,0] - targ_pos[:,1],kin[:,1] - targ_pos[:,0]])[:,1:].T
        for j in range(alpha.shape[0]):
            angular_error.append(np.arccos((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))*180/np.pi)
        angular_error = np.array(angular_error)
        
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
        
        # Removal of silent electrodes ################################################

        idx_to_be_removed = np.where((frm>0).sum(axis=0)<0.05*frm.shape[0])     
        frm = np.delete(frm,idx_to_be_removed,1)
                        
        # Batching ####################################################################
        
        y = []
        idx_plot = []
        for i in range(round(len(types)/D)):
            if np.all(types[(i*D):((i+1)*D)] == -1):
                y.append(-1)
                idx_plot.append(i*D)
            # elif np.all(types[(i*D):((i+1)*D)] == 1):
            #     y.append(-1)
            #     idx_plot.append(i*D)
            elif np.all(types[(i*D):((i+1)*D)] == 2):
                y.append(2)
                idx_plot.append(i*D)
                
        y = np.array(y)
        idx_plot = np.array(idx_plot)
        
        # Dim reduction ###########################################################
        
        transformer = FactorAnalysis(n_components=20)
        transformer.fit(frm)
        frm_ = transformer.transform(frm)
    
        # CV Bayes ####################################################################
        
        sum_total = 0
        sum_correct = 0
        ang_error_detected_temp = []
        ang_error_not_detected_temp = []
        kf = KFold(n_splits=K,shuffle=True,random_state=2)
        
        for i_, (idx_train, idx_test) in enumerate(kf.split(y)):
            X = []
        
            # Dim reduction ###########################################################
            
            # idx_test_lda = np.arange(idx_plot[idx_test][0],idx_plot[idx_test][-1]+D)
            # idx_train_lda = [i for i in range(frm.shape[0]) if i not in idx_test_lda]
          
            # transformer = FactorAnalysis(n_components=20)
            # transformer.fit(frm[idx_train_lda,:])
            # frm_ = transformer.transform(frm)
            
            ###########################################################
                
            for i in range(round(len(types)/D)):
                if np.all(types[(i*D):((i+1)*D)] == -1):
                    X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
                # elif np.all(types[(i*D):((i+1)*D)] == 1):
                #     X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
                elif np.all(types[(i*D):((i+1)*D)] == 2):
                    X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
            
            # for i in range(round(len(types)/D)):
            #     if np.all(types[(i*D):((i+1)*D)] == -1):
            #         X.append((frm_[(i*D):((i+1)*D),:]).reshape(D*frm_.shape[1]))
            #     elif np.all(types[(i*D):((i+1)*D)] == 1):
            #         X.append((frm_[(i*D):((i+1)*D),:]).reshape(D*frm_.shape[1]))
            #     elif np.all(types[(i*D):((i+1)*D)] == 2):
            #         X.append((frm_[(i*D):((i+1)*D),:]).reshape(D*frm_.shape[1]))
                
            X = np.array(X)
            
            gnb = GaussianNB(priors=[len(np.where(y == -1)[0])/len(y),len(np.where(y == 2)[0])/len(y)])
            
            X_train = X[idx_train]
            y_train = y[idx_train]
            y_train[y_train==-1]=0
            y_train[y_train==2]=1
            
            gnb.fit(X_train, y_train)
            c = gnb.predict_proba(X[idx_test])
            X_r = np.zeros(len(idx_test))
            for i in range(len(idx_test)):
                if c[i,1] > nu:
                    X_r[i] = 1
                            
            y_test = y[idx_test]
            y_test[y_test==-1]=0
            y_test[y_test==2]=1
            sum_total += len(y_test)
            sum_correct += len(np.where(X_r == y_test)[0])
            
            ang_error_detected_temp.append(angular_error[idx_plot[idx_test[np.where(X_r ==0)[0]]]])
            ang_error_not_detected_temp.append(angular_error[idx_plot[idx_test[np.where(X_r ==1)[0]]]])
                
        # Classification results ######################################################
        
        accuracies[file_names_idx].append(sum_correct/sum_total)
        chance_level = max([(y == np.repeat(-1,len(y))).sum()/len(y),
                            (y == np.repeat(2,len(y))).sum()/len(y)])
        chance_levels[file_names_idx].append(chance_level)
        ang_error_detected[file_names_idx].append(np.mean(np.hstack(ang_error_detected_temp)))
        ang_error_not_detected[file_names_idx].append(np.mean(np.hstack(ang_error_not_detected_temp)))
        
# Plot results ################################################################

matplotlib.rcParams.update({'font.size': 13})
fig, axs = plt.subplots(1, 2)
ticks = ['C2','P2', 'P3', 'P4']
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0] 

axs[0].bar(x1,[np.mean(chance_levels[0]),np.mean(chance_levels[1]),np.mean(chance_levels[2]),np.mean(chance_levels[3])],
        yerr=[np.std(chance_levels[0])/np.sqrt(len(chance_levels[0])),
              np.std(chance_levels[1])/np.sqrt(len(chance_levels[1])),
              np.std(chance_levels[2])/np.sqrt(len(chance_levels[2])),
              np.std(chance_levels[3])/np.sqrt(len(chance_levels[3]))], width = barWidth)
axs[0].bar(x2,[np.mean(accuracies[0]),np.mean(accuracies[1]),np.mean(accuracies[2]),np.mean(accuracies[3])],
        yerr=[np.std(accuracies[0])/np.sqrt(len(accuracies[0])),
              np.std(accuracies[1])/np.sqrt(len(accuracies[1])),
              np.std(accuracies[2])/np.sqrt(len(accuracies[2])),
              np.std(accuracies[3])/np.sqrt(len(accuracies[3]))], width = barWidth)
axs[0].set_ylabel("Classification accuracy [-]")
axs[0].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

axs[1].bar(x1,[np.mean(ang_error_not_detected[0]),np.mean(ang_error_not_detected[1]),np.mean(ang_error_not_detected[2]),np.mean(ang_error_not_detected[3])],
        yerr=[np.std(ang_error_not_detected[0])/np.sqrt(len(ang_error_not_detected[0])),
              np.std(ang_error_not_detected[1])/np.sqrt(len(ang_error_not_detected[1])),
              np.std(ang_error_not_detected[2])/np.sqrt(len(ang_error_not_detected[2])),
              np.std(ang_error_not_detected[3])/np.sqrt(len(ang_error_not_detected[3]))], width = barWidth)
axs[1].bar(x2,[np.mean(ang_error_detected[0]),np.mean(ang_error_detected[1]),np.mean(ang_error_detected[2]),np.mean(ang_error_detected[3])],
        yerr=[np.std(ang_error_detected[0])/np.sqrt(len(ang_error_detected[0])),
              np.std(ang_error_detected[1])/np.sqrt(len(ang_error_detected[1])),
              np.std(ang_error_detected[2])/np.sqrt(len(ang_error_detected[2])),
              np.std(ang_error_detected[3])/np.sqrt(len(ang_error_detected[3]))], width = barWidth)
axs[1].set_ylabel("Angular error [°]")
axs[1].set_xticks([r + barWidth for r in range(len(ticks))],ticks)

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
        
stat_results(chance_levels[0], accuracies[0], 0.175,0.525, 0,'less')
stat_results(chance_levels[1], accuracies[1], 1.175,1.525, 0,'less')
stat_results(chance_levels[2], accuracies[2], 2.175,2.525, 0,'less')
stat_results(chance_levels[3], accuracies[3], 3.175,3.525, 0,'less')

stat_results(ang_error_not_detected[0], ang_error_detected[0], 0.175,0.525, 1,'less')
stat_results(ang_error_not_detected[1], ang_error_detected[1], 1.175,1.525, 1,'less')
stat_results(ang_error_not_detected[2], ang_error_detected[2], 2.175,2.525, 1,'less')
stat_results(ang_error_not_detected[3], ang_error_detected[3], 3.175,3.525, 1,'less')

fig.tight_layout()
plt.savefig('classification.png', dpi=200)

