# -*- coding: utf-8 -*-
"""
Created on Fri Nov 15 12:10:04 2024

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

# Delay between data and behavior
d = 10
# Length of windows to be analyzed
D = 10
# K_fold
K = 8
# Classification threshold
thr_values = np.linspace(0.01,0.99,30)

# Data reading ################################################################

accuracies = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    accuracies[file_names_idx] = np.zeros((len(thr_values),len(file_names)))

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
        
        
        
        X = []
        for i in range(round(len(types)/D)):
            if np.all(types[(i*D):((i+1)*D)] == -1):
                X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
            elif np.all(types[(i*D):((i+1)*D)] == 2):
                X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
            
        X = np.array(X)
        
        sum_total = np.zeros(len(thr_values))
        sum_correct = np.zeros(len(thr_values))
        kf = KFold(n_splits=K,shuffle=True,random_state=10)
        
        
        
        for i_, (idx_train, idx_test) in enumerate(kf.split(y)):
            
            
            ###########################################################
                
            
            
            gnb = GaussianNB(priors=[len(np.where(y == -1)[0])/len(y),len(np.where(y == 2)[0])/len(y)])
            
            X_train = X[idx_train]
            y_train = y[idx_train]
            y_train[y_train==-1]=0
            y_train[y_train==2]=1
            
            gnb.fit(X_train, y_train)
            c = gnb.predict_proba(X[idx_test])
            
            for thr_idx,thr in enumerate(thr_values):
                X_r = np.ones(len(idx_test))
                for i in range(len(idx_test)):
                    if c[i,0] > thr:
                        X_r[i] = 0
                                
                y_test = y[idx_test]
                y_test[y_test==-1]=0
                y_test[y_test==2]=1
                sum_total[thr_idx] += len(y_test)
                sum_correct[thr_idx] += len(np.where(X_r == y_test)[0])
                            
        # Classification results ######################################################
        
        chance_level = max([(y == np.repeat(-1,len(y))).sum()/len(y),
                            (y == np.repeat(2,len(y))).sum()/len(y)])
        
        for thr_idx,thr in enumerate(thr_values):
            accuracies[file_names_idx][thr_idx,file_name_idx] = (sum_correct[thr_idx]/sum_total[thr_idx])/chance_level
        
# Results #####################################################################

import matplotlib
matplotlib.rcParams.update({'font.size': 15})
# fig, axs = plt.subplots(1, 4,figsize=(10,3), sharey=True)
fig, axs = plt.subplots(2, 2, sharey=True)

titles = ["C2","P2","P3","P4"]
for i,ax in enumerate(axs.reshape(-1)):
# for i in range(4):
    ax.plot(thr_values,np.mean(accuracies[i],axis=1))
    ax.fill_between(thr_values,
            np.mean(accuracies[i],axis=1) + np.std(accuracies[i],axis=1)/np.sqrt(accuracies[i].shape[1]),
            np.mean(accuracies[i],axis=1) - np.std(accuracies[i],axis=1)/np.sqrt(accuracies[i].shape[1]),
            alpha = 0.5)
    ax.axhline(y=1,linestyle="--",c='k')
    ax.title.set_text(titles[i])
axs[1,0].set_xlabel(r"$\nu$")
axs[1,1].set_xlabel(r"$\nu$")
fig.text(-0.02, 0.5, 'Relative accuracy [-]', va='center', rotation='vertical')
# ax.set_ylabel("Relative accuracy [-]")
fig.tight_layout()
plt.savefig("hyperparameters_optimization.svg",dpi=300)


  