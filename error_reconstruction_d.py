# -*- coding: utf-8 -*-
"""
Created on Thu Jul 25 08:45:42 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm
import random
from sklearn.decomposition import FactorAnalysis
from sklearn.model_selection import KFold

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

# Size of pre-error window
d_values = range(10,20,2)
M = 10
K = 8
random.seed(a=2)

# Loop over recordings ########################################################

res_correct = {}
res_error = {}
res_pre_error = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    for d_idx, d in enumerate(d_values):


        res_correct[file_names_idx,d_idx] = []
        res_error[file_names_idx,d_idx] = []
        res_pre_error[file_names_idx,d_idx] = []
        
        for file_name in tqdm(file_names): 
            
        # Data reading ############################################################
    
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
            
            transformer = FactorAnalysis(n_components=M)
            frm = transformer.fit_transform(frm)
        
            # Distance computation ####################################################
                
            distance = np.zeros((kin.shape[0],2))
            for i in range(kin.shape[0]):
                distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
            abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)
            
            # Epochs definition #######################################################
            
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
            
            idx_error = np.array(idx_error)
            idx_pre_error = np.array(idx_pre_error)
            idx_correct = np.array(idx_correct)
                       
            # Removal of silent electrodes ################################################
    
            idx_to_be_removed = np.where((frm>0).sum(axis=0)<0.05*frm.shape[0])     
            frm = np.delete(frm,idx_to_be_removed,1)
            
            # Control for the number of observations ##################################
            
            min_idx = min([len(idx_error),len(idx_correct),len(idx_pre_error)])
            
            idx_error = idx_error[random.sample(range(len(idx_error)),min_idx)]
            idx_correct = idx_correct[random.sample(range(len(idx_correct)),min_idx)]
            idx_pre_error = idx_pre_error[random.sample(range(len(idx_pre_error)),min_idx)]
            
            idx_error = np.sort(idx_error)
            idx_correct = np.sort(idx_correct)
            idx_pre_error = np.sort(idx_pre_error)
            
            # R2 computation ######################################################
            
            kf = KFold(n_splits=K,shuffle=True)
            for i_, (idx_train, idx_test) in enumerate(kf.split(idx_correct)):
                idx_train = idx_correct[idx_train]
                idx_test = idx_correct[idx_test]
                X_train = frm[idx_train,:]
                X_test = frm[idx_test,:]
                P = np.matmul(np.linalg.inv(np.matmul(X_train.T,X_train)),np.matmul(X_train.T,distance[idx_train,:])) 
                distance_recons = np.matmul(frm,P)
                R2 = np.mean([np.corrcoef(distance[idx_test,0],distance_recons[idx_test,0])[0,1]**2,
                                                 np.corrcoef(distance[idx_test,1],distance_recons[idx_test,1])[0,1]**2])
                res_correct[file_names_idx,d_idx].append(R2)
                distance_plot_correct = distance[idx_test,:]
                distance_recons_plot_correct = distance_recons[idx_test,:]
                
            kf = KFold(n_splits=K,shuffle=True)
            for i_, (idx_train, idx_test) in enumerate(kf.split(idx_error)):
                idx_train = idx_error[idx_train]
                idx_test = idx_error[idx_test]
                X_train = frm[idx_train,:]
                X_test = frm[idx_test,:]
                P = np.matmul(np.linalg.inv(np.matmul(X_train.T,X_train)),np.matmul(X_train.T,distance[idx_train,:])) 
                distance_recons = np.matmul(frm,P)
                R2 = np.mean([np.corrcoef(distance[idx_test,0],distance_recons[idx_test,0])[0,1]**2,
                                                 np.corrcoef(distance[idx_test,1],distance_recons[idx_test,1])[0,1]**2])
                res_error[file_names_idx,d_idx].append(R2)
                distance_plot_error = distance[idx_test,:]
                distance_recons_plot_error = distance_recons[idx_test,:]
                
            kf = KFold(n_splits=K,shuffle=True)
            for i_, (idx_train, idx_test) in enumerate(kf.split(idx_pre_error)):
                idx_train = idx_pre_error[idx_train]
                idx_test = idx_pre_error[idx_test]
                X_train = frm[idx_train,:]
                X_test = frm[idx_test,:]
                P = np.matmul(np.linalg.inv(np.matmul(X_train.T,X_train)),np.matmul(X_train.T,distance[idx_train,:])) 
                distance_recons = np.matmul(frm,P)
                R2 = np.mean([np.corrcoef(distance[idx_test,0],distance_recons[idx_test,0])[0,1]**2,
                                                  np.corrcoef(distance[idx_test,1],distance_recons[idx_test,1])[0,1]**2])
                res_pre_error[file_names_idx,d_idx].append(R2)    
                distance_plot_pre_error = distance[idx_test,:]
                distance_recons_plot_pre_error = distance_recons[idx_test,:]       
            
# Results #####################################################################

import matplotlib
font = {
        'size'   : 10}
matplotlib.rc('font', **font)
dist = 0.25

fig,axs=plt.subplots(1,4,figsize=(10,2.5),sharey=True)
ticks = ['C2','P2', 'P3', 'P4']
values_correct = np.zeros((4,len(d_values),2))
values_pre_error = np.zeros((4,len(d_values),2))
values_error = np.zeros((4,len(d_values),2))
for i in range(4):
    for j in range(len(d_values)):
        values_correct[i,j,0] = np.mean(res_correct[i,j])        
        values_pre_error[i,j,0] = np.mean(res_pre_error[i,j])        
        values_error[i,j,0] = np.mean(res_error[i,j])
for i in range(4):
    axs[i].plot(np.array(d_values)*20,values_correct[i,:,0],label="Correct",c='tab:green')
    axs[i].plot(np.array(d_values)*20,values_pre_error[i,:,0],label="Pre-error",c='tab:orange')
    axs[i].plot(np.array(d_values)*20,values_error[i,:,0],label="Error",c='tab:red')
    axs[i].spines[['right', 'top']].set_visible(False)
    axs[i].set_xlabel('d (ms)')
axs[0].set_title("C2")
axs[1].set_title("P2")
axs[2].set_title("P3")
axs[3].set_title("P4")
axs[0].set_ylabel('R2 (-)')
axs[0].legend()
plt.tight_layout()
plt.savefig("error_reconstruction_d.png",dpi=300)