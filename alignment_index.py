# -*- coding: utf-8 -*-
"""
Created on Fri May 17 12:08:47 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib
from sklearn import linear_model
from scipy import stats
from tqdm import tqdm
import random
from sklearn.decomposition import PCA
from itertools import groupby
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
   # 'CRS02_2037_4_data.mat',
   # 'CRS02_2037_5_data.mat',
   # 'CRS02_2037_13_data.mat',
   # 'CRS02_2038_8_data.mat',
   # 'CRS02_2038_11_data.mat',
   # 'CRS02_2038_12_data.mat',
   # 'CRS02_2038_15_data.mat',
   # 'CRS02_2038_16_data.mat',
   # 'CRS02_2040_14_data.mat',
   # 'CRS02_2060_8_data.mat',
   # 'CRS02_2060_10_data.mat',
   # 'CRS02_2060_11_data.mat',
   # 'CRS02_2060_12_data.mat',
   # 'CRS02_2060_13_data.mat',
   # 'CRS02_2010_15_data.mat',
   # 'CRS02_2010_16_data.mat',
   # 'CRS02_2014_21_data.mat',
   # 'CRS02_2014_22_data.mat',
   # 'CRS02_2014_23_data.mat',
   # 'CRS02_2017_8_data.mat',
   # 'CRS02_2017_9_data.mat',
   # 'CRS02_2017_17_data.mat',
   # 'CRS02_2017_18_data.mat'
 ]

file_names_CRS07 = [
   'CRS07_147L_3_data.mat',    
   'CRS07_102H_4_data.mat',
   'CRS07_157L_3_data.mat',
   'CRS07_118H_4_data.mat',
   'CRS07_147H_3_data.mat',
   'CRS07_176H_3_data.mat'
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

# Size of pre-error window
d = 10

# Data reading ################################################################

correct_vs_error = {}
correct_vs_pre_error = {}
control = {}

for file_names_idx,file_names in enumerate([file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
    
    correct_vs_error[file_names_idx] = []
    correct_vs_pre_error[file_names_idx] = []
    control[file_names_idx] = []
    
    for file_name in tqdm(file_names):
    
        # file_name = file_names[np.random.randint(len(file_names))]
        # file_name = file_names[5]
        
        dir_path = pathlib.Path(os.getcwd(),"Data",file_name)
        # dir_path = pathlib.Path(os.getcwd(),"Data_causal_kernel",file_name)

        mat = scipy.io.loadmat(dir_path.__str__())
        frm = mat["frm"]
        frs = mat["frs"]
        kin = mat["kin"]
        targ_pos = mat["targ_pos"]
        phase = mat["phase"][0]
        phase_name = mat["phase_name"][0]
        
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
        
        idx_pre_error = []
        for i in range(len(np.diff(abs_distance))):
            if i in idx_correct and bool(set(idx_error) & set(range(i,i+d))):
                idx_pre_error.append(i)
        idx_correct = [i for i in idx_correct if i not in idx_pre_error]
        
        types = np.zeros(len(abs_distance))
        for i in range(len(abs_distance)):
            if i in idx_error:            
                types[i] = -1
            elif i in idx_pre_error:            
                types[i] = 1
            elif i in idx_correct:            
                types[i] = 2
                
        # Keep Reach phase ########################################################
        
        idx = [i for i in range(1,len(phase)) if phase[i]>1 and phase_name[phase[i]-1][0]=='Reach']
        idx=np.sort(idx)
        frm = frm[idx,:]
        abs_distance = abs_distance[idx]
        distance = distance[idx,:]    
        types = types[idx]    
        idx_correct = np.where(types == 2)[0]
        idx_pre_error = np.where(types == 1)[0]
        idx_error = np.where(types == -1)[0]
        
        # Alignment index #############################################################
        
        M = 10
        n_samples = 1000
        
        transformer = PCA(n_components=M)
        transformer.fit(frm[idx_correct,:])
        V = transformer.components_
        C = np.cov(frm[idx_error,:].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        correct_vs_error[file_names_idx].append(np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M]))
        
        transformer = PCA(n_components=M)
        transformer.fit(frm[idx_correct,:])
        V = transformer.components_
        C = np.cov(frm[idx_pre_error,:].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        correct_vs_pre_error[file_names_idx].append(np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M]))
        
        # C = np.cov(frm.T)    
        # U, S, Vh = np.linalg.svd(C, full_matrices=False)
        # control1 = np.zeros(n_samples)   
        # for i in range(n_samples):  
        #     z1 = np.random.normal(size=(S.shape[0], M))   
        #     Z1 = np.matmul(np.matmul(U,np.diag(np.sqrt(S))),z1)
        #     Z1 = Z1/np.linalg.norm(Z1,ord=2)
        #     (v1,R) = np.linalg.qr(Z1)   
        #     z2 = np.random.normal(size=(S.shape[0], M))   
        #     Z2 = np.matmul(np.matmul(U,np.diag(np.sqrt(S))),z2)
        #     Z2 = Z2/np.linalg.norm(Z2,ord=2)
        #     (v2,R) = np.linalg.qr(Z2)        
        #     control1[i] = np.matrix.trace( np.matmul( np.matmul(v1.T,v2),np.matmul(v2.T,v1) ) )/M            
        # np.mean(control1)
        
        x = np.array_split(range(frm.shape[0]),40)
        x1 = np.concatenate(x[::2],axis=0)
        x2 = np.concatenate(x[1::2],axis=0)
        transformer = PCA(n_components=M)
        transformer.fit(frm[x1,:])
        V = transformer.components_
        C = np.cov(frm[x2].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        control[file_names_idx].append(np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M]))
        
# Results #####################################################################

fig,axs=plt.subplots()
ticks = ['P2', 'P3', 'P4']
correct_vs_error_plot = plt.boxplot([correct_vs_error[0],correct_vs_error[1],correct_vs_error[2]],
                                positions=np.array(np.arange(3))-0.29, 
                                widths=0.25,showfliers=False)
correct_vs_pre_error_plot = plt.boxplot([correct_vs_pre_error[0],correct_vs_pre_error[1],correct_vs_pre_error[2]],
                                positions=np.array(np.arange(3)), 
                                widths=0.25,showfliers=False)
control_plot = plt.boxplot([control[0],control[1],control[2]],
                                positions=np.array(np.arange(3))+0.29, 
                                widths=0.25,showfliers=False)
def define_box_properties(plot_name, color_code, label):
    for k, v in plot_name.items():
        plt.setp(plot_name.get(k), color=color_code)         
    # use plot function to draw a small line to name the legend.
    plt.plot([], c=color_code, label=label)
    plt.legend() 
define_box_properties(correct_vs_error_plot, 'tab:red', 'Correct vs. Error')
define_box_properties(correct_vs_pre_error_plot, 'tab:orange', 'Correct vs. Pre-error')
define_box_properties(control_plot, 'tab:blue', 'Control')
plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Alignment index [-]')
plt.grid()

idx = 0
res_stats = stats.ttest_ind(correct_vs_error[idx], control[idx],alternative='less')
res_stats = stats.ttest_rel(correct_vs_pre_error[idx], control[idx],alternative='less')

plt.plot([-0.29,0.29],[1.03,1.03],c='k')
plt.annotate("*",xy = (0,1.03), ha='center')
plt.plot([0.05,0.29],[1.01,1.01],c='k')
plt.annotate("**",xy = (0.125,1.01), ha='center')

plt.plot([-0.29+1,0.29+1],[0.91,0.91],c='k')
plt.annotate("*",xy = (0+1,0.91), ha='center')
plt.plot([0.05+1,0.29+1],[0.89,0.89],c='k')
plt.annotate("*",xy = (0.125+1,0.89), ha='center')

plt.plot([-0.29+2,0.29+2],[0.96,0.96],c='k')
plt.annotate("*",xy = (0+2,0.96), ha='center')
plt.plot([0.05+2,0.29+2],[0.94,0.94],c='k')
plt.annotate("**",xy = (0.125+2,0.94), ha='center')

plt.tight_layout()
plt.savefig("AI_causal.png",dpi=200)


                
