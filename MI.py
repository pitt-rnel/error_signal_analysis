# -*- coding: utf-8 -*-
"""
Created on Mon Jul 22 15:50:05 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from sklearn.decomposition import FactorAnalysis
from tqdm import tqdm
from scipy import stats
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
    'CRS07_102H_4_data.mat',#######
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
d = 10
M = 10

def compute_MI(X,Y):
    C = np.cov(X)
    k = X.shape[0]
    ent_X = (k/2)*np.log(2*np.pi*np.e) +  0.5*np.log(np.linalg.det(C))
    C = np.cov(Y)
    k = Y.shape[0]
    ent_Y = (k/2)*np.log(2*np.pi*np.e) +  0.5*np.log(np.linalg.det(C))
    C = np.cov(np.vstack((X,Y)))
    k = np.vstack((X,Y)).shape[0]
    ent_joint = (k/2)*np.log(2*np.pi*np.e) +  0.5*np.log(np.linalg.det(C))
    return ent_X+ent_Y-ent_joint

# Data reading ################################################################

MI_error = {}
MI_pre_error = {}
MI_correct = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
    
    MI_error[file_names_idx] = []
    MI_pre_error[file_names_idx] = []
    MI_correct[file_names_idx] = []
    
    for file_name in tqdm(file_names):
    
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
        
        # Distance computation ################################################
            
        distance = np.zeros((kin.shape[0],2))
        for i in range(kin.shape[0]):
            distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
        abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)
        
        # Epochs definition ###################################################
        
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
                
        # Removal of silent electrodes ################################################

        idx_to_be_removed = np.where((frm>0).sum(axis=0)<0.05*frm.shape[0])     
        frm = np.delete(frm,idx_to_be_removed,1)
                
        # Keep Reach phase ####################################################
        
        idx = [i for i in range(1,len(phase)) if phase[i]>1 and phase_name[phase[i]-1][0]=='Reach']
        idx=np.sort(idx)
        frm = frm[idx,:]
        abs_distance = abs_distance[idx]
        distance = distance[idx,:]    
        types = types[idx]    
        idx_correct = np.where(types == 2)[0]
        idx_pre_error = np.where(types == 1)[0]
        idx_error = np.where(types == -1)[0]
        
        # MI computation #############################################################
        
        MI_correct[file_names_idx].append(compute_MI(frm[idx_correct,:].T,distance[idx_correct,:].T))
        MI_error[file_names_idx].append(compute_MI(frm[idx_error,:].T,distance[idx_error,:].T))
        MI_pre_error[file_names_idx].append(compute_MI(frm[idx_pre_error,:].T,distance[idx_pre_error,:].T))
        
# Results #####################################################################

fig,axs=plt.subplots()
ticks = ['C2','P2', 'P3', 'P4']
correct_plot = plt.boxplot([MI_correct[0],MI_correct[1],MI_correct[2],MI_correct[3]],
                                positions=np.array(np.arange(4))-0.29, 
                                widths=0.25,showfliers=False)
pre_error_plot = plt.boxplot([MI_pre_error[0],MI_pre_error[1],MI_pre_error[2],MI_pre_error[3]],
                                positions=np.array(np.arange(4)), 
                                widths=0.25,showfliers=False)
error_plot = plt.boxplot([MI_error[0],MI_error[1],MI_error[2],MI_error[3]],
                                positions=np.array(np.arange(4))+0.29, 
                                widths=0.25,showfliers=False)
def define_box_properties(plot_name, color_code, label):
    for k, v in plot_name.items():
        plt.setp(plot_name.get(k), color=color_code)         
    # use plot function to draw a small line to name the legend.
    plt.plot([], c=color_code, label=label)
    plt.legend() 
define_box_properties(correct_plot, 'tab:green', 'Correct')
define_box_properties(pre_error_plot, 'tab:orange', 'Pre-error')
define_box_properties(error_plot, 'tab:red', 'Error')
plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Mutual Information [bits]')
plt.grid()

for i in range(4):
    
    res_stats = stats.ttest_rel(MI_correct[i], MI_error[i],alternative='greater')    
    y_max = max([max(MI_correct[i]),max(MI_error[i])]) + 0.2
    
    if res_stats.pvalue < 0.001:
        axs.plot([-0.29+i,0.29+i],[y_max,y_max],c='k')
        axs.annotate("***",xy = (0+i,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([-0.29+i,0.29+i],[y_max,y_max],c='k')
        axs.annotate("**",xy = (0+i,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([-0.29+i,0.29+i],[y_max,y_max],c='k')
        axs.annotate("*",xy = (0+i,y_max), ha='center')
    # else:
    #     axs.annotate("n.s.",xy = (0+i,y_max+0.02), ha='center')
        
    res_stats = stats.ttest_rel(MI_correct[i], MI_pre_error[i],alternative='greater')   
    y_max = max([max(MI_correct[i]),max(MI_error[i])]) + 0.1
    
    if res_stats.pvalue < 0.001:
        axs.plot([-0.29+i,-0.02+i],[y_max,y_max],c='k')
        axs.annotate("***",xy = (-0.15+i,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([-0.29+i,-0.02+i],[y_max,y_max],c='k')
        axs.annotate("**",xy = (-0.15+i,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([-0.29+i,-0.02+i],[y_max,y_max],c='k')
        axs.annotate("*",xy = (-0.15+i,y_max), ha='center')
    # else:
    #     axs.annotate("n.s.",xy = (-0.15+i,y_max+0.02), ha='center')
        
    # res_stats = stats.ttest_rel(MI_pre_error[i], MI_error[i])   
    # y_max = max([max(MI_correct[i]),max(MI_error[i])]) + 0.1
    # axs.plot([0.02+i,0.29+i],[y_max,y_max],c='k')
    # if res_stats.pvalue < 0.001:
    #     axs.annotate("***",xy = (0.15+i,y_max), ha='center')
    # elif res_stats.pvalue < 0.01:
    #     axs.annotate("**",xy = (0.15+i,y_max), ha='center')
    # elif res_stats.pvalue < 0.05:
    #     axs.annotate("*",xy = (0.15+i,y_max), ha='center')
    # else:
    #     axs.annotate("n.s.",xy = (0.15+i,y_max+0.02), ha='center')

plt.tight_layout()
plt.savefig("MI.png",dpi=200)


                
