# -*- coding: utf-8 -*-
"""
Created on Mon Mar  3 17:01:50 2025

@author: camille
"""

# Plots the entropies of cursor direction for all sessions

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
from sklearn import linear_model
import matplotlib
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

# Pre-error window length
d = 4
# Histogram parameters
bin_size = 20

matplotlib.rcParams.update({'font.size': 12})

# Data reading ################################################################

ent_correct = {}
ent_pre_error = {}
ent_error = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    ent_correct[file_names_idx] = []
    ent_pre_error[file_names_idx] = []
    ent_error[file_names_idx] = []

    for file_name_idx, file_name in enumerate(tqdm(file_names)):
    
        if "BCI03" in file_name:
            dir_path = pathlib.Path(os.getcwd(),"Data_Chicago",file_name)
        else:
            dir_path = pathlib.Path(os.getcwd(),"Data",file_name)
        mat = scipy.io.loadmat(dir_path.__str__())
        kin = mat["kin"]
        targ_pos = mat["targ_pos"]
        phase = mat["phase"][0]
        phase_name = mat["phase_name"][0]
        
        # Distance computation ########################################################
            
        distance = np.zeros((kin.shape[0],2))
        for i in range(kin.shape[0]):
            distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
        abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)
        
        vel = np.diff(kin.T) 
        angle = np.zeros(vel.shape[1])
        for i in range(vel.shape[1]):
            angle[i] = np.rad2deg(np.arctan2(vel[0,i],vel[1,i])) 
            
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
        
        # Entropy computation #################################################
        
        a , b=np.histogram(np.hstack(angle[idx_correct]), bins=np.arange(-180, 180+bin_size, bin_size),density = True)
        a = a/np.sum(a)
        ent_ = 0
        for a_value in a:
            if a_value > 0:
                ent_ = ent_ - a_value*np.log(a_value)
        ent_correct[file_names_idx].append(ent_)
        
        a , b=np.histogram(np.hstack(angle[idx_pre_error]), bins=np.arange(-180, 180+bin_size, bin_size),density = True)
        a = a/np.sum(a)
        ent_ = 0
        for a_value in a:
            if a_value > 0:
                ent_ = ent_ - a_value*np.log(a_value)
        ent_pre_error[file_names_idx].append(ent_)
        
        a , b=np.histogram(np.hstack(angle[idx_error]), bins=np.arange(-180, 180+bin_size, bin_size),density = True)
        a = a/np.sum(a)
        ent_ = 0
        for a_value in a:
            if a_value > 0:
                ent_ = ent_ - a_value*np.log(a_value)
        ent_error[file_names_idx].append(ent_)
        
# Results #####################################################################

ent_uniform = 0
for i in range(bin_size):
        ent_uniform = ent_uniform - (1/bin_size)*np.log(1/bin_size)

fig, axs = plt.subplots(1, 4,figsize=(10,3), sharey=True)
barWidth = 0.2
dist = 0.25

titles = ["C2","P2","P3","P4"]
for i,ax in enumerate(axs.reshape(-1)):
    
    correct_plot = ax.boxplot(ent_correct[i],
                                   positions=[0-dist], 
                                   widths=barWidth,showfliers=True,patch_artist=True)
    pre_error_plot = ax.boxplot(ent_pre_error[i],
                                   positions=[0], 
                                   widths=barWidth,showfliers=True,patch_artist=True)
    error_plot = ax.boxplot(ent_error[i],
                                   positions=[0+dist], 
                                   widths=barWidth,showfliers=True,patch_artist=True)
    for patch in correct_plot['boxes']:
        patch.set_facecolor("tab:green")
    for patch in pre_error_plot['boxes']:
        patch.set_facecolor("tab:orange")
    for patch in error_plot['boxes']:
        patch.set_facecolor("tab:red")
        
    ax.spines[['right', 'top']].set_visible(False)
    ax.axhline(y=ent_uniform,linestyle="--",c='k')
    ax.title.set_text(titles[i])
    ax.set_xlim(-0.5, 0.5)
    ax.tick_params(
        axis='x',          # changes apply to the x-axis
        which='both',      # both major and minor ticks are affected
        bottom=False,      # ticks along the bottom edge are off
        top=False,         # ticks along the top edge are off
        labelbottom=False) # labels along the bottom edge are off
    
    res_stats = stats.ttest_1samp(ent_correct[i], ent_uniform,alternative="less")
    if res_stats.pvalue < 0.001:
        ax.annotate('***',xy=(0-dist,2.9), ha='center')
    elif res_stats.pvalue < 0.01:
        ax.annotate('**',xy=(0-dist,2.9), ha='center')
    elif res_stats.pvalue < 0.05:
        ax.annotate('*',xy=(0-dist,2.9), ha='center')
    res_stats = stats.ttest_1samp(ent_pre_error[i], ent_uniform,alternative="less")
    if res_stats.pvalue < 0.001:
        ax.annotate('***',xy=(0,2.9), ha='center')
    elif res_stats.pvalue < 0.01:
        ax.annotate('**',xy=(0,2.9), ha='center')
    elif res_stats.pvalue < 0.05:
        ax.annotate('*',xy=(0,2.9), ha='center')
    res_stats = stats.ttest_1samp(ent_error[i], ent_uniform,alternative="less")
    if res_stats.pvalue < 0.001:
        ax.annotate('***',xy=(0+dist,2.9), ha='center')
    elif res_stats.pvalue < 0.01:
        ax.annotate('**',xy=(0+dist,2.9), ha='center')
    elif res_stats.pvalue < 0.05:
        ax.annotate('*',xy=(0+dist,2.9), ha='center')
    
axs[0].legend([correct_plot["boxes"][0], 
            pre_error_plot["boxes"][0],
            error_plot["boxes"][0]], 
           ['Correct', 'Pre-error', 'Error'], 
           loc='lower left')

axs[0].set_ylabel('Entropy (nats)')
fig.tight_layout()
plt.savefig("entropy_distribution.svg",dpi=300)