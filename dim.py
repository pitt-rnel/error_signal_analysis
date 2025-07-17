# -*- coding: utf-8 -*-
"""
Created on Fri May 10 15:59:00 2024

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
from sklearn.decomposition import PCA
# from itertools import groupby
import random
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
d = 10
threshold = 0.8
random.seed(a=1)

# Loop over recordings ########################################################

res_correct_pca = {}
res_error_pca = {}
res_pre_error_pca = {}

res_correct_pr = {}
res_error_pr = {}
res_pre_error_pr = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    res_correct_pca[file_names_idx] = []
    res_error_pca[file_names_idx] = []
    res_pre_error_pca[file_names_idx] = []
    
    res_correct_pr[file_names_idx] = []
    res_error_pr[file_names_idx] = []
    res_pre_error_pr[file_names_idx] = []

    for file_name in tqdm(file_names):    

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
        
        # if min_idx == len(idx_error):
        #     idx_of_interest = -1.0
        # elif min_idx == len(idx_correct):
        #     idx_of_interest = 2.0
        # elif min_idx == len(idx_pre_error):
        #     idx_of_interest = 1.0    
        # grouped_L = [(k, sum(1 for i in g)) for k,g in groupby(types)]
        # L = [i[1] for i in grouped_L if i[0]==idx_of_interest]
        # l = int((len(idx_correct)-min_idx)/(len(L)))
        # idx = []
        # for i in range(len(L)):
        #     for j in range((l*i+sum(L[:i])),(l*i+sum(L[:i])+L[i])):
        #         idx.append(j)
        # idx_correct = idx_correct[idx]
        # l = int((len(idx_pre_error)-min_idx)/(len(L)))
        # idx = []
        # for i in range(len(L)):
        #     for j in range((l*i+sum(L[:i])),(l*i+sum(L[:i])+L[i])):
        #         idx.append(j)
        # idx_pre_error = idx_pre_error[idx]
        # l = int((len(idx_error)-min_idx)/(len(L)))
        # idx = []
        # for i in range(len(L)):
        #     for j in range((l*i+sum(L[:i])),(l*i+sum(L[:i])+L[i])):
        #         idx.append(j)
        # idx_error = idx_error[idx]
        
        # start_idx = random.randint(0,len(idx_error) - min_idx)
        # idx_error = idx_error[start_idx:(start_idx+min_idx)]
        # start_idx = random.randint(0,len(idx_pre_error) - min_idx)
        # idx_pre_error = idx_pre_error[start_idx:(start_idx+min_idx)]
        # start_idx = random.randint(0,len(idx_correct) - min_idx)
        # idx_correct = idx_correct[start_idx:(start_idx+min_idx)]
        
        idx_error = idx_error[random.sample(range(len(idx_error)),min_idx)]
        idx_correct = idx_correct[random.sample(range(len(idx_correct)),min_idx)]
        idx_pre_error = idx_pre_error[random.sample(range(len(idx_pre_error)),min_idx)]
        
        # Dim computation with PCA and scree plot #################################
        
        pca = PCA()
        X_r = pca.fit_transform(frm[idx_error,:])
        res_error_pca[file_names_idx].append(next(x for x, val in enumerate(np.cumsum(pca.explained_variance_ratio_)) if val > threshold)+1)
        
        pca = PCA()
        X_r = pca.fit_transform(frm[idx_correct,:])
        res_correct_pca[file_names_idx].append(next(x for x, val in enumerate(np.cumsum(pca.explained_variance_ratio_)) if val > threshold)+1)
     
        pca = PCA()
        X_r = pca.fit_transform(frm[idx_pre_error,:])
        res_pre_error_pca[file_names_idx].append(next(x for x, val in enumerate(np.cumsum(pca.explained_variance_ratio_)) if val > threshold)+1)
        
        # Dim computation with participation ratio ################################
        
        C = np.cov(frm[idx_error,:].T)
        lambd = scipy.linalg.eigh(C, eigvals_only=True)
        res_error_pr[file_names_idx].append((sum(lambd))**2/sum(lambd**2))
        
        C = np.cov(frm[idx_correct,:].T)
        lambd = scipy.linalg.eigh(C, eigvals_only=True)
        res_correct_pr[file_names_idx].append((sum(lambd))**2/sum(lambd**2))
        
        C = np.cov(frm[idx_pre_error,:].T)
        lambd = scipy.linalg.eigh(C, eigvals_only=True)
        res_pre_error_pr[file_names_idx].append((sum(lambd))**2/sum(lambd**2))
        
# Automatize stat results #####################################################
            
def stat_results(values1, values2, x_pos_1, x_pos_2,y_max,alt):
    if len(values1) == len(values2):
        res_stats = stats.ttest_rel(values1, values2,alternative=alt)
    else:
        res_stats = stats.ttest_ind(values1, values2,alternative=alt)
    if res_stats.pvalue < 0.001:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
# Results #####################################################################

import matplotlib
font = {
        'size'   : 17}
matplotlib.rc('font', **font)
dist = 0.25
fig,axs=plt.subplots(figsize=(6.4,4.4))
ticks = ['C2','P2', 'P3', 'P4']
correct_plot = plt.boxplot([res_correct_pca[0],res_correct_pca[1],res_correct_pca[2],res_correct_pca[3]],
                               positions=np.array(np.arange(4))-dist, whis=(10,90),
                               widths=0.2,showfliers=False,patch_artist=True)
pre_error_plot = plt.boxplot([res_pre_error_pca[0],res_pre_error_pca[1],res_pre_error_pca[2],res_pre_error_pca[3]],
                               positions=np.array(np.arange(4)), whis=(10,90),
                               widths=0.2,showfliers=False,patch_artist=True)
error_plot = plt.boxplot([res_error_pca[0],res_error_pca[1],res_error_pca[2],res_error_pca[3]],
                               positions=np.array(np.arange(4))+dist, whis=(10,90),
                               widths=0.2,showfliers=False,patch_artist=True)

for patch in error_plot['boxes']:
    patch.set_facecolor("tab:red")
for patch in pre_error_plot['boxes']:
    patch.set_facecolor("tab:orange")
for patch in correct_plot['boxes']:
    patch.set_facecolor("tab:green")
    
axs.legend([correct_plot["boxes"][0], 
            pre_error_plot["boxes"][0],
            error_plot["boxes"][0]], 
           ['Correct', 'Pre-error', 'Error'], 
           loc='upper center', bbox_to_anchor=(0.5, 1.25),
          ncol=3)

plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Estimated dimensionality (-)')

stat_results(res_correct_pca[0], res_pre_error_pca[0], 0-dist,0,max(np.quantile(res_correct_pca[0],0.9),np.quantile(res_pre_error_pca[0],0.9))*1.1,'greater')
stat_results(res_correct_pca[0], res_error_pca[0], 0-dist,0+dist,max(np.quantile(res_correct_pca[0],0.9),np.quantile(res_pre_error_pca[0],0.9))*1.1+3,'greater')

stat_results(res_correct_pca[1], res_pre_error_pca[1], 1-dist,1,max(np.quantile(res_correct_pca[1],0.9),np.quantile(res_pre_error_pca[1],0.9))*1.1,'greater')
stat_results(res_correct_pca[1], res_error_pca[1], 1-dist,1+dist,max(np.quantile(res_correct_pca[1],0.9),np.quantile(res_pre_error_pca[1],0.9))*1.1+3,'greater')

stat_results(res_correct_pca[2], res_pre_error_pca[2], 2-dist,2,max(np.quantile(res_correct_pca[2],0.9),np.quantile(res_pre_error_pca[2],0.9))*1.1,'greater')
stat_results(res_correct_pca[2], res_error_pca[2], 2-dist,2+dist,max(np.quantile(res_correct_pca[2],0.9),np.quantile(res_pre_error_pca[2],0.9))*1.1+3,'greater')

stat_results(res_correct_pca[3], res_pre_error_pca[3], 3-dist,3,max(np.quantile(res_correct_pca[3],0.9),np.quantile(res_pre_error_pca[3],0.9))*1.1,'greater')
stat_results(res_correct_pca[3], res_error_pca[3], 3-dist,3+dist,max(np.quantile(res_correct_pca[3],0.9),np.quantile(res_pre_error_pca[3],0.9))*1.1+3,'greater')

plt.axvline(x=0.5,linestyle='--',c='k')
plt.axvline(x=1.5,linestyle='--',c='k')
plt.axvline(x=2.5,linestyle='--',c='k')
axs.spines[['right', 'top']].set_visible(False)
axs.set_xlim(-0.5, 3.5)
plt.tight_layout()
plt.savefig("PCA.svg",dpi=300)

###############################################################################

fig,axs=plt.subplots(figsize=(6.4,4.4))
ticks = ['C2','P2', 'P3', 'P4']
correct_plot = plt.boxplot([res_correct_pr[0],res_correct_pr[1],res_correct_pr[2],res_correct_pr[3]],
                               positions=np.array(np.arange(4))-dist, whis=(10,90),
                               widths=0.2,showfliers=False,patch_artist=True)
pre_error_plot = plt.boxplot([res_pre_error_pr[0],res_pre_error_pr[1],res_pre_error_pr[2],res_pre_error_pr[3]],
                               positions=np.array(np.arange(4)), whis=(10,90),
                               widths=0.2,showfliers=False,patch_artist=True)
error_plot = plt.boxplot([res_error_pr[0],res_error_pr[1],res_error_pr[2],res_error_pr[3]],
                               positions=np.array(np.arange(4))+dist, whis=(10,90),
                               widths=0.2,showfliers=False,patch_artist=True)

for patch in error_plot['boxes']:
    patch.set_facecolor("tab:red")
for patch in pre_error_plot['boxes']:
    patch.set_facecolor("tab:orange")
for patch in correct_plot['boxes']:
    patch.set_facecolor("tab:green")
    
axs.legend([correct_plot["boxes"][0], 
            pre_error_plot["boxes"][0],
            error_plot["boxes"][0]], 
           ['Correct', 'Pre-error', 'Error'], 
           loc='upper center', bbox_to_anchor=(0.5, 1.25),
          ncol=3)

plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Participation ratio (-)')

stat_results(res_correct_pr[0], res_pre_error_pr[0], 0-dist,0,max(np.quantile(res_correct_pr[0],0.9),np.quantile(res_pre_error_pr[0],0.9))*1.01,'greater')
stat_results(res_correct_pr[0], res_error_pr[0], 0-dist,0+dist,max(np.quantile(res_correct_pr[0],0.9),np.quantile(res_pre_error_pr[0],0.9))*1.01+2,'greater')

stat_results(res_correct_pr[1], res_pre_error_pr[1], 1-dist,1,max(np.quantile(res_correct_pr[1],0.9),np.quantile(res_pre_error_pr[1],0.9))*1.01,'greater')
stat_results(res_correct_pr[1], res_error_pr[1], 1-dist,1+dist,max(np.quantile(res_correct_pr[1],0.9),np.quantile(res_pre_error_pr[1],0.9))*1.01+2,'greater')

stat_results(res_correct_pr[2], res_pre_error_pr[2], 2-dist,2,max(np.quantile(res_correct_pr[2],0.9),np.quantile(res_pre_error_pr[2],0.9))*1.01,'greater')
stat_results(res_correct_pr[2], res_error_pr[2], 2-dist,2+dist,max(np.quantile(res_correct_pr[2],0.9),np.quantile(res_pre_error_pr[2],0.9))*1.01+2,'greater')

stat_results(res_correct_pr[3], res_pre_error_pr[3], 3-dist,3,max(np.quantile(res_correct_pr[3],0.9),np.quantile(res_pre_error_pr[3],0.9))*1.01,'greater')
stat_results(res_correct_pr[3], res_error_pr[3], 3-dist,3+dist,max(np.quantile(res_correct_pr[3],0.9),np.quantile(res_pre_error_pr[3],0.9))*1.01+2,'greater')
plt.axvline(x=0.5,linestyle='--',c='k')
plt.axvline(x=1.5,linestyle='--',c='k')
plt.axvline(x=2.5,linestyle='--',c='k')
axs.spines[['right', 'top']].set_visible(False)
axs.set_xlim(-0.5, 3.5)
plt.tight_layout()
plt.savefig("PR.svg",dpi=300)
        
