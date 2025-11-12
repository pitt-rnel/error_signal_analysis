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
from scipy import stats
from tqdm import tqdm
from sklearn.decomposition import PCA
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

# Data reading ################################################################

correct_vs_error = {}
correct_vs_pre_error = {}
pre_error_vs_error = {}
correct_vs_error_chance = {}
correct_vs_pre_error_chance = {}
pre_error_vs_error_chance = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
    
    correct_vs_error[file_names_idx] = []
    correct_vs_pre_error[file_names_idx] = []
    pre_error_vs_error[file_names_idx] = []
    correct_vs_error_chance[file_names_idx] = []
    correct_vs_pre_error_chance[file_names_idx] = []
    pre_error_vs_error_chance[file_names_idx] = []
    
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
        phase_change_idx = np.where(np.diff(phase) != 0)[0]
        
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
        
        idx_pre_error = [i for i in idx_correct if bool(set(idx_error) & set(range(i,i+d+1)))]
        idx_correct = [i for i in idx_correct if i not in idx_pre_error]
                
        types = np.zeros(len(abs_distance))
        types[idx_error] = -1
        types[idx_pre_error] = 1
        types[idx_correct] = 2
                
        # Removal of silent electrodes ################################################

        idx_to_be_removed = np.where((frm>0).sum(axis=0)<0.05*frm.shape[0])     
        frm = np.delete(frm,idx_to_be_removed,1)
        
        # Alignment index #############################################################
        
        M = 10
        
        n = max([len(np.where(np.diff(idx_correct)>1)[0]),
                 len(np.where(np.diff(idx_error)>1)[0])
            ])
        idx_ = np.sort(np.concatenate((idx_correct,idx_error)))
        x = np.array_split(idx_,n)
        x1 = np.concatenate(x[::2],axis=0)
        x2 = np.concatenate(x[1::2],axis=0)
        transformer = PCA(n_components=M)
        transformer.fit(frm[x1,:])
        V = transformer.components_
        C = np.cov(frm[x2].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        c = np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M])
        # control[file_names_idx].append(c)
        
        transformer = PCA(n_components=M)
        transformer.fit(frm[idx_correct,:])
        V = transformer.components_
        C = np.cov(frm[idx_error,:].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        ###
        transformer = PCA(n_components=M)
        transformer.fit(frm[idx_error,:])
        V_ = transformer.components_
        C_ = np.cov(frm[idx_correct,:].T)
        U_, S_, Vh_ = np.linalg.svd(C_, full_matrices=False)
        ###
        val = (np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M]) + 
        np.matrix.trace(np.matmul(V_,np.matmul(C_,V_.T)))/sum(S_[:M]))/2
        correct_vs_error[file_names_idx].append(val)
        correct_vs_error_chance[file_names_idx].append(c)
        
        n = max([len(np.where(np.diff(idx_correct)>1)[0]),
                 len(np.where(np.diff(idx_pre_error)>1)[0])
            ])
        idx_ = np.sort(np.concatenate((idx_correct,idx_pre_error)))
        x = np.array_split(idx_,n)
        x1 = np.concatenate(x[::2],axis=0)
        x2 = np.concatenate(x[1::2],axis=0)
        transformer = PCA(n_components=M)
        transformer.fit(frm[x1,:])
        V = transformer.components_
        C = np.cov(frm[x2].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        c = np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M])
        # control[file_names_idx].append(c)
        
        transformer = PCA(n_components=M)
        transformer.fit(frm[idx_correct,:])
        V = transformer.components_
        C = np.cov(frm[idx_pre_error,:].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        ###
        transformer = PCA(n_components=M)
        transformer.fit(frm[idx_pre_error,:])
        V_ = transformer.components_
        C_ = np.cov(frm[idx_correct,:].T)
        U_, S_, Vh_ = np.linalg.svd(C_, full_matrices=False)
        ###
        val = (np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M]) + 
        np.matrix.trace(np.matmul(V_,np.matmul(C_,V_.T)))/sum(S_[:M]))/2
        correct_vs_pre_error[file_names_idx].append(val)
        correct_vs_pre_error_chance[file_names_idx].append(c)
        
        n = max([len(np.where(np.diff(idx_pre_error)>1)[0]),
                 len(np.where(np.diff(idx_error)>1)[0])
            ])
        idx_ = np.sort(np.concatenate((idx_pre_error,idx_error)))
        x = np.array_split(idx_,n)
        x1 = np.concatenate(x[::2],axis=0)
        x2 = np.concatenate(x[1::2],axis=0)
        transformer = PCA(n_components=M)
        transformer.fit(frm[x1,:])
        V = transformer.components_
        C = np.cov(frm[x2].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        c = np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M])
        # control[file_names_idx].append(c)
        
        transformer = PCA(n_components=M)
        transformer.fit(frm[idx_error,:])
        V = transformer.components_
        C = np.cov(frm[idx_pre_error,:].T)
        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        ###
        transformer = PCA(n_components=M)
        transformer.fit(frm[idx_pre_error,:])
        V_ = transformer.components_
        C_ = np.cov(frm[idx_error,:].T)
        U_, S_, Vh_ = np.linalg.svd(C_, full_matrices=False)
        ###
        val = (np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M]) + 
        np.matrix.trace(np.matmul(V_,np.matmul(C_,V_.T)))/sum(S_[:M]))/2
        pre_error_vs_error[file_names_idx].append(val)
        pre_error_vs_error_chance[file_names_idx].append(c)
        
# Automatize stat results #####################################################
            
def stat_results(values1, values2, x_pos_1, x_pos_2,y_max,alt):
    if len(values1) == len(values2):
        res_stats = stats.ttest_rel(values1, values2,alternative=alt)
    else:
        res_stats = stats.ttest_ind(values1, values2,alternative=alt)
    if res_stats.pvalue < 0.001:
        ax.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        ax.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        ax.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        ax.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        ax.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        ax.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
def stat_results2(values1, values2, x_pos,y_pos,alt):
    res_stats = stats.ttest_1samp(values1, values2,alternative=alt)
    if res_stats.pvalue < 0.001:
        axs.annotate("***",xy = (x_pos ,y_pos), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.annotate("**",xy = (x_pos ,y_pos), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.annotate("*",xy = (x_pos ,y_pos), ha='center')

        
# Results #####################################################################

import matplotlib
font = {
        'size'   : 17}
matplotlib.rc('font', **font)
dist = 0.25
fig,axs=plt.subplots()
ticks = ['C2','P2', 'P3', 'P4']
correct_vs_error_plot = plt.boxplot([correct_vs_error[0],correct_vs_error[1],correct_vs_error[2],correct_vs_error[3]],
                                positions=np.array(np.arange(4))-dist, whis=(10,90), 
                                widths=0.2,showfliers=False,patch_artist=True)
correct_vs_pre_error_plot = plt.boxplot([correct_vs_pre_error[0],correct_vs_pre_error[1],correct_vs_pre_error[2],correct_vs_pre_error[3]],
                                positions=np.array(np.arange(4)), whis=(10,90), 
                                widths=0.2,showfliers=False,patch_artist=True)
pre_error_vs_error_plot = plt.boxplot([pre_error_vs_error[0],pre_error_vs_error[1],pre_error_vs_error[2],pre_error_vs_error[3]],
                                positions=np.array(np.arange(4))+dist, whis=(10,90), 
                                widths=0.2,showfliers=False,patch_artist=True)

for patch in correct_vs_error_plot['boxes']:
    # change outline color
    patch.set(color='red', linewidth=2)
    # change fill color
    patch.set(facecolor = 'green' )
    # change hatch
    patch.set(hatch = '/')
for patch in correct_vs_pre_error_plot['boxes']:
    # change outline color
    patch.set(color='orange', linewidth=2)
    # change fill color
    patch.set(facecolor = 'green' )
    # change hatch
    patch.set(hatch = '/')
for patch in pre_error_vs_error_plot['boxes']:
    # change outline color
    patch.set(color='orange', linewidth=2)
    # change fill color
    patch.set(facecolor = 'red' )
    # change hatch
    patch.set(hatch = '/')
    
axs.legend([correct_vs_error_plot["boxes"][0], 
            correct_vs_pre_error_plot["boxes"][0],
            pre_error_vs_error_plot["boxes"][0]], 
           ['Correct vs. Error', 'Correct vs. Pre-error', 'Error vs. Pre-error'], 
           loc='lower left')

plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Norm. alignment index (-)')
# plt.grid()

# stat_results(correct_vs_error[0], pre_error_vs_error[0], 0-dist,0+dist, 1.05,'less')
# stat_results(correct_vs_pre_error[0], pre_error_vs_error[0], 0,0+dist, 1.02,'less')

# stat_results(correct_vs_error[1], pre_error_vs_error[1], 1-dist,1+dist, 1.04,'less')
# stat_results(correct_vs_pre_error[1], pre_error_vs_error[1], 1,1+dist, 1.02,'less')

# stat_results(correct_vs_error[2], pre_error_vs_error[2], 2-dist,2+dist, 1.05,'less')
# stat_results(correct_vs_pre_error[2], pre_error_vs_error[2], 2,2+dist, 1.02,'less')

# stat_results(correct_vs_error[3], pre_error_vs_error[3], 3-dist,3+dist, 1.05,'less')
# stat_results(correct_vs_pre_error[3], pre_error_vs_error[3], 3,3+dist, 1.01,'less')

stat_results2(correct_vs_error[0], 1, 0-dist, 1.01,'less')
stat_results2(correct_vs_pre_error[0], 1, 0, 1.02,'less')
stat_results2(pre_error_vs_error[0], 1, 0+dist, 1.01,'less')

stat_results2(correct_vs_error[1], 1, 1-dist, 1.01,'less')
stat_results2(correct_vs_pre_error[1], 1, 1, 1.02,'less')
stat_results2(pre_error_vs_error[1], 1, 1+dist, 1.01,'less')

stat_results2(correct_vs_error[2], 1, 2-dist, 1.01,'less')
stat_results2(correct_vs_pre_error[2], 1, 2, 1.02,'less')
stat_results2(pre_error_vs_error[2], 1, 2+dist, 1.01,'less')

stat_results2(correct_vs_error[3], 1, 3-dist, 1.01,'less')
stat_results2(correct_vs_pre_error[3], 1, 3, 1.02,'less')
stat_results2(pre_error_vs_error[3], 1, 3+dist, 1.01,'less')

plt.axvline(x=0.5,linestyle='--',c='k')
plt.axvline(x=1.5,linestyle='--',c='k')
plt.axvline(x=2.5,linestyle='--',c='k')
plt.axhline(y=1,linestyle='--',c='r')
axs.spines[['right', 'top']].set_visible(False)
axs.set_xlim(-0.5, 3.5)
axs.set_ylim(0.82, 1.02)
plt.tight_layout()
plt.savefig("alignment_index.svg",dpi=300)

# Showing the non-normalized values ###########################################

dist = 0.15
font = {
        'size'   : 15}
matplotlib.rc('font', **font)
ticks = ['Correct vs. \n Error', 'Correct vs. \n Pre-error', 'Error vs. \n Pre-error']
fig,axs=plt.subplots(2,2,sharex=True,sharey=True)
titles = ['C2','P2', 'P3', 'P4']

for ax_idx, ax in enumerate(axs.reshape(-1)): 
    # results_plot = ax.boxplot([correct_vs_error[ax_idx],correct_vs_pre_error[ax_idx],pre_error_vs_error[ax_idx]],
    #                                 positions=np.array(np.arange(3))-dist, whis=(10,90), 
    #                                 widths=0.2,showfliers=False,patch_artist=True)
    # chance_plot = ax.boxplot([correct_vs_error_chance[ax_idx],correct_vs_pre_error_chance[ax_idx],pre_error_vs_error_chance[ax_idx]],
    #                                 positions=np.array(np.arange(3))+dist, whis=(10,90), 
    #                                 widths=0.2,showfliers=False,patch_artist=True)
    
    correct_vs_error_plot = ax.boxplot([correct_vs_error[ax_idx]],
                                    positions=np.array(np.arange(1))-dist, whis=(10,90), 
                                    widths=0.2,showfliers=False,patch_artist=True)
    correct_vs_pre_error_plot = ax.boxplot([correct_vs_pre_error[ax_idx]],
                                    positions=np.array(np.arange(1,2))-dist, whis=(10,90), 
                                    widths=0.2,showfliers=False,patch_artist=True)
    pre_error_vs_error_plot = ax.boxplot([pre_error_vs_error[ax_idx]],
                                    positions=np.array(np.arange(2,3))-dist, whis=(10,90), 
                                    widths=0.2,showfliers=False,patch_artist=True)
    
    correct_vs_error_plot_chance = ax.boxplot([correct_vs_error_chance[ax_idx]],
                                    positions=np.array(np.arange(1))+dist, whis=(10,90), 
                                    widths=0.2,showfliers=False,patch_artist=True)
    correct_vs_pre_error_plot_chance = ax.boxplot([correct_vs_pre_error_chance[ax_idx]],
                                    positions=np.array(np.arange(1,2))+dist, whis=(10,90), 
                                    widths=0.2,showfliers=False,patch_artist=True)
    pre_error_vs_error_plot_chance = ax.boxplot([pre_error_vs_error_chance[ax_idx]],
                                    positions=np.array(np.arange(2,3))+dist, whis=(10,90), 
                                    widths=0.2,showfliers=False,patch_artist=True)
    
    for patch in correct_vs_error_plot['boxes']:
        patch.set(color='red', linewidth=2)
        patch.set(facecolor = 'green' )
        patch.set(hatch = '/')
    for patch in correct_vs_pre_error_plot['boxes']:
        patch.set(color='orange', linewidth=2)
        patch.set(facecolor = 'green' )
        patch.set(hatch = '/')
    for patch in pre_error_vs_error_plot['boxes']:
        patch.set(color='orange', linewidth=2)
        patch.set(facecolor = 'red' )
        patch.set(hatch = '/')
        
    for patch in correct_vs_error_plot_chance['boxes']:
        patch.set(color='red', linewidth=2)
        patch.set(facecolor = 'green' )
        patch.set(hatch = '/')
    for patch in correct_vs_pre_error_plot_chance['boxes']:
        patch.set(color='orange', linewidth=2)
        patch.set(facecolor = 'green' )
        patch.set(hatch = '/')
    for patch in pre_error_vs_error_plot_chance['boxes']:
        patch.set(color='orange', linewidth=2)
        patch.set(facecolor = 'red' )
        patch.set(hatch = '/')
        
    
    if ax_idx == 0:    
        ax.legend([correct_vs_error_plot["boxes"][0], 
                    correct_vs_pre_error_plot["boxes"][0],
                    pre_error_vs_error_plot["boxes"][0]], 
                   ['Correct vs. Error', 'Correct vs. Pre-error', 'Error vs. Pre-error'], 
                   loc='lower left')
    
    for patch in correct_vs_error_plot_chance['boxes']:
        patch.set(alpha = 0.5)
    for patch in correct_vs_pre_error_plot_chance['boxes']:
        patch.set(alpha = 0.5)
    for patch in pre_error_vs_error_plot_chance['boxes']:
        patch.set(alpha = 0.5)


    if ax_idx == 0:
        y_max = 1.01
    elif ax_idx == 1:
        y_max = 1.01
    else:
        y_max = 1

    stat_results(correct_vs_error[ax_idx], correct_vs_error_chance[ax_idx], 0-dist,0+dist, y_max,'less')
    stat_results(correct_vs_pre_error[ax_idx], correct_vs_pre_error_chance[ax_idx], 1-dist,1+dist, y_max,'less')
    stat_results(pre_error_vs_error[ax_idx], pre_error_vs_error_chance[ax_idx], 2-dist,2+dist, y_max,'less')
    
    if ax_idx != 0:
        ax.annotate(titles[ax_idx],(-0.5,0.62))
    ax.spines[['right', 'top']].set_visible(False)

# axs[0,0].set_title("C2")
# axs[0,1].set_title("P2")
# axs[1,0].set_title("P3")
# axs[1,1].set_title("P4")

axs[0,0].get_yaxis().set_ticks([])
axs[0,1].get_yaxis().set_ticks([])
axs[1,0].get_yaxis().set_ticks([])
axs[1,1].get_yaxis().set_ticks([])
axs[0,0].get_xaxis().set_ticks([])
axs[0,1].get_xaxis().set_ticks([])
axs[1,0].get_xaxis().set_ticks([])
axs[1,1].get_xaxis().set_ticks([])

fig.supylabel('Alignment index (-)')

# axs[1,0].set_xticks(np.arange(0, len(ticks)), ticks, rotation=45)
# axs[1,1].set_xticks(np.arange(0, len(ticks)), ticks, rotation=45)

plt.tight_layout()
plt.savefig("alignment_index2.svg",dpi=300)

