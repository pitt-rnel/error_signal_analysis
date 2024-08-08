# -*- coding: utf-8 -*-
"""
Created on Fri Aug  2 13:37:37 2024

@author: CAG329
"""


# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import KFold
from sklearn.decomposition import FactorAnalysis
import pomegranate as pg
from pomegranate.bayes_classifier import BayesClassifier
from pomegranate.distributions import *
from sklearn.naive_bayes import GaussianNB
from tqdm import tqdm
from scipy import stats

# %matplotlib qt

# Parameters ##################################################################

file_names_CRS02b = [
      'CRS02_1849_5_data.mat', #######
    #    'CRS02_1849_13_data.mat',
    #   'CRS02_1858_9_data.mat',#######
    #   'CRS02_1865_3_data.mat',#######
    #   'CRS02_1877_5_data.mat',#######
        'CRS02_1883_3_data.mat',
    #    'CRS02_1883_6_data.mat',
        'CRS02_1906_5_data.mat',
    #   'CRS02_1935_7_data.mat',
    # 'CRS02_1959_5_data.mat',#######
    # 'CRS02_1961_7_data.mat',####### EEG
    # 'CRS02_2007_10_data.mat',#######
    'CRS02_2028_3_data.mat',
    'CRS02_2030_8_data.mat',
    # 'CRS02_2041_5_data.mat',
    'CRS02_2043_15_data.mat',
    'CRS02_2051_21_data.mat',

 ]

file_names_CRS07 = [
    # 'CRS07_147L_3_data.mat',    #######
    # 'CRS07_102H_4_data.mat',#######
   'CRS07_157L_3_data.mat',
    # 'CRS07_118H_4_data.mat',#######
    # 'CRS07_147H_3_data.mat',#######
   'CRS07_176H_3_data.mat',
    # 'CRS07_179H_3_data.mat',

 ]

file_names_CRS08 = [
    'CRS08_28L_11_data.mat',
   'CRS08_35L_6_data.mat',
    'CRS08_35L_10_data.mat',
    # 'CRS08_22H_4_data.mat', #####
   'CRS08_47H_7_data.mat',
   'CRS08_51H_3_data.mat',
   'CRS08_53H_9_data.mat',
 ]

# Delay between data and behavior
d = 10
# Length of windows to be analyzed
D = 10
# K_fold
K = 4
# Plotting parameter
alpha = 0.5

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

accuracies = {}
chance_levels = {}
ang_error_detected = {}
ang_error_not_detected = {}

for file_names_idx,file_names in enumerate([file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
# for file_names_idx,file_names in enumerate([file_names_CRS02b]):

    accuracies[file_names_idx] = []
    chance_levels[file_names_idx] = []
    ang_error_detected[file_names_idx] = []
    ang_error_not_detected[file_names_idx] = []

    for file_name_idx, file_name in enumerate(tqdm(file_names)):
    
        dir_path = pathlib.Path(os.getcwd(),"data",file_name)
        mat = scipy.io.loadmat(dir_path.__str__())
        frm = mat["frm"]
        frs = mat["frs"]
        kin = mat["kin"]
        targ_pos = mat["targ_pos"]
        phase = mat["phase"][0]
        phase_name = mat["phase_name"][0]
        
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
                
                
        # Batching ####################################################################
        
        targ_indexes = []
        y = []
        idx_plot = []
        for i in range(round(len(types)/D)):
            if np.all(types[(i*D):((i+1)*D)] == -1):
                y.append(-1)
                idx_plot.append(i*D)
                targ_indexes.append(target_idx_id(targ_pos[i*D,:]))
            elif np.all(types[(i*D):((i+1)*D)] == 1):
                y.append(-1)
                idx_plot.append(i*D)
                targ_indexes.append(target_idx_id(targ_pos[i*D,:]))
            elif np.all(types[(i*D):((i+1)*D)] == 2):
                y.append(2)
                idx_plot.append(i*D)
                targ_indexes.append(target_idx_id(targ_pos[i*D,:]))
                
        y = np.array(y)
        idx_plot = np.array(idx_plot)
        targ_indexes = np.array(targ_indexes)
    
        # CV Bayes ####################################################################
        
        phase_change_idx = np.where(np.diff(phase) != 0)[0]
        sum_total = 0
        sum_correct = 0
        ang_error_detected_temp = []
        ang_error_not_detected_temp = []
        # kf = KFold(n_splits=K)
        for i_ in range(8):
        # for i_ in [[1,2],[3,4],[5,6],[7,0]]:
            # print(i_)
        # for i_, (idx_train, idx_test) in enumerate(kf.split(y)):
            idx_train = np.where(targ_indexes != i_)[0]
            idx_test = np.where(targ_indexes == i_)[0]
            # idx_train = np.nonzero(np.invert(np.in1d(targ_indexes,i_)))[0]
            # idx_test = np.nonzero(np.in1d(targ_indexes,i_))[0]
            X = []
        
            # Dim reduction ###########################################################
            
            idx_test_lda = np.arange(idx_plot[idx_test][0],idx_plot[idx_test][-1]+D)
            idx_train_lda = [i for i in range(frm.shape[0]) if i not in idx_test_lda]
          
            transformer = FactorAnalysis(n_components=20)
            transformer.fit(frm[idx_train_lda,:])
            frm_ = transformer.transform(frm)
                
            for i in range(round(len(types)/D)):
                if np.all(types[(i*D):((i+1)*D)] == -1):
                    X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
                elif np.all(types[(i*D):((i+1)*D)] == 1):
                    X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
                elif np.all(types[(i*D):((i+1)*D)] == 2):
                    X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
                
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
                if c[i,1] > 0.1:
                    X_r[i] = 1
                
            # X_r = gnb.predict(X[idx_test])
            
            y_test = y[idx_test]
            y_test[y_test==-1]=0
            y_test[y_test==2]=1
            sum_total += len(y_test)
            sum_correct += len(np.where(X_r == y_test)[0])
            
            ang_error_detected_temp.append(angular_error[idx_plot[idx_test[np.where(X_r ==0)[0]]]])
            ang_error_not_detected_temp.append(angular_error[idx_plot[idx_test[np.where(X_r ==1)[0]]]])
    
        # Classification results ######################################################
        
        accuracies[file_names_idx].append(sum_correct/sum_total)
        chance_levels[file_names_idx].append(len(np.where(y == 2)[0])/len(y))
        ang_error_detected[file_names_idx].append(np.mean(np.hstack(ang_error_detected_temp)))
        ang_error_not_detected[file_names_idx].append(np.mean(np.hstack(ang_error_not_detected_temp)))

# Plot results ################################################################

fig, axs = plt.subplots(1, 2)
ticks = ['P2', 'P3', 'P4']
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0] 

axs[0].bar(x1,[np.mean(chance_levels[0]),np.mean(chance_levels[1]),np.mean(chance_levels[2])],
        yerr=[np.std(chance_levels[0])/np.sqrt(len(chance_levels[0])),
              np.std(chance_levels[1])/np.sqrt(len(chance_levels[1])),
              np.std(chance_levels[2])/np.sqrt(len(chance_levels[2]))], width = barWidth)
axs[0].bar(x2,[np.mean(accuracies[0]),np.mean(accuracies[1]),np.mean(accuracies[2])],
        yerr=[np.std(accuracies[0])/np.sqrt(len(accuracies[0])),
              np.std(accuracies[1])/np.sqrt(len(accuracies[1])),
              np.std(accuracies[2])/np.sqrt(len(accuracies[2]))], width = barWidth)
axs[0].set_ylabel("Classification accuracy [-]")
axs[0].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
axs[0].grid()

res_stats_CRS02 = stats.ttest_rel(accuracies[0], chance_levels[0],alternative='greater')
y_max = max([np.mean(accuracies[0]),np.mean(chance_levels[0])]) + 0.05
axs[0].plot([0.175,0.525],[y_max,y_max],c='k')
if res_stats_CRS02.pvalue < 0.001:
    axs[0].annotate("***",xy = (0.35,y_max), ha='center')
elif res_stats_CRS02.pvalue < 0.01:
    axs[0].annotate("**",xy = (0.35,y_max), ha='center')
elif res_stats_CRS02.pvalue < 0.05:
    axs[0].annotate("*",xy = (0.35,y_max), ha='center')
else:
    axs[0].annotate("n.s.",xy = (0.35,y_max), ha='center')
res_stats_CRS07 = stats.ttest_rel(accuracies[1], chance_levels[1],alternative='greater')
y_max = max([np.mean(accuracies[1]),np.mean(chance_levels[1])]) + 0.05
axs[0].plot([1.175,1.525],[y_max,y_max],c='k')
if res_stats_CRS07.pvalue < 0.001:
    axs[0].annotate("***",xy = (1.35,y_max), ha='center')
elif res_stats_CRS07.pvalue < 0.01:
    axs[0].annotate("**",xy = (1.35,y_max), ha='center')
elif res_stats_CRS07.pvalue < 0.05:
    axs[0].annotate("*",xy = (1.35,y_max), ha='center')
else:
    axs[0].annotate("n.s.",xy = (1.35,y_max), ha='center')
res_stats_CRS08 = stats.ttest_rel(accuracies[2], chance_levels[2],alternative='greater')
y_max = max([np.mean(accuracies[2]),np.mean(chance_levels[2])]) + 0.05
axs[0].plot([2.175,2.525],[y_max,y_max],c='k')
if res_stats_CRS08.pvalue < 0.001:
    axs[0].annotate("***",xy = (2.35,y_max), ha='center')
elif res_stats_CRS08.pvalue < 0.01:
    axs[0].annotate("**",xy = (2.35,y_max), ha='center')
elif res_stats_CRS08.pvalue < 0.05:
    axs[0].annotate("*",xy = (2.35,y_max), ha='center')
else:
    axs[0].annotate("n.s.",xy = (2.35,y_max), ha='center')


axs[1].bar(x1,[np.mean(ang_error_not_detected[0]),np.mean(ang_error_not_detected[1]),np.mean(ang_error_not_detected[2])],
        yerr=[np.std(ang_error_not_detected[0])/np.sqrt(len(ang_error_not_detected[0])),
              np.std(ang_error_not_detected[1])/np.sqrt(len(ang_error_not_detected[1])),
              np.std(ang_error_not_detected[2])/np.sqrt(len(ang_error_not_detected[2]))], width = barWidth)
axs[1].bar(x2,[np.mean(ang_error_detected[0]),np.mean(ang_error_detected[1]),np.mean(ang_error_detected[2])],
        yerr=[np.std(ang_error_detected[0])/np.sqrt(len(ang_error_detected[0])),
              np.std(ang_error_detected[1])/np.sqrt(len(ang_error_detected[1])),
              np.std(ang_error_detected[2])/np.sqrt(len(ang_error_detected[2]))], width = barWidth)
axs[1].set_ylabel("Angular error [°]")
axs[1].set_xticks([r + barWidth for r in range(len(ticks))],ticks)
axs[1].grid()

res_stats_CRS02 = stats.ttest_rel(ang_error_not_detected[0], ang_error_detected[0],alternative='less')
y_max = max([np.mean(ang_error_not_detected[0]),np.mean(ang_error_detected[0])]) + 5
axs[1].plot([0.175,0.525],[y_max,y_max],c='k')
if res_stats_CRS02.pvalue < 0.001:
    axs[1].annotate("***",xy = (0.35,y_max), ha='center')
elif res_stats_CRS02.pvalue < 0.01:
    axs[1].annotate("**",xy = (0.35,y_max), ha='center')
elif res_stats_CRS02.pvalue < 0.05:
    axs[1].annotate("*",xy = (0.35,y_max), ha='center')
else:
    axs[1].annotate("n.s.",xy = (0.35,y_max), ha='center')
res_stats_CRS07 = stats.ttest_rel(ang_error_not_detected[1], ang_error_detected[1],alternative='less')
y_max = max([np.mean(ang_error_not_detected[1]),np.mean(ang_error_detected[1])]) + 5
axs[1].plot([1.175,1.525],[y_max,y_max],c='k')
if res_stats_CRS07.pvalue < 0.001:
    axs[1].annotate("***",xy = (1.35,y_max), ha='center')
elif res_stats_CRS07.pvalue < 0.01:
    axs[1].annotate("**",xy = (1.35,y_max), ha='center')
elif res_stats_CRS07.pvalue < 0.05:
    axs[1].annotate("*",xy = (1.35,y_max), ha='center')
else:
    axs[1].annotate("n.s.",xy = (0.35,y_max), ha='center')
res_stats_CRS08 = stats.ttest_rel(ang_error_not_detected[2], ang_error_detected[2],alternative='less')
y_max = max([np.mean(ang_error_not_detected[2]),np.mean(ang_error_detected[2])]) + 5
axs[1].plot([2.175,2.525],[y_max,y_max],c='k')
if res_stats_CRS08.pvalue < 0.001:
    axs[1].annotate("***",xy = (2.35,y_max), ha='center')
elif res_stats_CRS08.pvalue < 0.01:
    axs[1].annotate("**",xy = (2.35,y_max), ha='center')
elif res_stats_CRS08.pvalue < 0.05:
    axs[1].annotate("*",xy = (2.35,y_max), ha='center')
else:
    axs[1].annotate("n.s.",xy = (2.35,y_max), ha='center')

fig.tight_layout()
plt.savefig('classification_targetCV.png', dpi=200)
