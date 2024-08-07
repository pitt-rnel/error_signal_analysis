# -*- coding: utf-8 -*-
"""
Created on Fri May 10 11:06:09 2024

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
from sklearn.naive_bayes import ComplementNB

# %matplotlib qt

# Parameters ##################################################################
file_names = [
     'CRS07_179H_3_data.mat',
 ]

# Delay between data and behavior
d = 10
# Length of windows to be analyzed
D = 10
# K_fold
K = 4


# Data reading ################################################################

file_name = file_names[0]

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

# Computation of angular error ################################################
angular_error_temp = []
alpha = np.diff(kin,axis=0)
beta = -np.array([kin[:,0] - targ_pos[:,1],kin[:,1] - targ_pos[:,0]])[:,1:].T
for j in range(alpha.shape[0]):
    angular_error_temp.append(np.arccos((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))*180/np.pi)
# fig,axs=plt.subplots()
# axs.plot(angular_error_temp)
angular_error_temp = np.array(angular_error_temp)
# Remove the velocity part ####################################################

# vel = np.diff(kin,axis=0)
# P = np.matmul(np.linalg.inv(np.matmul(vel.T,vel)),np.matmul(vel.T,frm[:-1,:])) 
# record_tilde = np.matmul(vel,P)
# frm[:-1,:] = frm[:-1,:] - record_tilde

# Epochs definition ###########################################################

idx_error   = np.where(np.logical_and(np.diff(abs_distance)>0,np.diff(abs_distance)<0.1))[0]
idx_error = [i for i in idx_error if phase_name[phase[i]-1][0]=='Reach']

idx_correct = np.where(np.diff(abs_distance)<0)[0]
idx_correct = [i for i in idx_correct if phase_name[phase[i]-1][0]=='Reach']

idx_pre_error = []
for i in range(len(np.diff(abs_distance))):
    if i in idx_correct and bool(set(idx_error) & set(range(i,i+d+1))):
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
        
print(len(np.where(types == -1)[0])/len(np.where(types == 2)[0]))
        
# Batching ####################################################################

y = []
idx_plot = []
for i in range(round(len(types)/D)):
    if np.all(types[(i*D):((i+1)*D)] == -1):
        y.append(-1)
        idx_plot.append(i*D)
    elif np.all(types[(i*D):((i+1)*D)] == 1):
        y.append(-1)
        idx_plot.append(i*D)
    elif np.all(types[(i*D):((i+1)*D)] == 2):
        y.append(2)
        idx_plot.append(i*D)
        
y = np.array(y)
idx_plot = np.array(idx_plot)

# # CV LDA ######################################################################

# threshold = -2
# phase_change_idx = np.where(np.diff(phase) != 0)[0]

# kf = KFold(n_splits=K)
# for i_, (idx_train, idx_test) in enumerate(kf.split(y)):
#     X = []

#     # Dim reduction ###########################################################
    
#     idx_test_lda = np.arange(idx_plot[idx_test][0],idx_plot[idx_test][-1]+D)
#     idx_train_lda = [i for i in range(frm.shape[0]) if i not in idx_test_lda]
  
#     transformer = FactorAnalysis(n_components=20)
#     transformer.fit(frm[idx_train_lda,:])
#     frm_ = transformer.transform(frm)
        
#     for i in range(round(len(types)/D)):
#         if np.all(types[(i*D):((i+1)*D)] == -1):
#             X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
#         elif np.all(types[(i*D):((i+1)*D)] == 1):
#             X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
#         elif np.all(types[(i*D):((i+1)*D)] == 2):
#             X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
        
#     X = np.array(X)
    
#     lda = LinearDiscriminantAnalysis()
#     lda.fit(X[idx_train], y[idx_train])
    
#     X_r = lda.transform(X[idx_test])
    
#     fig,axs=plt.subplots()
#     axs.plot(abs_distance)
#     idx_thr = np.where(X_r < threshold)[0]
    
#     axs.scatter(idx_plot[idx_test[idx_thr]],abs_distance[idx_plot[idx_test[idx_thr]]],c='r',label='Error detected')
#     for i in phase_change_idx:
#         if phase_name[phase[i+1]-1][0] == 'FailSafe1':
#             axs.axvline(x=i,c='r',linestyle='--')
#         elif phase_name[phase[i+1]-1][0] == 'Reach':
#             axs.axvline(x=i,c='k',linestyle='--')

#     fig.tight_layout()



# CV Bayes ####################################################################

phase_change_idx = np.where(np.diff(phase) != 0)[0]
sum_total = 0
sum_correct = 0
kf = KFold(n_splits=K)
for i_, (idx_train, idx_test) in enumerate(kf.split(y)):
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
    # gnb = GaussianNB()
    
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
    
    fig,axs=plt.subplots()
    axs.plot(abs_distance)
    idx_thr = np.where(X_r ==0)[0]
    
    axs.scatter(idx_plot[idx_test[idx_thr]],abs_distance[idx_plot[idx_test[idx_thr]]],c=c[idx_thr][:,0],label='Error detected')
    for i in phase_change_idx:
        if phase_name[phase[i+1]-1][0] == 'FailSafe1':
            axs.axvline(x=i,c='r',linestyle='--')
        elif phase_name[phase[i+1]-1][0] == 'Reach':
            axs.axvline(x=i,c='k',linestyle='--')
    
    idx_reach_start = []
    for i__,i in enumerate(phase_change_idx):
        if phase_name[phase[i+1]-1][0] == 'Reach':
            idx_reach_start.append(i__)
    for i in idx_reach_start:
        plt.axvspan(phase_change_idx[i], phase_change_idx[i+1], facecolor='0.2', alpha=0.5)

    fig.tight_layout()
    
    fig,axs=plt.subplots()
    axs.hist(angular_error_temp[idx_plot[idx_test[np.where(X_r ==0)[0]]]],alpha=0.5)
    axs.hist(angular_error_temp[idx_plot[idx_test[np.where(X_r ==1)[0]]]],alpha=0.5)
# Classification results ######################################################

print('Classification accuracy: ' + str(sum_correct/sum_total))
print('Chance level: ' + str(len(np.where(y == 2)[0])/len(y)))    