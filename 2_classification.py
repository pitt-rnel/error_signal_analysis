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
# %matplotlib qt

# Parameters ##################################################################
file_names = [
     'CRS02_1809_5_data.mat',
     'CRS02_1811_3_data.mat',
     'CRS02_1816_5_data.mat',
     'CRS02_1820_3_data.mat',
     'CRS02_1823_3_data.mat',
     'CRS02_1823_4_data.mat',
     'CRS02_1827_3_data.mat',
     'CRS02_1835_3_data.mat',
     'CRS02_1836_3_data.mat',
     'CRS02_1849_5_data.mat',
     'CRS02_1849_13_data.mat',
     'CRS02_1858_9_data.mat',
     'CRS02_1865_3_data.mat',
     'CRS02_1866_3_data.mat',
     'CRS02_1868_3_data.mat',
     'CRS02_1871_8_data.mat',
     'CRS02_1877_5_data.mat',
     'CRS02_1883_3_data.mat',
     'CRS02_1883_6_data.mat',
     'CRS02_1885_3_data.mat',
     'CRS02_1889_4_data.mat',
     'CRS02_1903_6_data.mat',
     'CRS02_1904_3_data.mat',
     'CRS02_1905_3_data.mat',
     'CRS02_1906_5_data.mat',
     'CRS02_1914_3_data.mat',
     'CRS02_1922_3_data.mat',
     'CRS02_1925_5_data.mat',
    'CRS02_1926_7_data.mat',
    'CRS02_1931_5_data.mat',
    'CRS02_1932_3_data.mat',
    'CRS02_1934_5_data.mat',
    'CRS02_1934_9_data.mat',
    'CRS02_1935_7_data.mat',
    'CRS02_1936_4_data.mat',
    'CRS02_1946_3_data.mat',
   'CRS02_1950_7_data.mat',
   'CRS02_1959_5_data.mat',
   'CRS02_1960_7_data.mat',
   'CRS02_1960_9_data.mat',
   'CRS02_1961_7_data.mat',
   'CRS02_1984_10_data.mat',
   'CRS02_1988_6_data.mat',
   'CRS02_2007_10_data.mat',
   'CRS02_2028_3_data.mat',
   'CRS02_2030_8_data.mat',
   'CRS02_2036_7_data.mat',
   'CRS02_2039_7_data.mat',
   'CRS02_2041_5_data.mat',
   'CRS02_2043_15_data.mat',
   'CRS02_2050_6_data.mat',
   'CRS02_2051_21_data.mat',
   'CRS02_2052_5_data.mat',
   'CRS02_2037_4_data.mat',
   'CRS02_2037_5_data.mat',
   'CRS02_2037_9_data.mat',
   'CRS02_2037_10_data.mat',
   'CRS02_2037_11_data.mat',
   'CRS02_2037_12_data.mat',
   'CRS02_2037_13_data.mat',
   'CRS02_2038_8_data.mat',
   'CRS02_2038_11_data.mat',
   'CRS02_2038_12_data.mat',
   'CRS02_2038_14_data.mat',
   'CRS02_2038_15_data.mat',
   'CRS02_2038_16_data.mat',
   'CRS02_2040_7_data.mat',
   'CRS02_2040_12_data.mat',
   'CRS02_2040_13_data.mat',
    'CRS02_2040_14_data.mat',
   'CRS02_2040_15_data.mat',
   'CRS02_2040_16_data.mat',
   'CRS02_2056_9_data.mat',
   'CRS02_2056_15_data.mat',
   'CRS02_2056_16_data.mat',
   'CRS02_2056_17_data.mat',
   'CRS02_2056_18_data.mat',
   'CRS02_2056_20_data.mat',
   'CRS02_2060_8_data.mat',
   'CRS02_2060_10_data.mat',
   'CRS02_2060_11_data.mat',
   'CRS02_2060_12_data.mat',
   'CRS02_2060_13_data.mat',   
'CRS02_2010_10_data.mat',
'CRS02_2010_14_data.mat',
 'CRS02_2010_15_data.mat',
 'CRS02_2010_16_data.mat',
'CRS02_2014_19_data.mat',
'CRS02_2014_20_data.mat',
 'CRS02_2014_21_data.mat',
 'CRS02_2014_22_data.mat',
 'CRS02_2014_23_data.mat',
'CRS02_2017_8_data.mat',
'CRS02_2017_9_data.mat',
'CRS02_2017_12_data.mat',
'CRS02_2017_13_data.mat',
'CRS02_2017_14_data.mat',
'CRS02_2017_15_data.mat',
 'CRS02_2017_17_data.mat',
'CRS02_2017_18_data.mat',
   'CRS07_147L_3_data.mat',
   'CRS07_72H_5_data.mat',
   'CRS07_150L_3_data.mat',
   'CRS07_89H_5_data.mat',
   'CRS07_102H_4_data.mat',
   'CRS07_157L_3_data.mat',
   'CRS07_159L_3_data.mat',
   'CRS07_111H_3_data.mat',
   'CRS07_161L_3_data.mat',
   'CRS07_113H_3_data.mat',
   'CRS07_163L_3_data.mat',
   'CRS07_115H_4_data.mat',
   'CRS07_118H_4_data.mat',
   'CRS07_121H_3_data.mat',
   'CRS07_122H_3_data.mat',
   'CRS07_123H_7_data.mat',
   'CRS07_166L_3_data.mat',
   'CRS07_124H_3_data.mat',
   'CRS07_125H_3_data.mat',
   'CRS07_129H_3_data.mat',
   'CRS07_131H_9_data.mat',
   'CRS07_147H_3_data.mat',
   'CRS07_154H_6_data.mat',
   'CRS07_154H_12_data.mat',
   'CRS07_154H_13_data.mat',
   'CRS07_154H_14_data.mat',
   'CRS07_154H_15_data.mat',
   'CRS07_154H_16_data.mat',
   'CRS07_162H_4_data.mat',
   'CRS07_162H_9_data.mat',
   'CRS07_162H_10_data.mat',
   'CRS07_162H_11_data.mat',
   'CRS07_162H_12_data.mat',
   'CRS07_162H_13_data.mat',
   'CRS08_8L_4_data.mat',
   'CRS08_6H_3_data.mat',
   'CRS08_8H_3_data.mat',
   'CRS08_14H_3_data.mat',
   'CRS08_15H_3_data.mat',
   'CRS08_15H_5_data.mat',
   'CRS08_16L_6_data.mat',
   'CRS08_17L_3_data.mat',
   'CRS08_18L_3_data.mat',
   'CRS08_20L_6_data.mat',
   'CRS08_28L_8_data.mat',
   'CRS08_28L_11_data.mat',
   'CRS08_30L_5_data.mat',
   'CRS08_30L_7_data.mat',
   'CRS08_32L_6_data.mat',
   'CRS08_32L_9_data.mat',
   'CRS08_35L_6_data.mat',
   'CRS08_35L_10_data.mat',
   'CRS08_37L_5_data.mat',
   'CRS08_39L_5_data.mat',
   'CRS08_41L_9_data.mat',
   'CRS08_41L_13_data.mat',
   'CRS08_43L_5_data.mat',
   'CRS08_22H_4_data.mat',
   'CRS08_28H_3_data.mat',
   'CRS08_29H_3_data.mat',
   'CRS08_30H_3_data.mat',
   'CRS08_30H_5_data.mat',
   'CRS08_38H_3_data.mat',
   'CRS08_65L_3_data.mat',
   'CRS08_41H_7_data.mat',
   'CRS08_42H_4_data.mat',
   'CRS08_72L_5_data.mat',
   'CRS08_47H_7_data.mat',
   'CRS08_51H_3_data.mat',
   'CRS08_52H_3_data.mat',
   'CRS08_52H_4_data.mat',
   'CRS08_52H_5_data.mat',
   'CRS08_52H_6_data.mat',
   'CRS08_52H_7_data.mat',
   'CRS08_53H_6_data.mat',
   'CRS08_53H_7_data.mat',
   'CRS08_53H_8_data.mat',
   'CRS08_53H_9_data.mat',
   'CRS08_54H_3_data.mat',
   'CRS08_54H_4_data.mat',
   'CRS08_54H_6_data.mat',
   'CRS08_54H_7_data.mat',
   'CRS08_54H_8_data.mat',
   'CRS08_55H_5_data.mat',
   'CRS08_55H_6_data.mat',
   'CRS08_55H_8_data.mat',
   'CRS08_55H_9_data.mat',
   'CRS08_56H_4_data.mat',
   'CRS08_56H_5_data.mat',
   'CRS08_56H_8_data.mat',
   'CRS08_56H_9_data.mat',
   'CRS08_57H_10_data.mat',
   'CRS08_57H_11_data.mat',
   'CRS08_57H_12_data.mat',
   'CRS08_58H_4_data.mat',
   'CRS08_58H_5_data.mat',
   'CRS08_58H_10_data.mat',
   'CRS08_58H_11_data.mat',
   'CRS08_59H_3_data.mat',
   'CRS08_59H_4_data.mat',
   'CRS08_59H_12_data.mat',
   'CRS08_59H_13_data.mat',
   'CRS07_179H_3_data.mat',
 ]

# Delay between data and behavior
d = 4
# Length of windows to be analyzed
D = 4
# K_fold
K = 4
# Plotting parameter
alpha = 0.5

# Data reading ################################################################

file_name = file_names[-1]
print(file_name)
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
    # elif np.all(types[(i*D):((i+1)*D)] == 1):
    #     y.append(-1)
    #     idx_plot.append(i*D)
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
        # elif np.all(types[(i*D):((i+1)*D)] == 1):
        #     X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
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
        if c[i,1] > 0.3:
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
# Classification results ######################################################

print('Classification accuracy: ' + str(sum_correct/sum_total))
print('Chance level: ' + str(len(np.where(y == 2)[0])/len(y)))    