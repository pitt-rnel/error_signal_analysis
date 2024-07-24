# -*- coding: utf-8 -*-
"""
Created on Wed Jun 12 11:34:37 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from sklearn.decomposition import FactorAnalysis
import pomegranate as pg
from pomegranate.bayes_classifier import BayesClassifier
from pomegranate.distributions import *
from sklearn.naive_bayes import GaussianNB
# %matplotlib qt

# Parameters ##################################################################

file_names = [
 # 'CRS08_96L_3_data.mat',
 # 'CRS08_96L_4_data.mat',
 # 'CRS08_97L_3_data.mat',
 # 'CRS08_97L_4_data.mat',
  'CRS08_97L_5_data.mat',
  # 'CRS08_97L_6_data.mat',
 # 'CRS08_97L_9_data.mat',
  # 'CRS08_97L_10_data.mat',
 # 'CRS02_2148_3_data.mat',
    # 'CRS02_2148_4_data.mat',
 # 'CRS02_2148_7_data.mat',
   # 'CRS02_2148_8_data.mat',
   # 'CRS02_2148_9_data.mat'
 ]

# Data reading ################################################################

file_name = file_names[0]
dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
mat = scipy.io.loadmat(dir_path.__str__())
frm = mat["frm"]
kin = mat["kin"]
targ_pos = mat["targ_pos"]
phase = mat["phase"][0]
phase_name = mat["phase_name"][0]
classifier_output = mat["classifier_output"][:,0]

# prob_error = mat["prob_error"][:,0]

# Distance computation ########################################################
    
distance = np.zeros((kin.shape[0],2))
for i in range(kin.shape[0]):
    distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)

# Ignore classifier if not in Reach phase #####################################

classifier_output[np.where(phase!=3)[0]] = 0
# prob_error[prob_error>0.9]=1
# prob_error[prob_error<0.1]=0
# prob_error[np.where(phase!=3)[0]] = 0

# Plot results ################################################################

classifier_change_idx = np.where(np.diff(classifier_output) != 0)[0]
# classifier_change_idx = np.where(np.diff(prob_error) != 0)[0]
phase_change_idx = np.where(np.diff(phase) != 0)[0]

fig,axs=plt.subplots()
axs.plot(abs_distance)
for i in phase_change_idx:
    if phase_name[phase[i+1]-1][0] == 'FailSafe1':
        axs.axvline(x=i,c='r',linestyle='--')
    elif phase_name[phase[i+1]-1][0] == 'Reach':
        axs.axvline(x=i,c='k',linestyle='--')

idx_error_detected_start = []
for i__,i in enumerate(classifier_change_idx):
    # if prob_error[i+1] == 1:
    if classifier_output[i+1] == -1:
        idx_error_detected_start.append(i__)
for i in idx_error_detected_start:
    plt.axvspan(classifier_change_idx[i], classifier_change_idx[i+1], facecolor='0.2', alpha=0.5)

fig.tight_layout()