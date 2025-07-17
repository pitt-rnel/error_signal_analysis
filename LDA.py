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
from sklearn.decomposition import FactorAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
# %matplotlib qt

# Parameters ##################################################################

file_names = [
     'CRS08_28L_11_data.mat',
 ]

# Delay between data and behavior
d = 10
# Length of windows to be analyzed
D = 10

# Data reading ################################################################

file_name = file_names[0]
dir_path = pathlib.Path(os.getcwd(),"Data",file_name)
mat = scipy.io.loadmat(dir_path.__str__())
frm = mat["frm"]
kin = mat["kin"]
targ_pos = mat["targ_pos"]
phase = mat["phase"][0]
phase_name = mat["phase_name"][0]
phase_change_idx = np.where(np.diff(phase) != 0)[0]

# Distance computation ########################################################
    
distance = np.zeros((kin.shape[0],2))
for i in range(kin.shape[0]):
    distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)

# Epochs definition ###########################################################

idx_error   = np.where(np.logical_and(np.diff(abs_distance)>0,np.diff(abs_distance)<0.1))[0]
idx_error = [i for i in idx_error if (phase_name[phase[i]-1][0]=='Reach' or phase_name[phase[i]-1][0]=='Center')]

idx_correct = np.where(np.diff(abs_distance)<0)[0]
idx_correct = [i for i in idx_correct if (phase_name[phase[i]-1][0]=='Reach' or phase_name[phase[i]-1][0]=='Center')]

idx_pre_error = [i for i in idx_correct if bool(set(idx_error) & set(range(i,i+d+1)))]
idx_correct = [i for i in idx_correct if i not in idx_pre_error]
        
types = np.zeros(len(abs_distance))
types[idx_error] = -1
types[idx_pre_error] = 1
types[idx_correct] = 2

idx_switch_yellow = [i for i in range(len(idx_pre_error)-1) if np.diff(idx_pre_error)[i] > 1]
idx_switch_yellow.insert(0,0)

# Dim reduction ###############################################################

transformer = FactorAnalysis(n_components=20)
transformer.fit(frm)
frm_ = transformer.transform(frm)

# Batching ####################################################################

X = []
y = []

for i in range(round(len(types)/D)):
    if np.all(types[(i*D):((i+1)*D)] == -1):
        y.append(-1)
        X.append((frm_[(i*D):((i+1)*D),:]).reshape(D*frm_.shape[1]))
    if np.all(types[(i*D):((i+1)*D)] == 2):
        y.append(2)
        X.append((frm_[(i*D):((i+1)*D),:]).reshape(D*frm_.shape[1]))
for i in range(len(idx_switch_yellow)):
    y.append(1)
    X.append((frm_[idx_pre_error[idx_switch_yellow[i]+1]:(idx_pre_error[idx_switch_yellow[i]+1]+D),:]).reshape(D*frm_.shape[1]))
        
y = np.array(y)
X = np.array(X)
        
# LDA #########################################################################

lda = LDA(n_components=2)
X_r = lda.fit(X, y).transform(X)
    
# Results plots ###############################################################
import matplotlib
font = {
        'size'   : 17}
matplotlib.rc('font', **font)
fig, axs = plt.subplots()
for c, i, label in zip(["tab:green","tab:orange","tab:red"], [2, 1,-1], ["Correct","Pre-error","Error"]):
    axs.scatter(X_r[y == i, 0], X_r[y == i, 1], c=c,label = label)
axs.set_xlabel("LDA axis 1 (-)")
axs.set_ylabel("LDA axis 2 (-)")
# axs.grid()
plt.legend(loc = 'lower right')
axs.spines[['right', 'top']].set_visible(False)
plt.yticks([], [])
plt.xticks([], [])
fig.tight_layout()
plt.savefig('LDA.svg', dpi=300)


