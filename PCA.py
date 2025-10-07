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
# from sklearn.decomposition import PCA
# import random
# %matplotlib qt

# Parameters ##################################################################

file_names = [
       'CRS08_35L_10_data.mat',
 ]

# Delay between data and behavior
d = 10

# Data reading ################################################################

file_name = file_names[0]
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

vel = np.diff(kin.T) 
speed = np.linalg.norm(vel,axis=0)*50
angle = np.zeros(vel.shape[1])
for i in range(vel.shape[1]):
    angle[i] = np.rad2deg(np.arctan2(vel[0,i],vel[1,i]))    
        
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
               
# Removal of silent electrodes ################################################

idx_to_be_removed = np.where((frm>0).sum(axis=0)<0.05*frm.shape[0])     
frm = np.delete(frm,idx_to_be_removed,1)  

# Keep Reach phase ####################################################

idx = [i for i in range(1,len(phase)) if phase[i]>1 and phase_name[phase[i]-1][0]=='Reach']
idx=np.sort(idx)
frm = frm[idx,:]
kin = kin[idx,:]
abs_distance = abs_distance[idx]
distance = distance[idx,:]    
types = types[idx]    
idx_correct = np.where(types == 2)[0]
idx_pre_error = np.where(types == 1)[0]
idx_error = np.where(types == -1)[0] 
vel = vel[:,idx]   
speed = speed[idx]  
angle = angle[idx]  
                
# Control for the number of observations ##################################
     
# import random   
# min_idx = min([len(idx_error),len(idx_correct),len(idx_pre_error)]) 
# idx_error = idx_error[random.sample(range(len(idx_error)),min_idx)]
# idx_correct = idx_correct[random.sample(range(len(idx_correct)),min_idx)]
# idx_pre_error = idx_pre_error[random.sample(range(len(idx_pre_error)),min_idx)]

# PCA #########################################################################

# pca = PCA()
# X_r = pca.fit_transform(frm)

# Plot ########################################################################

# fig = plt.figure()
# ax = fig.add_subplot(projection='3d')
# ax.scatter(X_r[idx_correct,10],X_r[idx_correct,11],X_r[idx_correct,12],c='tab:green')
# ax.scatter(X_r[idx_pre_error,10],X_r[idx_pre_error,11],X_r[idx_pre_error,12],c='tab:orange')
# ax.scatter(X_r[idx_error,10],X_r[idx_error,11],X_r[idx_error,12],c='tab:red')


    
# Plot ########################################################################

import matplotlib
font = {
        'size'   : 12}
matplotlib.rc('font', **font)

bin_size = 20
fig,axes = plt.subplots(1,3, sharex=True,figsize=(6,2.1),subplot_kw={'projection': 'polar'})



a , b=np.histogram(angle[idx_correct-1], bins=np.arange(-180, 180+bin_size, bin_size), density = True)
centers = np.deg2rad(np.ediff1d(b)//2 + b[:-1])
axes[0].bar(centers, a, width=np.deg2rad(bin_size), bottom=0.0, color='tab:green', edgecolor='k')
axes[0].set_theta_zero_location("N")
axes[0].set_theta_direction(-1)
axes[0].set_title('Correct',y=1.2)
axes[0].set_yticks([])

a , b=np.histogram(angle[idx_pre_error-1], bins=np.arange(-180, 180+bin_size, bin_size), density = True)
centers = np.deg2rad(np.ediff1d(b)//2 + b[:-1])
axes[1].bar(centers, a, width=np.deg2rad(bin_size), bottom=0.0, color='tab:orange', edgecolor='k')
axes[1].set_theta_zero_location("N")
axes[1].set_theta_direction(-1)
axes[1].set_title('Pre-error',y=1.2)
axes[1].set_yticks([])

a , b=np.histogram(angle[idx_error-1], bins=np.arange(-180, 180+bin_size, bin_size), density = True)
centers = np.deg2rad(np.ediff1d(b)//2 + b[:-1])
axes[2].bar(centers, a, width=np.deg2rad(bin_size), bottom=0.0, color='tab:red', edgecolor='k')
axes[2].set_theta_zero_location("N")
axes[2].set_theta_direction(-1)
axes[2].set_title('Error',y=1.2)
axes[2].set_yticks([])

fig.tight_layout()
plt.savefig('angles.svg', dpi=300)

###############################################################################

fig,axes = plt.subplots(1,3, sharex=True,figsize=(6,2.1))
matplotlib.rcParams.update({'font.size': 20})

axes[0].hist(speed[idx_correct-1],density=True,bins=np.arange(0, 0.25, 0.01), edgecolor='k', color='tab:green')
axes[0].spines[['right', 'top']].set_visible(False)
axes[1].hist(speed[idx_pre_error-1],density=True,bins=np.arange(0, 0.25, 0.01), edgecolor='k', color='tab:orange')
axes[1].spines[['right', 'top']].set_visible(False)
axes[2].hist(speed[idx_error-1],density=True,bins=np.arange(0, 0.25, 0.01), edgecolor='k', color='tab:red')
axes[2].spines[['right', 'top']].set_visible(False)

axes[1].set_xlabel("Speed (a.u.)")
# axes[0].set_xlim(-0.0, 0.3)
# axes[1].set_xlim(-0.0, 0.3)
# axes[2].set_xlim(-0.0, 0.3)

axes[0].set_yticks([])
axes[1].set_yticks([])
axes[2].set_yticks([])
fig.tight_layout()
plt.savefig('speeds.svg', dpi=300)





        
 