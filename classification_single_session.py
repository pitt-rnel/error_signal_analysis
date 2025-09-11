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
from sklearn.model_selection import KFold
from sklearn.decomposition import FactorAnalysis
from sklearn.naive_bayes import GaussianNB
import matplotlib.ticker as ticker
# %matplotlib qt

import matplotlib
font = {'size'   : 17}
matplotlib.rc('font', **font)

# Parameters ##################################################################

# file_names = [ 
#         'CRS02_2010_16_data.mat',
#               ]
# tmin = round(64.65*50)
# tmax = round(67.54*50)
# name = 0
# title = " "

# file_names = [
#       'CRS02_2010_16_data.mat',
#   ]
# tmax = round(50*87.25)
# tmin = round(50*83.3)
# name = 1
# title = "Target orbiting"

# file_names = [
#       'CRS02_2010_16_data.mat',
#   ]
# tmax = round(50*41.53)
# tmin = round(50*36.65)
# name = 2
# title = "Target overshoot"

file_names = [
      'CRS08_28L_11_data.mat',
  ]
tmax = round(50*64.15)
tmin = round(50*62.5)
name = 3
title = "Correct control"

# file_names = [
#       'CRS08_28L_11_data.mat',
#   ]
# tmax = round(50*245.5)
# tmin = round(50*233)
# name = 4
# title = "Control bias"

# Delay between data and behavior
d = 4
# Length of windows to be analyzed
D = 4
# K_fold
K = 8
# Plot parameter
alpha = 0.25
nu = 0.02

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
phase_change_idx = np.where(np.diff(phase) != 0)[0]

# Distance computation ########################################################
    
distance = np.zeros((kin.shape[0],2))
for i in range(kin.shape[0]):
    distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)

# Epochs definition ###########################################################

idx_error   = np.where(np.logical_and(np.diff(abs_distance)>0,np.diff(abs_distance)<0.1))[0]
idx_error = [i for i in idx_error if phase_name[phase[i]-1][0]=='Reach']

idx_correct = np.where(np.diff(abs_distance)<0)[0]
idx_correct = [i for i in idx_correct if phase_name[phase[i]-1][0]=='Reach']

idx_pre_error = [i for i in idx_correct if bool(set(idx_error) & set(range(i,i+d+1)))]
idx_correct = [i for i in idx_correct if i not in idx_pre_error]
        
types = np.zeros(len(abs_distance))
types[idx_error] = -1
# types[idx_pre_error] = 1
types[idx_correct] = 2
        
print(len(np.where(types == -1)[0])/len(np.where(types == 2)[0]))

# Verification ################################################################

fig,axs=plt.subplots()
t = [i/50 for i in range(len(abs_distance))] 
axs.plot(abs_distance,linewidth=2)

number_failed_trials = 0
for i in phase_change_idx:
    if phase[i] != 1:
        axs.axvline(x=i,c='k',linestyle='--')
        axs.text(i+1, 0.01, phase_name[phase[i+1]-1][0],rotation='vertical')
    if phase_name[phase[i+1]-1][0] == 'FailSafe1':
        number_failed_trials += 1
print("Number of failed trials = " + str(number_failed_trials))

idx_switch_green = [i for i in range(len(idx_correct)-1) if np.diff(idx_correct)[i] > 1]
for i in range(len(idx_switch_green)-1):
    if i == 0:
        axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha,label='Ground-truth error increase')
    else:
        axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha)    
axs.axvspan(idx_correct[idx_switch_green[-1]+1], idx_correct[-1], color='green', alpha=0.2)
        
idx_switch_red = [i for i in range(len(idx_error)-1) if np.diff(idx_error)[i] > 1]
idx_switch_red.insert(0,0)
for i in range(len(idx_switch_red)-1):
    if i == 0:
        axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha,label='Ground-truth error increase')
    else:
        axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha)
axs.axvspan(idx_error[idx_switch_red[-1]+1], idx_error[-1], color='red', alpha=0.2)

# idx_switch_yellow = [i for i in range(len(idx_pre_error)-1) if np.diff(idx_pre_error)[i] > 1]
# idx_switch_yellow.insert(0,0)
# for i in range(len(idx_switch_yellow)-1):
#     if i == 0:
#         axs.axvspan(idx_pre_error[idx_switch_yellow[i]+1], idx_pre_error[idx_switch_yellow[i+1]], color='yellow', alpha=alpha,label='Ground-truth error increase')
#     else:
#         axs.axvspan(idx_pre_error[idx_switch_yellow[i]+1], idx_pre_error[idx_switch_yellow[i+1]], color='yellow', alpha=alpha)
# axs.axvspan(idx_pre_error[idx_switch_yellow[-1]+1], idx_pre_error[-1], color='yellow', alpha=0.2)

axs.set_xlabel("Time (s)")
axs.set_ylabel("Distance (-)")
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x/50))
axs.xaxis.set_major_formatter(ticks_x)
axs.grid()
fig.tight_layout()

# Removal of silent electrodes ################################################

idx_to_be_removed = np.where((frm>0).sum(axis=0)<0.05*frm.shape[0])     
frm = np.delete(frm,idx_to_be_removed,1)
print(str(len(idx_to_be_removed[0]))+ " electrodes removed.")

# Batching ####################################################################

y = []
idx_plot = []
for i in range(round(len(types)/D)):
    if np.all(types[(i*D):((i+1)*D)] == -1):
        y.append(-1)
        idx_plot.append(i*D)
    elif np.all(types[(i*D):((i+1)*D)] == 2):
        y.append(2)
        idx_plot.append(i*D)

# for i in range(len(idx_switch_yellow)):
#     y.append(1)
#     idx_plot.append(idx_pre_error[idx_switch_yellow[i]+1])

y = np.array(y)
idx_plot = np.array(idx_plot)

# Dim reduction ###############################################################

transformer = FactorAnalysis(n_components=20)
transformer.fit(frm)
frm_ = transformer.transform(frm)

X = []
for i in range(round(len(types)/D)):
    if np.all(types[(i*D):((i+1)*D)] == -1):
        X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
    elif np.all(types[(i*D):((i+1)*D)] == 2):
        X.append((frm_[(i*D-d):((i+1)*D-d),:]).reshape(D*frm_.shape[1]))
X = np.array(X)

# CV Bayes ####################################################################

X_r_global = []
idx_test_global = np.empty(0,dtype=int)
c_global = []
y_test_global = []

sum_total = 0
sum_correct = 0
# kf = KFold(n_splits=K,shuffle=True,random_state=10)
kf = KFold(n_splits=K)

for i_, (idx_train, idx_test) in enumerate(kf.split(y)):

    gnb = GaussianNB(priors=[len(np.where(y == -1)[0])/len(y),len(np.where(y == 2)[0])/len(y)])
    
    X_train = X[idx_train]
    y_train = y[idx_train]
    y_train[y_train==-1]=0
    y_train[y_train==2]=1
    
    gnb.fit(X_train, y_train)
    c = gnb.predict_proba(X[idx_test])
    X_r = np.zeros(len(idx_test))
    for i in range(len(idx_test)):
        if c[i,1] > nu:
            X_r[i] = 1   
    
    y_test = y[idx_test]
    y_test[y_test==-1]=0
    y_test[y_test==2]=1
    sum_total += len(y_test)
    sum_correct += len(np.where(X_r == y_test)[0])
    
    X_r_global = np.hstack((X_r_global,X_r)) 
    idx_test_global = np.hstack((idx_test_global,idx_test)) 
    c_global = np.hstack((c_global,c[:,0])) 
    y_test_global = np.hstack((y_test_global,y_test)) 
    
# Plots ###################################################################

fig,axs=plt.subplots()
axs.plot(abs_distance,linewidth=2, zorder=0)
idx_thr = np.where(X_r_global ==0)[0]
axs.scatter(idx_plot[idx_test_global[idx_thr]],abs_distance[idx_plot[idx_test_global[idx_thr]]],c='k',label='Error detected', zorder=1)    


t = [i/50 for i in range(len(abs_distance))] 

idx_switch_green = [i for i in range(len(idx_correct)-1) if np.diff(idx_correct)[i] > 1]
for i in range(len(idx_switch_green)-1):
    if i == 0:
        axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha,label='Ground-truth error increase')
    else:
        axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha)    
axs.axvspan(idx_correct[idx_switch_green[-1]+1], idx_correct[-1], color='green', alpha=0.2)
        
idx_switch_red = [i for i in range(len(idx_error)-1) if np.diff(idx_error)[i] > 1]
idx_switch_red.insert(0,0)
for i in range(len(idx_switch_red)-1):
    if i == 0:
        axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha,label='Ground-truth error increase')
    else:
        axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha)
axs.axvspan(idx_error[idx_switch_red[-1]+1], idx_error[-1], color='red', alpha=0.2)

# idx_switch_yellow = [i for i in range(len(idx_pre_error)-1) if np.diff(idx_pre_error)[i] > 1]
# idx_switch_yellow.insert(0,0)
# for i in range(len(idx_switch_yellow)-1):
#     if i == 0:
#         axs.axvspan(idx_pre_error[idx_switch_yellow[i]+1], idx_pre_error[idx_switch_yellow[i+1]], color='yellow', alpha=alpha,label='Ground-truth error increase')
#     else:
#         axs.axvspan(idx_pre_error[idx_switch_yellow[i]+1], idx_pre_error[idx_switch_yellow[i+1]], color='yellow', alpha=alpha)
# axs.axvspan(idx_pre_error[idx_switch_yellow[-1]+1], idx_pre_error[-1], color='yellow', alpha=0.2)
    

axs.set_xlabel("Time [s]")
axs.set_ylabel("Distance [m]")
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x/50))
axs.xaxis.set_major_formatter(ticks_x)
axs.grid()
fig.tight_layout()

# Histogram ###################################################################

matplotlib.rcParams.update({'font.size': 15})
fig,axs=plt.subplots(2,1, sharey=True,figsize=(4.8,4.8))
axs[0].hist(c_global[y_test_global==1],density = True,label="Correct control epochs")
axs[1].hist(c_global[y_test_global==0],density = True,color='tab:orange',label="Erroneous control epochs")
axs[1].set_xlabel("Error probability [-]")
axs[0].legend(loc='upper center')
axs[1].legend(loc='upper center')
fig.tight_layout()
plt.savefig("histogram_prob_error_offline.svg",dpi=300)

# Classification results ######################################################

chance_level = max([(y == np.repeat(-1,len(y))).sum()/len(y),
                    (y == np.repeat(2,len(y))).sum()/len(y)])

print('Classification accuracy: ' + str(sum_correct/sum_total))
print('Chance level: ' + str(chance_level))    

# Visualization plot 1 ########################################################

matplotlib.rcParams.update({'font.size': 22})
fig,axs=plt.subplots(figsize=(6.4,3.2))
axs.plot(abs_distance,linewidth=2,zorder=1)

t = [i/50 for i in range(len(abs_distance))] 

# for i in phase_change_idx:
#     if phase[i] != 1:
#         if (phase_name[phase[i+1]-1][0]=="Presentation" or phase_name[phase[i+1]-1][0]=="Reach"):
#             axs.axvline(x=i,c='k',linestyle='--')
#             axs.text(i+1, 0.01, phase_name[phase[i+1]-1][0],rotation='vertical')

idx_switch_green = [i for i in range(len(idx_correct)-1) if np.diff(idx_correct)[i] > 1]
for i in range(len(idx_switch_green)-1):
    if i == 0:
        axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha,label='Ground-truth error increase',zorder=0)
    else:
        axs.axvspan(idx_correct[idx_switch_green[i]+1], idx_correct[idx_switch_green[i+1]], color='green', alpha=alpha,zorder=0)    
axs.axvspan(idx_correct[idx_switch_green[-1]+1], idx_correct[-1], color='green', alpha=0.2)
        
idx_switch_red = [i for i in range(len(idx_error)-1) if np.diff(idx_error)[i] > 1]
idx_switch_red.insert(0,0)
for i in range(len(idx_switch_red)-1):
    if i == 0:
        axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha,label='Ground-truth error increase',zorder=0)
    else:
        axs.axvspan(idx_error[idx_switch_red[i]+1], idx_error[idx_switch_red[i+1]], color='red', alpha=alpha,zorder=0)
axs.axvspan(idx_error[idx_switch_red[-1]+1], idx_error[-1], color='red', alpha=0.2)

idx_switch_yellow = [i for i in range(len(idx_pre_error)-1) if np.diff(idx_pre_error)[i] > 1]
idx_switch_yellow.insert(0,0)
for i in range(len(idx_switch_yellow)-1):
    if i == 0:
        axs.axvspan(idx_pre_error[idx_switch_yellow[i]+1], idx_pre_error[idx_switch_yellow[i+1]], color='yellow', alpha=alpha,label='Ground-truth error increase')
    else:
        axs.axvspan(idx_pre_error[idx_switch_yellow[i]+1], idx_pre_error[idx_switch_yellow[i+1]], color='yellow', alpha=alpha)
axs.axvspan(idx_pre_error[idx_switch_yellow[-1]+1], idx_pre_error[-1], color='yellow', alpha=0.2)
    
idx_thr = np.where(X_r_global ==0)[0]
axs.scatter(idx_plot[idx_test_global[idx_thr]],abs_distance[idx_plot[idx_test_global[idx_thr]]],c='r',label='Error detected', marker='x',zorder=2,s=150)    

axs.set_xlabel("Time (s)")
axs.set_ylabel("Distance (-)")
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x/50-tmin/50))
axs.xaxis.set_major_formatter(ticks_x)
fig.tight_layout()
axs.set_xlim([tmin, tmax])
axs.set_ylim([-0.01, 0.4])
plt.savefig(str(name) + '_visualization1.svg',dpi=300)

# Visualization plot 2 ########################################################

fig,axs=plt.subplots(figsize=(6.4,2.2))
t = np.arange(len(kin[tmin:tmax,0]))
plt.set_cmap('viridis')

if [targ_pos[tmax,1],targ_pos[tmax,0]] == [0.0,0.2]:
    alpha = -90
elif [targ_pos[tmax,1],targ_pos[tmax,0]] == [0.14,0.14]:
    alpha = 45
elif [targ_pos[tmax,1],targ_pos[tmax,0]] == [0.2,0.0]:
    alpha = 0
elif [targ_pos[tmax,1],targ_pos[tmax,0]] == [-0.14,0.14]:
    alpha = 135
elif [targ_pos[tmax,1],targ_pos[tmax,0]] == [-0.2,0.0]:
    alpha = 180
elif [targ_pos[tmax,1],targ_pos[tmax,0]] == [-0.14,-0.14]:
    alpha = 225
elif [targ_pos[tmax,1],targ_pos[tmax,0]] == [0.0,-0.2]:
    alpha = 270
elif [targ_pos[tmax,1],targ_pos[tmax,0]] == [0.14,-0.14]:
    alpha = 45
    
from matplotlib import  transforms
base = plt.gca().transData
rot = transforms.Affine2D().rotate_deg(alpha)

idx_flags = np.intersect1d(np.array(range(tmin,tmax)),idx_plot[idx_test_global[idx_thr]])
axs.scatter(kin[tmin:tmax,0],kin[tmin:tmax,1],marker='.',c=-t,transform= rot + base)
# axs.scatter(kin[tmin:tmax,0],kin[tmin:tmax,1],marker='.',c=-t)

axs.scatter([0],[0],c='k',marker='s',s=200)
axs.scatter(0.2,0,c='k',marker='o',s=100)
axs.scatter(kin[idx_flags,0],kin[idx_flags,1],c='r',marker='x',s=75,transform= rot + base)
if name ==3:    
    axs.annotate('Start', xy=(0, 0), xytext=(0.019,0.019),
                arrowprops=dict(facecolor='black', shrink=0.05),
                bbox = dict(boxstyle="round", fc="0.8"))
    axs.annotate('Target', xy=(0.2, 0), 
                  xytext=(0.2+0.019, 0+0.019),
                arrowprops=dict(facecolor='orange', shrink=0.05),
                bbox = dict(boxstyle="round", fc="0.8"))
circle2 = plt.Circle((0.2, 0), 0.032, color='k', fill=False,zorder=0)
axs.add_patch(circle2)
# axs.grid()
axs.set_xticks([])
axs.set_yticks([])
# axs.set_xlabel(r"$x$ (-)")
# axs.set_ylabel(r"$y$ (-)")
# ax = plt.gca()
# ax.set_aspect('equal', adjustable='box')
plt.title(title)
fig.tight_layout()
plt.savefig(str(name) + '_visualization2.png',dpi=300)

    

