# -*- coding: utf-8 -*-
"""
Created on Mon Jul  8 14:32:15 2024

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
from tqdm import tqdm
from scipy import stats
from sklearn import linear_model
# import pingouin as pg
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
d = 0
# Length of windows to be analyzed
D = 4
# K_fold
K = 8
# Threshold
nu = 0.02
# Histogram parameters
bin_size = 20

matplotlib.rcParams.update({'font.size': 15})

# Data reading ################################################################

accuracies = {}
chance_levels = {}
ang_error_detected = {}
ang_error_not_detected = {}
ent = {}
ang_error_detected_all = {}
ang_error_not_detected_all = {}

for file_names_idx,file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):

    accuracies[file_names_idx] = []
    chance_levels[file_names_idx] = []
    ang_error_detected[file_names_idx] = []
    ang_error_not_detected[file_names_idx] = []
    ent[file_names_idx] = []
    ang_error_detected_all[file_names_idx] = []
    ang_error_not_detected_all[file_names_idx] = []

    for file_name_idx, file_name in enumerate(tqdm(file_names)):
    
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
        
        vel = np.diff(kin.T) 
        speed = np.linalg.norm(vel,axis=0)*50
        angle = np.zeros(vel.shape[1])
        for i in range(vel.shape[1]):
            angle[i] = np.rad2deg(np.arctan2(vel[0,i],vel[1,i]))  
        
        # Computation of angular error ###############################################
        
        angular_error = []
        alpha = np.diff(kin,axis=0)
        beta = -np.array([kin[:,0] - targ_pos[:,1],kin[:,1] - targ_pos[:,0]])[:,1:].T
        for j in range(alpha.shape[0]):
                if np.all(alpha[j] == [0., 0.]) or np.all(beta[j] == [-0., -0.]):
                    angular_error.append(0)
                elif np.any(np.isnan(kin[j+1,:])):
                    angular_error.append(0)
                elif np.abs(((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))) > 1:
                    angular_error.append(0)
                else:
                    angular_error.append(np.arccos((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))*180/np.pi)
        angular_error = np.array(angular_error)
        
        # Verification ########################################################
        
        # tmin = round(5100)
        # tmax = round(5200)
        # t = range(tmin,tmax)
        # fig,axs=plt.subplots(figsize=(6,6))
        # axs.scatter(-kin[tmin:tmax,0],kin[tmin:tmax,1],marker='.',c=t)
        # axs.scatter([-targ_pos[tmin:tmax,1]],[targ_pos[tmin:tmax,0]],marker='o',s=100)
        # axs.set_aspect('equal', adjustable='box')
        # plt.figure()
        # plt.plot(angular_error[tmin:tmax])

        # Epochs definition ###########################################################
        
        idx_error   = np.where(np.logical_and(np.diff(abs_distance)>0,np.diff(abs_distance)<0.1))[0]
        idx_error = [i for i in idx_error if phase_name[phase[i]-1][0]=='Reach']
        
        idx_correct = np.where(np.diff(abs_distance)<0)[0]
        idx_correct = [i for i in idx_correct if phase_name[phase[i]-1][0]=='Reach']
        
        # idx_pre_error = [i for i in idx_correct if bool(set(idx_error) & set(range(i,i+d+1)))]
        # idx_correct = [i for i in idx_correct if i not in idx_pre_error]
                
        types = np.zeros(len(abs_distance))
        types[idx_error] = -1
        # types[idx_pre_error] = 1
        types[idx_correct] = 2
        
        # Removal of silent electrodes ################################################

        idx_to_be_removed = np.where((frm>0).sum(axis=0)<0.05*frm.shape[0])     
        frm = np.delete(frm,idx_to_be_removed,1)
                        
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
                
        y = np.array(y)
        idx_plot = np.array(idx_plot)
        
        # Dim reduction ###########################################################
        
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
        
        sum_total = 0
        sum_correct = 0
        ang_error_detected_temp = []
        ang_error_not_detected_temp = []
        
        ang_detected_temp = []
        ang_not_detected_temp = []
        ang_correct_temp = []
        ang_error_temp = []
        
        kf = KFold(n_splits=K,shuffle=True,random_state=2)
        # kf = KFold(n_splits=K)
        
        for i_, (idx_train, idx_test) in enumerate(kf.split(y)):
        
            # Dim reduction ###########################################################
            
            # idx_test_lda = np.arange(idx_plot[idx_test][0],idx_plot[idx_test][-1]+D)
            # idx_train_lda = [i for i in range(frm.shape[0]) if i not in idx_test_lda]
          
            # transformer = FactorAnalysis(n_components=20)
            # transformer.fit(frm[idx_train_lda,:])
            # frm_ = transformer.transform(frm)
            
            ###########################################################
                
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
            
            ang_error_detected_temp.append(angular_error[idx_plot[idx_test[np.where(X_r ==0)[0]]]])
            ang_error_not_detected_temp.append(angular_error[idx_plot[idx_test[np.where(X_r ==1)[0]]]])
            
            ang_detected_temp.append(angle[idx_plot[idx_test[np.where(X_r ==0)[0]]]])
            ang_not_detected_temp.append(angle[idx_plot[idx_test[np.where(X_r ==1)[0]]]])
            
            ang_error_temp.append(angle[idx_plot[idx_test[np.where(y_test ==0)[0]]]])
            ang_correct_temp.append(angle[idx_plot[idx_test[np.where(y_test ==1)[0]]]])
            
        # Histogram of angles #################################################
        
        if file_name == 'CRS08_28L_11_data.mat':
            fig,axes = plt.subplots(2,2, sharex=True,subplot_kw={'projection': 'polar'},figsize=(6,6))
            a , b=np.histogram(np.hstack(ang_correct_temp), bins=np.arange(-180, 180+bin_size, bin_size), density = True)
            centers = np.deg2rad(np.ediff1d(b)//2 + b[:-1])
            axes[0,0].bar(centers, a, width=np.deg2rad(bin_size), bottom=0.0, color='tab:green', edgecolor='k')
            axes[0,0].set_theta_zero_location("N")
            axes[0,0].set_theta_direction(-1)
            axes[0,0].set_yticks([], [])
            axes[0,0].set_title('Correct control',y=1.15)
            a , b=np.histogram(np.hstack(ang_error_temp), bins=np.arange(-180, 180+bin_size, bin_size), density = True)
            centers = np.deg2rad(np.ediff1d(b)//2 + b[:-1])
            axes[0,1].bar(centers, a, width=np.deg2rad(bin_size), bottom=0.0, color='tab:red', edgecolor='k')
            axes[0,1].set_theta_zero_location("N")
            axes[0,1].set_theta_direction(-1)
            axes[0,1].set_yticks([], [])
            axes[0,1].set_title('Erroneous control',y=1.15)
            a , b=np.histogram(np.hstack(ang_not_detected_temp), bins=np.arange(-180, 180+bin_size, bin_size), density = True)
            centers = np.deg2rad(np.ediff1d(b)//2 + b[:-1])
            axes[1,0].bar(centers, a, width=np.deg2rad(bin_size), bottom=0.0, color='tab:green', edgecolor='k')
            axes[1,0].set_theta_zero_location("N")
            axes[1,0].set_theta_direction(-1)
            axes[1,0].set_yticks([], [])
            # axes[1,0].set_xticks([], [])
            axes[1,0].set_title('No error detected',y=1.15)
            a , b=np.histogram(np.hstack(ang_detected_temp), bins=np.arange(-180, 180+bin_size, bin_size), density = True)
            centers = np.deg2rad(np.ediff1d(b)//2 + b[:-1])
            axes[1,1].bar(centers, a, width=np.deg2rad(bin_size), bottom=0.0, color='tab:red', edgecolor='k')
            axes[1,1].set_theta_zero_location("N")
            axes[1,1].set_theta_direction(-1)
            axes[1,1].set_yticks([], [])
            axes[1,1].set_title('Error detected',y=1.15)
            
            fig.suptitle("Cursor direction")
            plt.tight_layout()
            plt.savefig('direction_distribution.svg', dpi=300)
  
        # Classification results ######################################################
        
        accuracies[file_names_idx].append(sum_correct/sum_total)
        chance_level = max([(y == np.repeat(-1,len(y))).sum()/len(y),
                            (y == np.repeat(2,len(y))).sum()/len(y)])
        chance_levels[file_names_idx].append(chance_level)
        
        ang_error_detected[file_names_idx].append(np.mean(np.hstack(ang_error_detected_temp)))
        ang_error_not_detected[file_names_idx].append(np.mean(np.hstack(ang_error_not_detected_temp)))
        
        ang_error_detected_all[file_names_idx].append(np.hstack(ang_error_detected_temp))
        ang_error_not_detected_all[file_names_idx].append(np.hstack(ang_error_not_detected_temp))
        
        a , b=np.histogram(np.hstack(ang_error_temp), bins=np.arange(-180, 180+bin_size, bin_size),density = True)
        a = a/np.sum(a)
        ent_ = 0
        for a_value in a:
            if a_value > 0:
                ent_ = ent_ - a_value*np.log(a_value)
        ent[file_names_idx].append(ent_)
        
# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    y_max = max([max(no_mod_values),max(mod_values)])*1.03
    if res_stats.pvalue < 0.001:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
# Entropy vs accuracy plot ####################################################

matplotlib.rcParams.update({'font.size': 18})
ticks = ['C2','P2', 'P3', 'P4']
fig,axs=plt.subplots()
c = ['tab:blue','tab:orange','tab:green','tab:red']
for file_names_idx in range(4):
    for i in range(len(ent[file_names_idx])):
        if i ==0:
            axs.scatter(ent[file_names_idx][i],accuracies[file_names_idx][i]/chance_levels[file_names_idx][i],c=c[file_names_idx],label=ticks[file_names_idx])
        else:
            axs.scatter(ent[file_names_idx][i],accuracies[file_names_idx][i]/chance_levels[file_names_idx][i],c=c[file_names_idx])
regr = linear_model.LinearRegression()
x = np.array(sum(ent.values(), []))
y = np.array(sum(accuracies.values(), []))/np.array(sum(chance_levels.values(), []))
regr.fit(x.reshape(-1, 1),y)
# mod1 = pg.linear_regression(x,y)
# if mod1.iloc[1,4] < 0.05:
#     c = 'blue'
# else:
#     c = 'red'
# axs.plot(x, regr.predict(x.reshape(-1, 1)), color='k', linewidth=3)
plt.ylabel('Relative accuracy (-)')
plt.xlabel('Entropy (nats)')
plt.legend(loc='upper left')
axs.spines[['right', 'top']].set_visible(False)
fig.tight_layout()
plt.savefig('accuracy_vs_entropy.svg', dpi=300)

# Plot results ################################################################

dist = 0.15

fig,axs=plt.subplots()
plot1 = plt.boxplot([chance_levels[0],chance_levels[1],chance_levels[2],chance_levels[3]],
                               positions=np.array(np.arange(4))-dist, 
                               widths=0.25,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
plot2 = plt.boxplot([accuracies[0],accuracies[1],accuracies[2],accuracies[3]],
                               positions=np.array(np.arange(4))+dist,  
                               widths=0.25,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
for patch in plot1['boxes']:
    patch.set_facecolor("gainsboro")
for patch in plot2['boxes']:
    patch.set_facecolor("dimgrey")
plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Classification accuracy (-)')
axs.legend([plot1["boxes"][0], plot2["boxes"][0]], ['Chance level', 'Accuracy'], loc='lower right')
axs.spines[['right', 'top']].set_visible(False)
stat_results(chance_levels[0], accuracies[0], 0-dist,0+dist, 'less')
stat_results(chance_levels[1], accuracies[1], 1-dist,1+dist, 'less')
stat_results(chance_levels[2], accuracies[2], 2-dist,2+dist, 'less')
stat_results(chance_levels[3], accuracies[3], 3-dist,3+dist, 'less')
axs.spines[['right', 'top']].set_visible(False)
plt.axvline(x=0.5,linestyle='--',c='k')
plt.axvline(x=1.5,linestyle='--',c='k')
plt.axvline(x=2.5,linestyle='--',c='k')
fig.tight_layout()
plt.savefig('classification_d' + str(d) + '.svg', dpi=300)

fig,axs=plt.subplots()
plot1 = plt.boxplot([np.hstack(ang_error_not_detected_all[0]),np.hstack(ang_error_not_detected_all[1]),np.hstack(ang_error_not_detected_all[2]),np.hstack(ang_error_not_detected_all[3])],
                               positions=np.array(np.arange(4))-dist, 
                               widths=0.25,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
plot2 = plt.boxplot([np.hstack(ang_error_detected_all[0]),np.hstack(ang_error_detected_all[1]),np.hstack(ang_error_detected_all[2]),np.hstack(ang_error_detected_all[3])],
                               positions=np.array(np.arange(4))+dist,  
                               widths=0.25,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
for patch in plot1['boxes']:
    patch.set_facecolor("tab:green")
for patch in plot2['boxes']:
    patch.set_facecolor("tab:red")
plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Angular error (°)')
axs.legend([plot1["boxes"][0], plot2["boxes"][0]], ['No error detected', 'Error detected'], loc='lower left')
axs.spines[['right', 'top']].set_visible(False)
axs.set_ylim([-5, 200])
stat_results(np.hstack(ang_error_not_detected_all[0]), np.hstack(ang_error_detected_all[0]), 0-dist,0+dist, 'less')
stat_results(np.hstack(ang_error_not_detected_all[1]), np.hstack(ang_error_detected_all[1]), 1-dist,1+dist, 'less')
stat_results(np.hstack(ang_error_not_detected_all[2]), np.hstack(ang_error_detected_all[2]), 2-dist,2+dist, 'less')
stat_results(np.hstack(ang_error_not_detected_all[3]), np.hstack(ang_error_detected_all[3]), 3-dist,3+dist, 'less')
axs.spines[['right', 'top']].set_visible(False)
plt.axvline(x=0.5,linestyle='--',c='k')
plt.axvline(x=1.5,linestyle='--',c='k')
plt.axvline(x=2.5,linestyle='--',c='k')
plt.axhline(y=90,linestyle='--',c='r',linewidth=2)
plt.annotate("90°",(-0.6,92),c='r')
fig.tight_layout()
plt.savefig('angular_error_d' + str(d) + '.svg', dpi=300)

