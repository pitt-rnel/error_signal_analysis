# -*- coding: utf-8 -*-
"""
Created on Mon Jun 17 08:56:48 2024

@author: CAG329
"""

# Analysis of the performances during the Helicopter Rescue task.

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns  
# %matplotlib qt

import matplotlib
font = {
        'size'   : 11}
matplotlib.rc('font', **font)

# Parameters ##################################################################

file_names_CRS02b_no_mod = [
      'CRS02_2184_6_data.mat',
      'CRS02_2184_8_data.mat',
      'CRS02_2187_6_data.mat',
      'CRS02_2187_8_data.mat',
 ]

file_names_CRS02b_mod = [
      'CRS02_2184_7_data.mat',
      'CRS02_2187_7_data.mat',
      'CRS02_2187_9_data.mat',
        ]

file_names_CRS02b = [file_names_CRS02b_no_mod,file_names_CRS02b_mod]

# Sampling frequency [Hz]
f = 50
# Ideal path length 
d = 0.2

# Distance between cursor and ideal path
def lineseg_dists(p, a, b):
    d_ba = b - a
    d = np.divide(d_ba, (np.hypot(d_ba[:, 0], d_ba[:, 1])
                           .reshape(-1, 1)))
    s = np.multiply(a - p, d).sum(axis=1)
    t = np.multiply(p - b, d).sum(axis=1)
    h = np.maximum.reduce([s, t, np.zeros(len(s))])
    d_pa = p - a
    c = d_pa[:, 0] * d[:, 1] - d_pa[:, 1] * d[:, 0]
    return np.hypot(h, c)

# Metrics initialization ######################################################

percent_correct_no_mod = {}
acq_rate_no_mod = {}
path_efficiency_no_mod = {}
angular_error_no_mod = {}
variance_deviation_no_mod = {}
reported_difficulty_no_mod = {}

percent_correct_mod = {}
acq_rate_mod = {}
path_efficiency_mod = {}
angular_error_mod = {}
variance_deviation_mod = {}
reported_difficulty_mod = {}

percent_correct_no_mod_session = {}
acq_rate_no_mod_session = {}
path_efficiency_no_mod_session = {}
angular_error_no_mod_session = {}
variance_deviation_no_mod_session = {}
reported_difficulty_no_mod_session = {}

percent_correct_mod_session = {}
acq_rate_mod_session = {}
path_efficiency_mod_session = {}
angular_error_mod_session = {}
variance_deviation_mod_session = {}
reported_difficulty_mod_session = {}

# Data reading ################################################################

for idx_part, part in enumerate([file_names_CRS02b]):
    
    percent_correct_no_mod[idx_part] = []
    acq_rate_no_mod[idx_part] = []
    path_efficiency_no_mod[idx_part] = []
    angular_error_no_mod[idx_part] = []
    variance_deviation_no_mod[idx_part] = []
    reported_difficulty_no_mod[idx_part] = []

    percent_correct_mod[idx_part] = []
    acq_rate_mod[idx_part] = []
    path_efficiency_mod[idx_part] = []
    angular_error_mod[idx_part] = []
    variance_deviation_mod[idx_part] = []
    reported_difficulty_mod[idx_part] = []
    
    percent_correct_no_mod_session[idx_part] = []
    acq_rate_no_mod_session[idx_part] = []
    path_efficiency_no_mod_session[idx_part] = []
    angular_error_no_mod_session[idx_part] = []
    variance_deviation_no_mod_session[idx_part] = []
    reported_difficulty_no_mod_session[idx_part] = []

    percent_correct_mod_session[idx_part] = []
    acq_rate_mod_session[idx_part] = []
    path_efficiency_mod_session[idx_part] = []
    angular_error_mod_session[idx_part] = []
    variance_deviation_mod_session[idx_part] = []
    reported_difficulty_mod_session[idx_part] = []
    
    for mod_idx, mod in enumerate([0,1]):
        file_names = part[mod]

        for file_name_idx,file_name in enumerate(file_names):
    
            dir_path = pathlib.Path(os.getcwd(),"Data_online",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            kin = mat["kin"]
            speed = np.sqrt(np.diff(kin,axis=0)[:,0]**2+np.diff(kin,axis=0)[:,1]**2)
            targ_pos = mat["targ_pos"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
            number_success = mat["number_success"][0][0]
            number_trials = mat["number_trials"][0][0]
            
            session_number = int(''.join(' ' if not ch.isdigit() else ch for ch in file_name).strip().split()[1])
            
            if mod == 0:                
                reported_difficulty_no_mod_session[idx_part].append(session_number)
            elif mod == 1:                
                reported_difficulty_mod_session[idx_part].append(session_number)
            
            # Successful reach and center #########################################
            
            phase_change_idx = np.where(np.diff(phase) != 0)[0]
            idx_reach_start = []
            idx_reach_end = []
            idx_center_start = []
            idx_center_end = []
            for i_,i in enumerate(phase_change_idx):
                if phase_name[phase[i+1]-1][0] == 'Reach' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Click':
                    idx_reach_start.append(phase_change_idx[i_])
                    idx_reach_end.append(phase_change_idx[i_+1])
            for i_,i in enumerate(phase_change_idx[:-1]):
                if phase_name[phase[i+1]-1][0] == 'Center' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Release':
                    idx_center_start.append(phase_change_idx[i_])
                    idx_center_end.append(phase_change_idx[i_+1])
                    
            i_ = i_ + 1
            i = phase_change_idx[-1]
            if phase_name[phase[i+1]-1][0] == 'Center' and (len(phase)-i<10*50):
                idx_center_start.append(phase_change_idx[i_])
                idx_center_end.append(len(phase)-1)
                
            idx_phase_start = []
            idx_phase_end = []
            for i_,i in enumerate(phase_change_idx):
                if phase_name[phase[i+1]-1][0] == 'Reach':
                    if phase_change_idx[i_+1] - phase_change_idx[i_] > 2:
                        idx_phase_start.append(phase_change_idx[i_])
                        idx_phase_end.append(phase_change_idx[i_+1])
            for i_,i in enumerate(phase_change_idx[:-1]):
                if phase_name[phase[i+1]-1][0] == 'Center':
                    if phase_change_idx[i_+1] - phase_change_idx[i_] > 2:
                        idx_phase_start.append(phase_change_idx[i_])
                        idx_phase_end.append(phase_change_idx[i_+1])
            i_ = i_ + 1
            i = phase_change_idx[-1]
            if phase_name[phase[i+1]-1][0] == 'Center':
                idx_phase_start.append(phase_change_idx[i_])
                idx_phase_end.append(len(phase)-1)
                    
            # Percent correct #####################################################
            
            if mod == 0:                
                percent_correct_no_mod[idx_part].append(100*(number_success/number_trials))
                percent_correct_no_mod_session[idx_part].append(session_number)
            elif mod == 1:                
                percent_correct_mod[idx_part].append(100*(number_success/number_trials))
                percent_correct_mod_session[idx_part].append(session_number)
                
            # Acquisition rate ####################################################
            
            T = len(phase)/f
            t = len(idx_reach_start) + len(idx_center_start)
 
            if mod == 0:                
                acq_rate_no_mod[idx_part].append(t/T)
                acq_rate_no_mod_session[idx_part].append(session_number)
            elif mod == 1:                
                acq_rate_mod[idx_part].append(t/T)
                acq_rate_mod_session[idx_part].append(session_number)
            
            # Path efficiency #####################################################
            
            for i in range(len(idx_reach_start)):
                    D = np.sum(np.linalg.norm(np.diff(kin[idx_reach_start[i]:idx_reach_end[i],:],axis=0),axis=1))
                    if mod == 0:                
                        path_efficiency_no_mod[idx_part].append(D/d)
                        path_efficiency_no_mod_session[idx_part].append(session_number)
                    elif mod == 1:                
                        path_efficiency_mod[idx_part].append(D/d)
                        path_efficiency_mod_session[idx_part].append(session_number)
            
            for i in range(len(idx_center_start)):
                    D = np.sum(np.linalg.norm(np.diff(kin[idx_center_start[i]:idx_center_end[i],:],axis=0),axis=1))
                    if mod == 0:                
                        path_efficiency_no_mod[idx_part].append(D/d)
                        path_efficiency_no_mod_session[idx_part].append(session_number)
                    elif mod == 1:                
                        path_efficiency_mod[idx_part].append(D/d)
                        path_efficiency_mod_session[idx_part].append(session_number)
                        
            # Angular error #######################################################
            
            for i in range(len(idx_phase_start)):
                
                t_min = idx_phase_start[i]
                t_max = idx_phase_end[i]
                
                angular_error_temp = []
                speed_temp = speed[t_min:t_max]
                alpha = np.diff(kin[t_min:t_max,:],axis=0)
                beta = -np.array([kin[t_min:t_max,0] - targ_pos[t_min:t_max,1],kin[t_min:t_max,1] - targ_pos[t_min:t_max,0]])[:,1:].T
                for j in range(alpha.shape[0]):
                                if np.all(alpha[j] == [0., 0.]) or np.all(beta[j] == [-0., -0.]) or np.any(np.isnan(beta[j])):
                                    angular_error_temp.append(0)
                                elif np.any(np.isnan(kin[j+1,:])):
                                    angular_error_temp.append(0)
                                elif np.abs(((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))) > 1:
                                    angular_error_temp.append(0)
                                else:
                                    angular_error_temp.append((1/np.mean(speed_temp))*speed_temp[j]*np.arccos((np.dot(alpha[j,:],beta[j,:]))/(np.linalg.norm(alpha[j,:])*np.linalg.norm(beta[j,:])))*180/np.pi)
    
                if mod == 0:                
                        angular_error_no_mod[idx_part].append(np.mean(angular_error_temp))
                        angular_error_no_mod_session[idx_part].append(session_number)
                elif mod == 1:                
                        angular_error_mod[idx_part].append(np.mean(angular_error_temp))
                        angular_error_mod_session[idx_part].append(session_number)
                
            # Max deviation ###################################################
            
            for i in range(len(idx_reach_start)):
                distance = np.array([0])
                position = kin[(idx_reach_start[i]+2):idx_reach_end[i],:]
                target = targ_pos[(idx_reach_start[i]+2):idx_reach_end[i],[1,0]]
                distance = np.concatenate((distance,lineseg_dists(position, target, np.zeros(target.shape))))
                if mod == 0:                
                    variance_deviation_no_mod[idx_part].append(np.mean(distance))
                    variance_deviation_no_mod_session[idx_part].append(session_number)
                elif mod == 1:                
                    variance_deviation_mod[idx_part].append(np.mean(distance))
                    variance_deviation_mod_session[idx_part].append(session_number)
            
            for i in range(len(idx_center_start)):
                distance = np.array([0])
                position = kin[(idx_center_start[i]+2):idx_center_end[i],:]
                target = np.stack((targ_pos[(idx_reach_start[i]+2),[1,0]],)*position.shape[0],axis=0)
                distance = np.concatenate((distance,lineseg_dists(position, target, np.zeros(target.shape))))
                if mod == 0:                
                    variance_deviation_no_mod[idx_part].append(np.mean(distance))
                    variance_deviation_no_mod_session[idx_part].append(session_number)
                elif mod == 1:                
                    variance_deviation_mod[idx_part].append(np.mean(distance))
                    variance_deviation_mod_session[idx_part].append(session_number)
                
# Reported difficulty #########################################################

reported_difficulty_no_mod[0] = [2,2.5,2.5,2]
reported_difficulty_mod[0] = [1,1.5,1.25]                          
      
# Transform into dataframe ####################################################

import pandas as pd
df = pd.DataFrame(columns=['Value', 'Metric', 'Participant', 'Condition', 'Session'])
for participant_idx, participant in enumerate(['P2']):
    
    for value_idx, value in enumerate(percent_correct_no_mod[participant_idx]):
        df.loc[len(df)] = {'Value':value, 'Metric':'Percent correct', 'Participant':participant, 'Condition':"OFF",'Session':percent_correct_no_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(acq_rate_no_mod[participant_idx]):
        df.loc[len(df)] = {'Value':value, 'Metric':'Acquisition rate', 'Participant':participant, 'Condition':"OFF",'Session':acq_rate_no_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(np.hstack(path_efficiency_no_mod[participant_idx])):
        df.loc[len(df)] = {'Value':value, 'Metric':'Norm. path length', 'Participant':participant, 'Condition':"OFF",'Session':path_efficiency_no_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(np.hstack(angular_error_no_mod[participant_idx])):
        df.loc[len(df)] = {'Value':value, 'Metric':'Angular error', 'Participant':participant, 'Condition':"OFF",'Session':angular_error_no_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(np.hstack(variance_deviation_no_mod[participant_idx])):
        df.loc[len(df)] = {'Value':value, 'Metric':'Path deviation', 'Participant':participant, 'Condition':"OFF",'Session':variance_deviation_no_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(reported_difficulty_no_mod[participant_idx]):
        df.loc[len(df)] = {'Value':value, 'Metric':'Reported difficulty', 'Participant':participant, 'Condition':"OFF",'Session':reported_difficulty_no_mod_session[participant_idx][value_idx]}
        
    for value_idx, value in enumerate(percent_correct_mod[participant_idx]):
        df.loc[len(df)] = {'Value':value, 'Metric':'Percent correct', 'Participant':participant, 'Condition':"ON",'Session':percent_correct_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(acq_rate_mod[participant_idx]):
        df.loc[len(df)] = {'Value':value, 'Metric':'Acquisition rate', 'Participant':participant, 'Condition':"ON",'Session':acq_rate_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(np.hstack(path_efficiency_mod[participant_idx])):
        df.loc[len(df)] = {'Value':value, 'Metric':'Norm. path length', 'Participant':participant, 'Condition':"ON",'Session':path_efficiency_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(np.hstack(angular_error_mod[participant_idx])):
        df.loc[len(df)] = {'Value':value, 'Metric':'Angular error', 'Participant':participant, 'Condition':"ON",'Session':angular_error_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(np.hstack(variance_deviation_mod[participant_idx])):
        df.loc[len(df)] = {'Value':value, 'Metric':'Path deviation', 'Participant':participant, 'Condition':"ON",'Session':variance_deviation_mod_session[participant_idx][value_idx]}
    for value_idx, value in enumerate(reported_difficulty_mod[participant_idx]):
        df.loc[len(df)] = {'Value':value, 'Metric':'Reported difficulty', 'Participant':participant, 'Condition':"ON",'Session':reported_difficulty_mod_session[participant_idx][value_idx]}

# Plot results ################################################################

dist = 0.25
fig, axes = plt.subplots(2, 3, figsize=(7,4))
part_idx = 0
part = 'P2'
data = df[(df["Metric"] == 'Percent correct')&(df["Condition"] == 'ON')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[0,0], native_scale=True,
                color="tab:orange")
data = df[(df["Metric"] == 'Acquisition rate')&(df["Condition"] == 'ON')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[0,1],native_scale=True,
                color="tab:orange")
data = df[(df["Metric"] == 'Norm. path length')&(df["Condition"] == 'ON')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[0,2],native_scale=True,
                color="tab:orange")
data = df[(df["Metric"] == 'Angular error')&(df["Condition"] == 'ON')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[1,0],native_scale=True,
                color="tab:orange")
data = df[(df["Metric"] == 'Path deviation')&(df["Condition"] == 'ON')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[1,1],native_scale=True,
                color="tab:orange")
data = df[(df["Metric"] == 'Reported difficulty')&(df["Condition"] == 'ON')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[1,2],native_scale=True,
                color="tab:orange")  
    
data = df[(df["Metric"] == 'Percent correct')&(df["Condition"] == 'OFF')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[0,0], native_scale=True,
                color="tab:blue")
data = df[(df["Metric"] == 'Acquisition rate')&(df["Condition"] == 'OFF')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[0,1],native_scale=True,
                color="tab:blue")
data = df[(df["Metric"] == 'Norm. path length')&(df["Condition"] == 'OFF')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[0,2],native_scale=True,
                color="tab:blue")
data = df[(df["Metric"] == 'Angular error')&(df["Condition"] == 'OFF')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[1,0],native_scale=True,
                color="tab:blue")
data = df[(df["Metric"] == 'Path deviation')&(df["Condition"] == 'OFF')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[1,1],native_scale=True,
                color="tab:blue")
data = df[(df["Metric"] == 'Reported difficulty')&(df["Condition"] == 'OFF')&(df["Participant"] == part)]
sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[1,2],native_scale=True,
                color="tab:blue") 

alt = ['greater','greater','less','less','less','less']
mets_name = ['Percent correct (%)','Acquisition rate (-/s)','Norm. path length (-)',
             'Angular error (°)','Path deviation (-)','Reported difficulty (-)']
mets = ['Percent correct','Acquisition rate','Norm. path length','Angular error','Path deviation','Reported difficulty']
     
for i,ax in enumerate(axes.reshape(-1)):
   
    ax.set_ylabel(" ")
    ax.title.set_text(mets_name[i])
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_xticks([])
    ax.set_xlim(-0.5,0.5)

    v_no_mod = (df.loc[(df['Participant'] == part) & (df['Metric'] == mets[i]) & (df['Condition'] == 'OFF')])['Value']
    v_mod = (df.loc[(df['Participant'] == part) & (df['Metric'] == mets[i]) & (df['Condition'] == 'ON')])['Value']
    y_max = np.nanmax(pd.concat((v_mod,v_no_mod)))*1.05
       
    res_stats = stats.ttest_ind(v_mod, v_no_mod,alternative=alt[i],nan_policy='omit')
    if res_stats.pvalue < 0.001:
            ax.plot([part_idx-dist,part_idx+dist],[y_max,y_max],c='k')
            ax.annotate('***',xy=(part_idx,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
            ax.plot([part_idx-dist,part_idx+dist],[y_max,y_max],c='k')
            ax.annotate('**',xy=(part_idx,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
            ax.plot([part_idx-dist,part_idx+dist],[y_max,y_max],c='k')
            ax.annotate('*',xy=(part_idx,y_max), ha='center')

fig.tight_layout()
plt.savefig('perf_HR.svg',dpi=300) 
        
# # Normalized values ###########################################################
        
# df_norm = pd.DataFrame(columns=['Value', 'Metric', 'Participant'])
# for index, row in df.iterrows():
#     if row['Condition'] == "ON":
#         mean = (df.loc[(df['Participant'] == row['Participant']) & (df['Metric'] == row['Metric']) & (df['Condition'] == 'OFF')]).groupby('Session')['Value'].mean()[row['Session']]

#         df_norm.loc[len(df_norm)] = {'Participant':row['Participant'],
#                                      'Metric':row['Metric'],
#                                      'Value':row['Value']/mean}
        
# # Plot results ################################################################

# fig = sns.catplot(
#     data=df_norm, kind="box",
#     x="Participant", y="Value", col="Metric",
#     aspect=0.9, showfliers=False, sharey=True, col_wrap=3,color="tab:orange",height=2.9,width=0.5
# )

# fig.refline(y=1, color='red',linewidth=3)
# fig.set_axis_labels("", "")
# fig.set_xticklabels(" ")
# fig.set_titles("{col_name}")
# fig.fig.subplots_adjust(top=1.5)
# met = ['Percent correct','Acquisition rate','Norm. path length','Angular error','Path deviation','Reported difficulty']
# alt = ['greater','greater','less','less','less','less']
# for i in range(6):
#     ax = fig.axes.flat[i]
#     v = df_norm.loc[(df_norm['Participant'] == 'P2') & (df_norm['Metric'] == met[i])]["Value"]
#     if i > 0 and i<5:
#         ax.set_ylim(top=max(v)*1.1)
    
#     res_stats = stats.ttest_1samp(v, 1,alternative=alt[i])
#     if res_stats.pvalue < 0.001:
#         ax.annotate('***',xy=(0,1.6), ha='center')
#     elif res_stats.pvalue < 0.01:
#         ax.annotate('**',xy=(0,1.6), ha='center')
#     elif res_stats.pvalue < 0.05:
#         ax.annotate('*',xy=(0,1.6), ha='center')
# fig.set(ylim=(0, 2))
# fig.tight_layout()
# plt.savefig('perf_HR.png',dpi=300)


    