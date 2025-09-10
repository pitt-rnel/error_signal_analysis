# -*- coding: utf-8 -*-
"""
Created on Mon Jun 17 08:56:48 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
from scipy import stats
import matplotlib.pyplot as plt
import statsmodels.api as sm 
from statsmodels.formula.api import ols
import seaborn as sns  
from tqdm import tqdm
# %matplotlib qt

import matplotlib
font = {
        'size'   : 15}
matplotlib.rc('font', **font)

# Parameters ##################################################################

file_names_CRS02b_no_mod = [
    'CRS02_2150_3_data.mat',
    'CRS02_2153_10_data.mat', 
    'CRS02_2155_3_data.mat', 
    'CRS02_2155_5_data.mat',     
    'CRS02_2157_3_data.mat',
    'CRS02_2157_5_data.mat',   
    'CRS02_2157_9_data.mat',
    'CRS02_2158_6_data.mat',    
    'CRS02_2179_7_data.mat',
    'CRS02_2181_14_data.mat',
    'CRS02_2181_16_data.mat',
 ]

file_names_CRS02b_mod = [
    'CRS02_2150_4_data.mat',
    'CRS02_2153_11_data.mat', 
    'CRS02_2155_4_data.mat',
    'CRS02_2155_6_data.mat',   
    'CRS02_2157_4_data.mat',   
    'CRS02_2157_10_data.mat',
    'CRS02_2158_7_data.mat',   
    'CRS02_2179_8_data.mat',
    'CRS02_2181_15_data.mat',
  ]

file_names_BCI03_no_mod = [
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

    'BCI03_277_8_data.mat',
    'BCI03_277_10_data.mat',
    'BCI03_277_12_data.mat',
    'BCI03_277_15_data.mat',
    'BCI03_277_16_data.mat',
    'BCI03_277_18_data.mat',
 ]

file_names_BCI03_mod = [
        'BCI03_229_4_data.mat',
        'BCI03_231_4_data.mat', 
        'BCI03_231_9_data.mat', 
        'BCI03_231_11_data.mat', 
        'BCI03_233_5_data.mat',
        'BCI03_233_7_data.mat',
        'BCI03_233_14_data.mat', 
        'BCI03_233_16_data.mat', 
        'BCI03_235_8_data.mat',
        'BCI03_235_10_data.mat',
        
        'BCI03_277_7_data.mat',
        'BCI03_277_9_data.mat',
        'BCI03_277_11_data.mat',
        'BCI03_277_17_data.mat',
        'BCI03_277_19_data.mat',
  ]

no_mod_success_number = [13, 15, 21, 10, 17, 20, 17, 22, 25, 14, 17, 17, 11, 8, 26, 14, 20, 10, 12, 4, 6, 3]
mod_success_number =    [22, 17, 29, 27, 25, 17, 17, 17, 32, 12, 26, 7, 8, 6, 4]

file_names_CRS08_no_mod = [
    'CRS08_73H_3_data.mat',
    'CRS08_73H_5_data.mat',
    'CRS08_76H_4_data.mat',
    'CRS08_76H_6_data.mat',
    'CRS08_76H_8_data.mat',
    'CRS08_104L_3_data.mat',
    'CRS08_104L_4_data.mat',
    'CRS08_107L_3_data.mat',
    'CRS08_107L_5_data.mat',
    'CRS08_107L_7_data.mat',
    'CRS08_107L_9_data.mat',
    'CRS08_107L_11_data.mat',
  ]

file_names_CRS08_mod = [
    'CRS08_73H_4_data.mat',
    'CRS08_76H_5_data.mat',
    'CRS08_76H_7_data.mat',
    'CRS08_76H_9_data.mat',
    'CRS08_104L_5_data.mat',
    'CRS08_104L_6_data.mat',
    'CRS08_107L_4_data.mat',
    'CRS08_107L_6_data.mat',
    'CRS08_107L_8_data.mat',
    'CRS08_107L_10_data.mat',
    'CRS08_107L_12_data.mat',
  ]

file_names_CRS02b = [file_names_CRS02b_no_mod,file_names_CRS02b_mod]
file_names_BCI03 = [file_names_BCI03_no_mod,file_names_BCI03_mod]
file_names_CRS08 = [file_names_CRS08_no_mod,file_names_CRS08_mod]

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

speed_mod = {}
speed_no_mod = {}

# Data reading ################################################################

for idx_part, part in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS08]):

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
    
    speed_mod[idx_part] = []
    speed_no_mod[idx_part] = []
    
    for mod_idx, mod in enumerate([0,1]):
        file_names = part[mod]

        for file_name_idx,file_name in enumerate(tqdm(file_names)):
            
            if "BCI03" in  file_name:
                dir_path = pathlib.Path(os.getcwd(),"Data_online_Chicago",file_name)
                mat = scipy.io.loadmat(dir_path.__str__())
                kin = mat["kin"]
                speed = np.sqrt(np.diff(kin,axis=0)[:,0]**2+np.diff(kin,axis=0)[:,1]**2)
                targ_pos = mat["targ_pos"]
                phase = mat["phase"][0]
                phase_name = mat["phase_name"][0]
                if mod_idx == 0:
                    number_success = no_mod_success_number[file_name_idx]
                else:
                    number_success = mod_success_number[file_name_idx]
                number_trials = 40
            else:
    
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
                if phase_name[phase[i+1]-1][0] == 'Reach' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Presentation2':
                    if phase_change_idx[i_+1] - phase_change_idx[i_] > 2:
                        idx_reach_start.append(phase_change_idx[i_])
                        idx_reach_end.append(phase_change_idx[i_+1])
            for i_,i in enumerate(phase_change_idx[:-1]):
                if phase_name[phase[i+1]-1][0] == 'Center' and phase_name[phase[phase_change_idx[i_+1]+1]-1][0] == 'Presentation':
                    if phase_change_idx[i_+1] - phase_change_idx[i_] > 2:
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
                position = kin[idx_reach_start[i]:idx_reach_end[i],:]
                target = targ_pos[idx_reach_start[i]:idx_reach_end[i],[1,0]]
                distance = np.concatenate((distance,lineseg_dists(position, target, np.zeros(target.shape))))
                if mod == 0:                
                    variance_deviation_no_mod[idx_part].append(np.mean(distance))
                    variance_deviation_no_mod_session[idx_part].append(session_number)
                elif mod == 1:                
                    variance_deviation_mod[idx_part].append(np.mean(distance))
                    variance_deviation_mod_session[idx_part].append(session_number)
            for i in range(len(idx_center_start)):
                distance = np.array([0])
                position = kin[idx_center_start[i]:idx_center_end[i],:]
                target = np.stack((targ_pos[idx_reach_start[i],[1,0]],)*position.shape[0],axis=0)
                distance = np.concatenate((distance,lineseg_dists(position, target, np.zeros(target.shape))))
                if mod == 0:                
                    variance_deviation_no_mod[idx_part].append(np.mean(distance))
                    variance_deviation_no_mod_session[idx_part].append(session_number)
                elif mod == 1:                
                    variance_deviation_mod[idx_part].append(np.mean(distance))
                    variance_deviation_mod_session[idx_part].append(session_number)
                    
            # Speed ###########################################################
            
            idx = []
            for i in range(len(phase[:-1])):
                if phase[i] > 1:
                    if (phase_name[phase[i]-1][0] == "Reach" or phase_name[phase[i]-1][0] == "Center"):
                        idx.append(i)
            if mod == 0:                
                speed_no_mod[idx_part].append(np.mean(speed[idx]))
            elif mod == 1:                
                speed_mod[idx_part].append(np.mean(speed[idx]))

# Reported difficulty #########################################################

reported_difficulty_no_mod[1] = [np.nan, 3.75, 2, 2, 1, 4, 1.5, 3, 4.5, 1, 1]
reported_difficulty_mod[1] =    [np.nan, 1.25, 1.25, 1.25, 1, 1.5, 2, 2.5, 1]
reported_difficulty_no_mod[2] = [4,3,4,4,2.25,7,7,5,7,4,6,4]
reported_difficulty_mod[2] =    [3,3,3,2   ,7,5,6,4,5,5,5]
reported_difficulty_no_mod[0] = [np.nan, np.nan, np.nan, 8.5,np.nan, 7, 8,np.nan, 6, 8,np.nan, 8, 8,np.nan, 6.5, 7.5, 8, 8.5, 9,np.nan, 8.5, 9]
reported_difficulty_mod[0] =    [np.nan, 7, 5, 6.5, 6, 7.5, 8, 8, 4, 6, 7, 6, 9, 9, 9]

###############################################################################

# Transform into dataframe
import pandas as pd
df = pd.DataFrame(columns=['Value', 'Metric', 'Participant', 'Condition', 'Session'])
for participant_idx, participant in enumerate(['C2', 'P2', 'P4']):
    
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
        
# Normalized values ###########################################################
# Each value in the "ON" condition is divided by the mean values in the "OFF"
# condition for the same session

df_norm = pd.DataFrame(columns=['Value', 'Metric', 'Participant'])
for index, row in df.iterrows():
    if row['Condition'] == "ON":
        mean = (df.loc[(df['Participant'] == row['Participant']) & (df['Metric'] == row['Metric']) & (df['Condition'] == 'OFF')]).groupby('Session')['Value'].mean()[row['Session']]
        if not np.isnan(row['Value']):
            df_norm.loc[len(df_norm)] = {'Participant':row['Participant'],
                                     'Metric':row['Metric'],
                                     'Value':row['Value']/mean}

# Session-wise averages #######################################################

df2= pd.DataFrame(columns=['Value', 'Metric', 'Participant', 'Condition', 'Session'])
parts = ['C2', 'P2', 'P4']
mets = ['Percent correct','Acquisition rate','Norm. path length','Angular error','Path deviation','Reported difficulty']
for part in parts:
    for met in mets:
        for cond in ["ON","OFF"]:
            for ses in set(df.loc[(df['Participant'] == part)]['Session'].values.tolist()):
                mean = (df.loc[(df['Participant'] == part) & (df['Metric'] == met) & (df['Condition'] == cond)& (df['Session'] == ses)])['Value'].mean()
                df2.loc[len(df2)] = {'Participant':part,
                                     'Metric':met,
                                     'Condition':cond,
                                     'Session':ses,
                                     'Value':mean}
        
# Plot results ################################################################
    
dist = 0.25
fig, axes = plt.subplots(1, 6, figsize=(17.7, 4.0))
for part_idx, part in enumerate(parts):
    data = df2[(df2["Metric"] == 'Percent correct')&(df2["Condition"] == 'ON')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[0], jitter=0,native_scale=True,
                color="tab:orange")
    data = df2[(df2["Metric"] == 'Acquisition rate')&(df2["Condition"] == 'ON')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[1],jitter=0,native_scale=True,
                color="tab:orange")
    data = df2[(df2["Metric"] == 'Norm. path length')&(df2["Condition"] == 'ON')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[2],jitter=0,native_scale=True,
                color="tab:orange")
    data = df2[(df2["Metric"] == 'Angular error')&(df2["Condition"] == 'ON')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[3],jitter=0,native_scale=True,
                color="tab:orange")
    data = df2[(df2["Metric"] == 'Path deviation')&(df2["Condition"] == 'ON')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[4],jitter=0,native_scale=True,
                color="tab:orange")
    data = df2[(df2["Metric"] == 'Reported difficulty')&(df2["Condition"] == 'ON')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx+dist]*len(data), data=data , ax=axes[5],jitter=0,native_scale=True,
                color="tab:orange")  
    
    data = df2[(df2["Metric"] == 'Percent correct')&(df2["Condition"] == 'OFF')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[0], jitter=0,native_scale=True,
                color="tab:blue")
    data = df2[(df2["Metric"] == 'Acquisition rate')&(df2["Condition"] == 'OFF')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[1],jitter=0,native_scale=True,
                color="tab:blue")
    data = df2[(df2["Metric"] == 'Norm. path length')&(df2["Condition"] == 'OFF')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[2],jitter=0,native_scale=True,
                color="tab:blue")
    data = df2[(df2["Metric"] == 'Angular error')&(df2["Condition"] == 'OFF')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[3],jitter=0,native_scale=True,
                color="tab:blue")
    data = df2[(df2["Metric"] == 'Path deviation')&(df2["Condition"] == 'OFF')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[4],jitter=0,native_scale=True,
                color="tab:blue")
    data = df2[(df2["Metric"] == 'Reported difficulty')&(df2["Condition"] == 'OFF')&(df2["Participant"] == part)]
    sns.stripplot(  y="Value", x= [part_idx-dist]*len(data), data=data , ax=axes[5],jitter=0,native_scale=True,
                color="tab:blue") 

for part_idx, part in enumerate(parts):
    for met_idx,met in enumerate(mets): 
        for ses in set(df2.loc[(df2['Participant'] == part)]['Session'].values.tolist()):
            axes[met_idx].plot([part_idx-dist,part_idx+dist],
                               [(df2.loc[(df2['Participant'] == part) & (df2['Metric'] == met) & (df2['Condition'] == 'OFF')& (df2['Session'] == ses)])['Value'].mean(),
                                (df2.loc[(df2['Participant'] == part) & (df2['Metric'] == met) & (df2['Condition'] == 'ON')& (df2['Session'] == ses)])['Value'].mean()],
                               c='k',linestyle='dotted')
      
alt = ['greater','greater','less','less','less','less']
mets_name = ['Percent correct (%)','Acquisition rate (-/s)','Norm. path length (-)',
             'Angular error (°)','Path deviation (-)','Reported difficulty (-)']
     
for i in range(6):
   
    axes[i].set_ylabel(" ")
    axes[i].title.set_text(mets_name[i])
    axes[i].spines[['right', 'top']].set_visible(False)
    axes[i].axvline(x = 1.5,linestyle='--',c='k')
    axes[i].axvline(x = 0.5,linestyle='--',c='k')
    axes[i].set_xticks([0,1,2],labels=parts)

    ax = axes[i]
    
    for part_idx,part in enumerate(parts):

        v_no_mod = (df.loc[(df['Participant'] == part) & (df['Metric'] == mets[i]) & (df['Condition'] == 'OFF')]).groupby('Session')['Value'].mean()
        v_mod = (df.loc[(df['Participant'] == part) & (df['Metric'] == mets[i]) & (df['Condition'] == 'ON')]).groupby('Session')['Value'].mean()
        y_max = np.nanmax(pd.concat((v_mod,v_no_mod)))*1.05
       
        res_stats = stats.ttest_rel(v_mod, v_no_mod,alternative=alt[i],nan_policy='omit')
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
plt.savefig('perf.svg',dpi=300)            
            
# Plot results ################################################################

# fig, axes = plt.subplots(1, 6, figsize=(17.4, 4.8))
# met = ['Percent correct','Acquisition rate','Norm. path length','Angular error','Path deviation','Reported difficulty']
# alt = ['greater','greater','less','less','less','less']
# parts = ['C2', 'P2', 'P4']

# sns.boxplot(  y="Value", x= "Participant", data=df_norm[df_norm["Metric"] == 'Percent correct'],  orient='v' , ax=axes[0],
#             color="tab:orange", showfliers=False,whis = (10,90))
# sns.boxplot(  y="Value", x= "Participant", data=df_norm[df_norm["Metric"] == 'Acquisition rate'],  orient='v' , ax=axes[1],
#             color="tab:orange", showfliers=False,whis = (10,90))
# sns.boxplot(  y="Value", x= "Participant", data=df_norm[df_norm["Metric"] == 'Norm. path length'],  orient='v' , ax=axes[2],
#             color="tab:orange", showfliers=False,whis = (10,90))
# sns.boxplot(  y="Value", x= "Participant", data=df_norm[df_norm["Metric"] == 'Angular error'],  orient='v' , ax=axes[3],
#             color="tab:orange", showfliers=False,whis = (10,90))
# sns.boxplot(  y="Value", x= "Participant", data=df_norm[df_norm["Metric"] == 'Path deviation'],  orient='v' , ax=axes[4],
#             color="tab:orange", showfliers=False,whis = (10,90))
# sns.boxplot(  y="Value", x= "Participant", data=df_norm[df_norm["Metric"] == 'Reported difficulty'],  orient='v' , ax=axes[5],
#             color="tab:orange", showfliers=False,whis = (10,90))

# for i in range(6):
#     axes[i].axhline(y=1, color='red',linewidth=3,linestyle='--')
#     axes[i].set_xlabel(" ")
#     n1 = df_norm[(df_norm["Participant"] == "C2") & (df_norm["Metric"] == met[i])].shape[0]
#     n2 = df_norm[(df_norm["Participant"] == "P2") & (df_norm["Metric"] == met[i])].shape[0]
#     n3 = df_norm[(df_norm["Participant"] == "P4") & (df_norm["Metric"] == met[i])].shape[0]
#     axes[i].set_xticks([0,1,2],labels=["C2\n (n=" + str(n1) + ")" ,
#                                        "P2\n (n=" + str(n2) + ")" ,
#                                        "P4\n (n=" + str(n3) + ")" ],rotation=30)
#     axes[i].set_ylabel(" ")
#     axes[i].title.set_text(met[i])
#     axes[i].spines[['right', 'top']].set_visible(False)

#     ax = axes[i]
#     min_y = 10
#     max_y = 0
#     for part_idx,part in enumerate(parts):
        
#         v = df_norm.loc[(df_norm['Participant'] == part) & (df_norm['Metric'] == met[i])]["Value"]
#         # if i > 0 and i<5:
#         #     ax.set_ylim(top=max(v)*1.1)
#         if max_y < np.quantile(v,0.9):
#             max_y = np.quantile(v,0.9)
#         if min_y > np.quantile(v,0.1):
#             min_y = np.quantile(v,0.1)
#         res_stats = stats.ttest_1samp(v, 1,alternative=alt[i])
#         if res_stats.pvalue < 0.001:
#             ax.annotate('***',xy=(part_idx,np.quantile(v,0.9)*1.0), ha='center')
#         elif res_stats.pvalue < 0.01:
#             ax.annotate('**',xy=(part_idx,np.quantile(v,0.9)*1.0), ha='center')
#         elif res_stats.pvalue < 0.05:
#             ax.annotate('*',xy=(part_idx,np.quantile(v,0.9)*1.0), ha='center')
#     ax.set(ylim=(min_y*0.95, max_y*1.1))
# fig.tight_layout()
# plt.savefig('perf.png',dpi=300)

###############################################################################
# ANOVA
stats.ttest_1samp(df_norm.loc[(df_norm['Participant'] == 'C2') & (df_norm['Metric'] == 'Percent correct')]["Value"], 1,alternative='greater')
(df.loc[(df['Participant'] == 'P2') & (df['Metric'] == 'Reported difficulty') & (df['Condition'] == 'OFF')]).groupby('Session')['Value'].mean()

part = 'P2'
part = 'C2'
# part = 'P4'
met = 'Percent correct'
# met = 'Acq rate'
# met = 'Path eff'
# met = 'Ang error'
# met = 'Path deviation'
# met = 'Reported difficulty'
model = ols('Value ~ C(Condition) + C(Session) +C(Condition)*C(Session)', 
            data=df.loc[(df['Participant'] == part) & (df['Metric'] == met)]).fit() 
result = sm.stats.anova_lm(model, type=2) 
print(result) 

# Success rate w/o mod for C2 #################################################

vals = df.loc[(df['Participant'] == 'C2') & (df['Condition'] == 'OFF') & (df['Metric'] == 'Percent correct')]["Value"]
mean = vals.mean()
std = vals.std()
print(f"C2: {mean:.3f} +/- {std:.3f}")

# Speed #######################################################################

matplotlib.rcParams.update({'font.size': 17})
dist = 0.2
fig,axs=plt.subplots(figsize=(5,5))

ticks = ['C2','P2', 'P4']
plot1 = plt.boxplot([speed_no_mod[0],speed_no_mod[1],speed_no_mod[2]],
                               positions=np.array(np.arange(3))-dist, 
                               widths=0.25,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
plot2 = plt.boxplot([speed_mod[0],speed_mod[1],speed_mod[2]],
                               positions=np.array(np.arange(3))+dist,  
                               widths=0.25,showfliers=False,patch_artist=True,meanline=True,whis=(0,100))
for patch in plot1['boxes']:
    patch.set_facecolor("tab:blue")
for patch in plot2['boxes']:
    patch.set_facecolor("tab:orange")
    
for i in range(3):

    y_max = np.max(speed_no_mod[i])*1.05
   
    res_stats = stats.ttest_ind(speed_no_mod[i], speed_mod[i],alternative='greater')
    if res_stats.pvalue < 0.001:
        axs.plot([i-dist,i+dist],[y_max,y_max],c='k')
        axs.annotate('***',xy=(i,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([i-dist,i+dist],[y_max,y_max],c='k')
        axs.annotate('**',xy=(i,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([i-dist,i+dist],[y_max,y_max],c='k')
        axs.annotate('*',xy=(i,y_max), ha='center')    
    
plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Cursor speed (-)')
# plt.grid()
axs.legend([plot1["boxes"][0], plot2["boxes"][0]], ['Mod. OFF', 'Mod. ON'])
axs.spines[['right', 'top']].set_visible(False)
axs.set_xlim(-0.5,2.5)
plt.axvline(x=0.5,linestyle='--',c='k')
plt.axvline(x=1.5,linestyle='--',c='k')
# plt.axvline(x=2.5,linestyle='--',c='k')
fig.tight_layout()
plt.savefig('speed.svg', dpi=300)