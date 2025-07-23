# -*- coding: utf-8 -*-
"""
Created on Wed Jun 26 10:20:56 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy import stats

import matplotlib
font = {
        'size'   : 14}
matplotlib.rc('font', **font)

# Parameters ##################################################################

offset = 60

# Initialization ##############################################################

time_total_mod      = []
time_cup_mod        = []
time_total_no_mod   = []
time_cup_no_mod     = []
score_no_mod        = []
score_mod           = []

# Score computation ###########################################################

def score_computation(file_name):
    df = pd.read_csv(file_name)
    return len(np.where(df.iloc[:,1].to_numpy() == 'TaskCompleted')[0])
    
# Function time reading all ###################################################

def time_reading_all(file_name):
    
        to_be_used = True

        df = pd.read_csv(file_name)
        idx = np.where(df.iloc[:,2].to_numpy() == 'Task: ObstacleTaskType')[0]
        if len(idx) != 4 or df.iloc[idx[1],1] != "TaskCompleted" or df.iloc[idx[3],1] != "TaskCompleted":                
            to_be_used = False
            
        idx = np.where(df.iloc[:,2].to_numpy() == 'Task: KeyholeTaskType')[0]
        if len(idx) != 4 or df.iloc[idx[1],1] != "TaskCompleted" or df.iloc[idx[3],1] != "TaskCompleted":                
            to_be_used = False
            
        idx = np.where(df.iloc[:,2].to_numpy() == 'Task: IdleTaskType')[0]
        if len(idx) != 4 or df.iloc[idx[1],1] != "TaskCompleted" or df.iloc[idx[3],1] != "TaskCompleted":                
            to_be_used = False
            
        idx = np.where(df.iloc[:,2].to_numpy() == 'Task: SlalomTaskType')[0]
        if len(idx) != 4 or df.iloc[idx[1],1] != "TaskCompleted" or df.iloc[idx[3],1] != "TaskCompleted":                
            to_be_used = False
            
        idx = np.where(df.iloc[:,2].to_numpy() == 'Task: TVScreenTaskType')[0]
        if len(idx) != 4 or df.iloc[idx[1],1] != "TaskCompleted" or df.iloc[idx[3],1] != "TaskCompleted":                
            to_be_used = False
            
        if to_be_used == True:
            return df.iloc[-1,0]-offset
        
# Function time reading cup ###################################################

def time_reading_cup(file_name):
    
        to_be_used = True

        df = pd.read_csv(file_name)
            
        idx = np.where(df.iloc[:,2].to_numpy() == 'Task: IdleTaskType')[0]
        if len(idx) != 4 or df.iloc[idx[1],1] != "TaskCompleted" or df.iloc[idx[3],1] != "TaskCompleted":                
            to_be_used = False
                    
        if to_be_used == True:
            return [df.iloc[idx[1],0]-df.iloc[idx[0],0],df.iloc[idx[3],0]-df.iloc[idx[2],0]]
             
# Data reading (total) ########################################################

for set_name in os.listdir('Data_Cybathlon/Heats_CRS08_total_mod'):
    for file_name in os.listdir('Data_Cybathlon/Heats_CRS08_total_mod/' + set_name):
        if "GameEvents" in file_name:
            time_total_mod.append(time_reading_all('Data_Cybathlon/Heats_CRS08_total_mod/'+ set_name+'/'+file_name))
        
for set_name in os.listdir('Data_Cybathlon/Heats_CRS08_total_no_mod'):
    for file_name in os.listdir('Data_Cybathlon/Heats_CRS08_total_no_mod/' + set_name):
        if "GameEvents" in file_name:
            time_total_no_mod.append(time_reading_all('Data_Cybathlon/Heats_CRS08_total_no_mod/'+ set_name+'/'+file_name))
            
# Data reading (cup) ########################################################

for set_name in os.listdir('Data_Cybathlon/Heats_CRS08_cup_mod'):
    for file_name in os.listdir('Data_Cybathlon/Heats_CRS08_cup_mod/' + set_name):
        if "GameEvents" in file_name:
            time_cup_mod.append(time_reading_cup('Data_Cybathlon/Heats_CRS08_cup_mod/'+ set_name+'/'+file_name))
            
for set_name in os.listdir('Data_Cybathlon/Heats_CRS08_cup_no_mod'):
    for file_name in os.listdir('Data_Cybathlon/Heats_CRS08_cup_no_mod/' + set_name):
        if "GameEvents" in file_name:
            time_cup_no_mod.append(time_reading_cup('Data_Cybathlon/Heats_CRS08_cup_no_mod/'+ set_name+'/'+file_name))
  
# Score computation ###########################################################           
  
for set_name in os.listdir('Data_Cybathlon/Heats_CRS08_score_mod'):
    for file_name in os.listdir('Data_Cybathlon/Heats_CRS08_score_mod/' + set_name):
        if "GameEvents" in file_name:
            score_mod.append(score_computation('Data_Cybathlon/Heats_CRS08_score_mod/'+ set_name+'/'+file_name))
            
for set_name in os.listdir('Data_Cybathlon/Heats_CRS08_score_no_mod'):
    for file_name in os.listdir('Data_Cybathlon/Heats_CRS08_score_no_mod/' + set_name):
        if "GameEvents" in file_name:
            score_no_mod.append(score_computation('Data_Cybathlon/Heats_CRS08_score_no_mod/'+ set_name+'/'+file_name))
  
# Transform into dataframe ####################################################

time_cup_mod = np.hstack(time_cup_mod)
time_cup_no_mod = np.hstack(time_cup_no_mod)
score_mod = np.hstack(score_mod)
score_no_mod = np.hstack(score_no_mod)

df = pd.DataFrame(columns=['Value', 'Metric', 'Participant', 'Condition'])
for participant_idx, participant in enumerate(['P4']):
    for value_idx, value in enumerate(time_cup_no_mod):
        df.loc[len(df)] = {'Value':value, 'Metric':'Idle task completion (s)', 'Participant':participant, 'Condition':"OFF"}
    for value_idx, value in enumerate(time_cup_mod):
        df.loc[len(df)] = {'Value':value, 'Metric':'Idle task completion (s)', 'Participant':participant, 'Condition':"ON"}
    for value_idx, value in enumerate(score_no_mod):
        df.loc[len(df)] = {'Value':value, 'Metric':'Total score (-)', 'Participant':participant, 'Condition':"OFF"}
    for value_idx, value in enumerate(score_mod):
        df.loc[len(df)] = {'Value':value, 'Metric':'Total score (-)', 'Participant':participant, 'Condition':"ON"}

    
# Plots #######################################################################

import seaborn as sns
fig=sns.catplot(
    data=df, kind="swarm",
    x="Condition", y="Value", hue="Condition", col="Metric",aspect=1.1, height=3,
    sharey=False, s=60)
fig.set_axis_labels("", "")
fig.set_titles("{col_name}")
met = ['Idle task completion (s)','Total score (-)']
alt = ['greater','less']
for i in range(2):
    ax = fig.axes.flat[i]
    v1 = df.loc[(df['Participant'] == 'P4') & (df['Metric'] == met[i]) & (df['Condition'] == 'OFF')]["Value"]
    v2 = df.loc[(df['Participant'] == 'P4') & (df['Metric'] == met[i]) & (df['Condition'] == 'ON')]["Value"]
    res_stats = stats.ttest_ind(v1, v2,alternative=alt[i])
    if res_stats.pvalue < 0.001:
        ax.plot([0,1],[150,150],c='k')
        ax.annotate('***',xy=(0.5,150), ha='center')
    elif res_stats.pvalue < 0.01:
        ax.plot([0,1],[150,150],c='k')
        ax.annotate('**',xy=(0.5,150), ha='center')
    elif res_stats.pvalue < 0.05:
        ax.plot([0,1],[150,150],c='k')
        ax.annotate('*',xy=(0.5,150), ha='center')
ax0, ax1 = fig.axes[0]
ax0.set_xlim(-0.5,1.5)
ax0.set_ylim(20,170)
ax1.set_ylim(6.5,10.9)
fig.tight_layout()
plt.savefig('cybathlon_performance.svg',dpi=300)




