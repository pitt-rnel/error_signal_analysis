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
import matplotlib
from scipy import stats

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
  
# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2,y_max,axis,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    # y_max = max([np.mean(no_mod_values),np.mean(mod_values)])*1.1
    if res_stats.pvalue < 0.001:
        axs[axis].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis].annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs[axis].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis].annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs[axis].plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs[axis].annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
            
# Plot results ################################################################

time_cup_mod = np.hstack(time_cup_mod)
time_cup_no_mod = np.hstack(time_cup_no_mod)
score_mod = np.hstack(score_mod)
score_no_mod = np.hstack(score_no_mod)

# matplotlib.rcParams.update({'font.size': 12})

fig, axs = plt.subplots(1, 2,figsize=(6, 3))
ticks = ['P4']
barWidth = 0.35
dist = 0.25

no_mod_plot = axs[0].boxplot(time_cup_no_mod,
                               positions=[0-dist], 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[0].boxplot(time_cup_mod,
                               positions=[0+dist], 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
# axs[0].legend([no_mod_plot["boxes"][0], 
#             mod_plot["boxes"][0]], 
#             ['Mod. OFF', 'Mod. ON'], 
#             loc='upper left')
axs[0].set_ylabel("Idle task completion (s)")
stat_results(time_cup_no_mod, time_cup_mod, 0-dist,0+dist,max(time_cup_no_mod)*1.05,0,'greater')
axs[0].spines[['right', 'top']].set_visible(False)
axs[0].set_xticks(np.arange(0, len(ticks)), ticks)

no_mod_plot = axs[1].boxplot(score_no_mod,
                               positions=[0-dist], 
                               widths=barWidth,showfliers=True,patch_artist=True)
mod_plot = axs[1].boxplot(score_mod,
                               positions=[0+dist], 
                               widths=barWidth,showfliers=True,patch_artist=True)
for patch in no_mod_plot['boxes']:
    patch.set_facecolor("tab:blue")
for patch in mod_plot['boxes']:
    patch.set_facecolor("tab:orange")
# axs[0].legend([no_mod_plot["boxes"][0], 
#             mod_plot["boxes"][0]], 
#             ['Mod. OFF', 'Mod. ON'], 
#             loc='upper left')
axs[1].set_ylabel("Total score (-)")
stat_results(score_no_mod, score_mod, 0-dist,0+dist,max(score_no_mod)*1.05,1,'greater')
axs[1].spines[['right', 'top']].set_visible(False)
axs[1].set_xticks(np.arange(0, len(ticks)), ticks)

fig.tight_layout()

plt.savefig('cybathlon_performance.png', dpi=300)






