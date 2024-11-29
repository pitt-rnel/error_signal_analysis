# -*- coding: utf-8 -*-
"""
Created on Wed Jun 26 10:20:56 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import scipy.stats
import pandas as pd
import re
import matplotlib.pyplot as plt
import random
import os
import dateutil.parser as dparser
import matplotlib.dates as mdates

# Parameters ##################################################################

offset = 60

# Initialization ##############################################################

time_total_mod      = []
time_cup_mod        = []
time_total_no_mod   = []
time_cup_no_mod     = []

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
