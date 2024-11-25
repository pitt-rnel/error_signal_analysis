# -*- coding: utf-8 -*-
"""
Created on Mon May 13 13:37:09 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
from tqdm import tqdm
# %matplotlib qt

# Parameters ##################################################################

file_names_CRS02b = [
     'CRS02_1809_5_data.mat',
     'CRS02_1811_3_data.mat',
     'CRS02_1816_5_data.mat',
     'CRS02_1820_3_data.mat',
     'CRS02_1823_3_data.mat',
     'CRS02_1823_4_data.mat',
     'CRS02_1827_3_data.mat',
     'CRS02_1835_3_data.mat',
     'CRS02_1836_3_data.mat',
     'CRS02_1849_5_data.mat',
     'CRS02_1849_13_data.mat',
     'CRS02_1858_9_data.mat',
     'CRS02_1865_3_data.mat',
     'CRS02_1866_3_data.mat',
     'CRS02_1868_3_data.mat',
     'CRS02_1871_8_data.mat',
     'CRS02_1877_5_data.mat',
     'CRS02_1883_3_data.mat',
     'CRS02_1883_6_data.mat',
     'CRS02_1885_3_data.mat',
     'CRS02_1889_4_data.mat',
     'CRS02_1903_6_data.mat',
     'CRS02_1904_3_data.mat',
     'CRS02_1905_3_data.mat',
     'CRS02_1906_5_data.mat',
     'CRS02_1914_3_data.mat',
     'CRS02_1922_3_data.mat',
     'CRS02_1925_5_data.mat',
    'CRS02_1926_7_data.mat',
    'CRS02_1931_5_data.mat',
    'CRS02_1932_3_data.mat',
    'CRS02_1934_5_data.mat',
    'CRS02_1934_9_data.mat',
    'CRS02_1935_7_data.mat',
    'CRS02_1936_4_data.mat',
    'CRS02_1946_3_data.mat',
   'CRS02_1950_7_data.mat',
   'CRS02_1959_5_data.mat',
   'CRS02_1960_7_data.mat',
   'CRS02_1960_9_data.mat',
   'CRS02_1961_7_data.mat',
   'CRS02_1984_10_data.mat',
   'CRS02_1988_6_data.mat',
   'CRS02_2007_10_data.mat',
   'CRS02_2028_3_data.mat',
   'CRS02_2030_8_data.mat',
   'CRS02_2036_7_data.mat',
   'CRS02_2039_7_data.mat',
   'CRS02_2041_5_data.mat',
   'CRS02_2043_15_data.mat',
   'CRS02_2050_6_data.mat',
   'CRS02_2051_21_data.mat',
   'CRS02_2052_5_data.mat',
   'CRS02_2037_4_data.mat',
   'CRS02_2037_5_data.mat',
   'CRS02_2037_9_data.mat',
   'CRS02_2037_10_data.mat',
   'CRS02_2037_11_data.mat',
   'CRS02_2037_12_data.mat',
   'CRS02_2037_13_data.mat',
   'CRS02_2038_8_data.mat',
   'CRS02_2038_11_data.mat',
   'CRS02_2038_12_data.mat',
   'CRS02_2038_14_data.mat',
   'CRS02_2038_15_data.mat',
   'CRS02_2038_16_data.mat',
   'CRS02_2040_7_data.mat',
   'CRS02_2040_12_data.mat',
   'CRS02_2040_13_data.mat',
    'CRS02_2040_14_data.mat',
   'CRS02_2040_15_data.mat',
   'CRS02_2040_16_data.mat',
   'CRS02_2056_9_data.mat',
   'CRS02_2056_15_data.mat',
   'CRS02_2056_16_data.mat',
   'CRS02_2056_17_data.mat',
   'CRS02_2056_18_data.mat',
   'CRS02_2056_20_data.mat',
   'CRS02_2060_8_data.mat',
   'CRS02_2060_10_data.mat',
   'CRS02_2060_11_data.mat',
   'CRS02_2060_12_data.mat',
   'CRS02_2060_13_data.mat',   
'CRS02_2010_10_data.mat',
'CRS02_2010_14_data.mat',
 'CRS02_2010_15_data.mat',
 'CRS02_2010_16_data.mat',
'CRS02_2014_19_data.mat',
'CRS02_2014_20_data.mat',
 'CRS02_2014_21_data.mat',
 'CRS02_2014_22_data.mat',
 'CRS02_2014_23_data.mat',
'CRS02_2017_8_data.mat',
'CRS02_2017_9_data.mat',
'CRS02_2017_12_data.mat',
'CRS02_2017_13_data.mat',
'CRS02_2017_14_data.mat',
'CRS02_2017_15_data.mat',
 'CRS02_2017_17_data.mat',
'CRS02_2017_18_data.mat',
]

file_names_CRS07 = [
   'CRS07_147L_3_data.mat',
   'CRS07_72H_5_data.mat',
   'CRS07_150L_3_data.mat',
   'CRS07_89H_5_data.mat',
   'CRS07_102H_4_data.mat',
   'CRS07_157L_3_data.mat',
   'CRS07_159L_3_data.mat',
   'CRS07_111H_3_data.mat',
   'CRS07_161L_3_data.mat',
   'CRS07_113H_3_data.mat',
   'CRS07_163L_3_data.mat',
   'CRS07_115H_4_data.mat',
   'CRS07_118H_4_data.mat',
   'CRS07_121H_3_data.mat',
   'CRS07_122H_3_data.mat',
   'CRS07_123H_7_data.mat',
   'CRS07_166L_3_data.mat',
   'CRS07_124H_3_data.mat',
   'CRS07_125H_3_data.mat',
   'CRS07_129H_3_data.mat',
   'CRS07_131H_9_data.mat',
   'CRS07_147H_3_data.mat',
   'CRS07_154H_6_data.mat',
   'CRS07_154H_12_data.mat',
   'CRS07_154H_13_data.mat',
   'CRS07_154H_14_data.mat',
   'CRS07_154H_15_data.mat',
   'CRS07_154H_16_data.mat',
   'CRS07_162H_4_data.mat',
   'CRS07_162H_9_data.mat',
   'CRS07_162H_10_data.mat',
   'CRS07_162H_11_data.mat',
   'CRS07_162H_12_data.mat',
   'CRS07_162H_13_data.mat',
   ]

file_names_CRS08 = [
   'CRS08_8L_4_data.mat',
   'CRS08_6H_3_data.mat',
   'CRS08_8H_3_data.mat',
   'CRS08_14H_3_data.mat',
   'CRS08_15H_3_data.mat',
   'CRS08_15H_5_data.mat',
   'CRS08_16L_6_data.mat',
   'CRS08_17L_3_data.mat',
   'CRS08_18L_3_data.mat',
   'CRS08_20L_6_data.mat',
   'CRS08_28L_8_data.mat',
   'CRS08_28L_11_data.mat',
   'CRS08_30L_5_data.mat',
   'CRS08_30L_7_data.mat',
   'CRS08_32L_6_data.mat',
   'CRS08_32L_9_data.mat',
   'CRS08_35L_6_data.mat',
   'CRS08_35L_10_data.mat',
   'CRS08_37L_5_data.mat',
   'CRS08_39L_5_data.mat',
   'CRS08_41L_9_data.mat',
   'CRS08_41L_13_data.mat',
   'CRS08_43L_5_data.mat',
   'CRS08_22H_4_data.mat',
   'CRS08_28H_3_data.mat',
   'CRS08_29H_3_data.mat',
   'CRS08_30H_3_data.mat',
   'CRS08_30H_5_data.mat',
   'CRS08_38H_3_data.mat',
   'CRS08_65L_3_data.mat',
   'CRS08_41H_7_data.mat',
   'CRS08_42H_4_data.mat',
   'CRS08_72L_5_data.mat',
   'CRS08_47H_7_data.mat',
   'CRS08_51H_3_data.mat',
   'CRS08_52H_3_data.mat',
   'CRS08_52H_4_data.mat',
   'CRS08_52H_5_data.mat',
   'CRS08_52H_6_data.mat',
   'CRS08_52H_7_data.mat',
   'CRS08_53H_6_data.mat',
   'CRS08_53H_7_data.mat',
   'CRS08_53H_8_data.mat',
   'CRS08_53H_9_data.mat',
   'CRS08_54H_3_data.mat',
   'CRS08_54H_4_data.mat',
   'CRS08_54H_6_data.mat',
   'CRS08_54H_7_data.mat',
   'CRS08_54H_8_data.mat',
   'CRS08_55H_5_data.mat',
   'CRS08_55H_6_data.mat',
   'CRS08_55H_8_data.mat',
   'CRS08_55H_9_data.mat',
   'CRS08_56H_4_data.mat',
   'CRS08_56H_5_data.mat',
   'CRS08_56H_8_data.mat',
   'CRS08_56H_9_data.mat',
   'CRS08_57H_10_data.mat',
   'CRS08_57H_11_data.mat',
   'CRS08_57H_12_data.mat',
   'CRS08_58H_4_data.mat',
   'CRS08_58H_5_data.mat',
   'CRS08_58H_10_data.mat',
   'CRS08_58H_11_data.mat',
   'CRS08_59H_3_data.mat',
   'CRS08_59H_4_data.mat',
   'CRS08_59H_12_data.mat',
   'CRS08_59H_13_data.mat',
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

d = 10

# Initialization ##############################################################

ratios = {}

# Data reading ################################################################

for idx_file_names, file_names in enumerate([file_names_BCI03,file_names_CRS02b,file_names_CRS07,file_names_CRS08]):
    
    ratios[idx_file_names] = []
    
    for file_name_idx,file_name in enumerate(tqdm(file_names)):
        
        if "BCI03" in  file_name:
            dir_path = pathlib.Path(os.getcwd(),"data_Chicago",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            kin = mat["kin"]
            targ_pos = mat["targ_pos"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
        else:

            dir_path = pathlib.Path(os.getcwd(),"data",file_name)
            mat = scipy.io.loadmat(dir_path.__str__())
            kin = mat["kin"]
            targ_pos = mat["targ_pos"]
            phase = mat["phase"][0]
            phase_name = mat["phase_name"][0]
            
        # Distance computation ################################################
            
        distance = np.zeros((kin.shape[0],2))
        for i in range(kin.shape[0]):
            distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
        abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)
    
        # Epochs definition ###################################################

        idx_error   = np.where(np.logical_and(np.diff(abs_distance)>0,np.diff(abs_distance)<0.1))[0]
        idx_error = [i for i in idx_error if phase_name[phase[i]-1][0]=='Reach']

        idx_correct = np.where(np.diff(abs_distance)<0)[0]
        idx_correct = [i for i in idx_correct if phase_name[phase[i]-1][0]=='Reach']

        idx_pre_error = [i for i in idx_correct if bool(set(idx_error) & set(range(i,i+d+1)))]
        idx_correct = [i for i in idx_correct if i not in idx_pre_error]
                
        types = np.zeros(len(abs_distance))
        types[idx_error] = -1
        types[idx_pre_error] = 1
        types[idx_correct] = 2
        
        # Results #############################################################
        
        ratios[idx_file_names].append(len(np.where(types == -1)[0])/len(np.where(types == 2)[0]))
            