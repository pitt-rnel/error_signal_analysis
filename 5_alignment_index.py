# -*- coding: utf-8 -*-
"""
Created on Fri May 17 12:08:47 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib
from sklearn import linear_model
from scipy import stats
from tqdm import tqdm
import random
from sklearn.decomposition import PCA
from itertools import groupby
# %matplotlib qt

# Parameters ##################################################################

file_names = [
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
  'CRS02_2017_18_data.mat'
 ]

# Size of pre-error window
d = 20

# Data reading ################################################################

file_name = file_names[-20]
dir_path = pathlib.Path(os.getcwd(),"data",file_name)
mat = scipy.io.loadmat(dir_path.__str__())
frm = mat["frm"]
frs = mat["frs"]
kin = mat["kin"]
targ_pos = mat["targ_pos"]
phase = mat["phase"][0]
phase_name = mat["phase_name"][0]

# Distance computation ####################################################
    
distance = np.zeros((kin.shape[0],2))
for i in range(kin.shape[0]):
    distance[i,:] = np.array([kin[i,0] - targ_pos[i,1],kin[i,1] - targ_pos[i,0]])
abs_distance = np.sqrt(distance[:,0]**2 + distance[:,1]**2)

# Epochs definition #######################################################

idx_error   = np.where(np.logical_and(np.diff(abs_distance)>0,np.diff(abs_distance)<0.1))[0]
idx_error = [i for i in idx_error if phase_name[phase[i]-1][0]=='Reach']

idx_correct = np.where(np.diff(abs_distance)<0)[0]
idx_correct = [i for i in idx_correct if phase_name[phase[i]-1][0]=='Reach']

idx_pre_error = []
for i in range(len(np.diff(abs_distance))):
    if i in idx_correct and bool(set(idx_error) & set(range(i,i+d))):
        idx_pre_error.append(i)
idx_correct = [i for i in idx_correct if i not in idx_pre_error]

types = np.zeros(len(abs_distance))
for i in range(len(abs_distance)):
    if i in idx_error:            
        types[i] = -1
    elif i in idx_pre_error:            
        types[i] = 1
    elif i in idx_correct:            
        types[i] = 2
        
# Keep Reach phase ########################################################

idx = [i for i in range(1,len(phase)) if phase[i]>1 and phase_name[phase[i]-1][0]=='Reach']
idx=np.sort(idx)
frm = frm[idx,:]
abs_distance = abs_distance[idx]
distance = distance[idx,:]    
types = types[idx]    
idx_correct = np.where(types == 2)[0]
idx_pre_error = np.where(types == 1)[0]
idx_error = np.where(types == -1)[0]

# Alignment index #############################################################

M = 10
n_samples = 1000

transformer = PCA(n_components=M)
transformer.fit(frm[idx_correct,:])
V = transformer.components_
C = np.cov(frm[idx_error,:].T)
U, S, Vh = np.linalg.svd(C, full_matrices=False)
correct_vs_error = np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M])

transformer = PCA(n_components=M)
transformer.fit(frm[idx_correct,:])
V = transformer.components_
C = np.cov(frm[idx_pre_error,:].T)
U, S, Vh = np.linalg.svd(C, full_matrices=False)
correct_vs_pre_error = np.matrix.trace(np.matmul(V,np.matmul(C,V.T)))/sum(S[:M])

C = np.cov(frm.T)    
U, S, Vh = np.linalg.svd(C, full_matrices=False)
control1 = np.zeros(n_samples)   
for i in range(n_samples):  
    z1 = np.random.normal(size=(S.shape[0], M))   
    Z1 = np.matmul(np.matmul(U,np.diag(np.sqrt(S))),z1)
    Z1 = Z1/np.linalg.norm(Z1,ord=2)
    (v1,R) = np.linalg.qr(Z1)   
    z2 = np.random.normal(size=(S.shape[0], M))   
    Z2 = np.matmul(np.matmul(U,np.diag(np.sqrt(S))),z2)
    Z2 = Z2/np.linalg.norm(Z2,ord=2)
    (v2,R) = np.linalg.qr(Z2)        
    control1[i] = np.matrix.trace( np.matmul( np.matmul(v1.T,v2),np.matmul(v2.T,v1) ) )/M
            
print(np.mean(control1))            
            
            
            
            
    
# Results #####################################################################

    # fig, axs = plt.subplots(1,2,figsize=(8,5))
    # axs[0].bar([0,1,2,3],[correct_vs_error[M_plot],
    #                    correct_vs_pre_error[M_plot],
    #                    np.mean(control1[:,M_plot]),
    #                    np.mean(control2[:,M_plot])],
    #         yerr=[0,0,np.std(control1[:,M_plot]),np.std(control2[:,M_plot])],width = barWidth,
    #         color=["tab:red","tab:orange","tab:blue","white"], edgecolor='black',
    #         hatch=['', '', '', '//'])
    # axs[0].set_ylabel("Alignment index [-]")
    # axs[0].set_xticks([0,1,2,3], ["Correct vs. \n Error","Correct vs. \n pre-error","Random \n subspaces", "Labels \n shuffling"],rotation=45)
    # axs[0].grid()
    
    # axs[1].plot(range(1,M),correct_vs_error,c="tab:red")
    # axs[1].plot(range(1,M),correct_vs_pre_error,c="tab:orange")
    # axs[1].plot(range(1,M),np.mean(control1,axis=0),c="tab:blue")
    # axs[1].fill_between(range(1,M), np.mean(control1,axis=0)-np.std(control1,axis=0), np.mean(control1,axis=0)+np.std(control1,axis=0),color="tab:blue",alpha=0.5)
    # axs[1].plot(range(1,M),np.mean(control2,axis=0),c="k",linestyle='--')
    # axs[1].fill_between(range(1,M), np.mean(control2,axis=0)-np.std(control2,axis=0), np.mean(control2,axis=0)+np.std(control2,axis=0),color="tab:grey",alpha=0.5)
    # axs[1].axvline(x=M_plot,linestyle='--',c='k')
    # axs[1].set_xlabel("PCs number")
    
    # axs[0].plot([0,3],[1.1,1.1],c='k')
    # axs[0].plot([1,3],[1.05,1.05],c='k')
    # stat_res1 = stats.ttest_1samp(control2[:,M_plot],correct_vs_error[M_plot],alternative='greater')
    # stat_res2 = stats.ttest_1samp(control2[:,M_plot],correct_vs_pre_error[M_plot],alternative='greater')
    # if stat_res1.pvalue < 0.001:
    #     axs[0].annotate("***",xy = (1.5,1.1))
    # elif stat_res1.pvalue < 0.01:
    #     axs[0].annotate("**",xy = (1.5,1.1))
    # elif stat_res1.pvalue < 0.05:
    #     axs[0].annotate("*",xy = (1.5,1.1))
    # else:
    #     axs[0].annotate("n.s.",xy = (1.5,1.1))
        
    # if stat_res2.pvalue < 0.001:
    #     axs[0].annotate("***",xy = (2,1.05))
    # elif stat_res2.pvalue < 0.01:
    #     axs[0].annotate("**",xy = (2,1.05))
    # elif stat_res2.pvalue < 0.05:
    #     axs[0].annotate("*",xy = (2,1.05))
    # else:
    #     axs[0].annotate("n.s.",xy = (2,1.05))
    
    # axs[1].grid()
           
    # fig.tight_layout()
    # plt.savefig("subspace_alignment2_"+".png",dpi = 300)