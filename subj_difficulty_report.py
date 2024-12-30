# -*- coding: utf-8 -*-
"""
Created on Wed Jun 26 10:20:56 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Parameters and data #########################################################

CRS02_no_mod = [3.75,2   ,2   ,1,1.5,3,4.5,1]
CRS02_mod =    [1.25,1.25,1.25,1,1.5,2,2.5,1]

# BCI03_mod =    [5,6.5,6,7.5,8,8,4  ,6]
# BCI03_no_mod = [7,8  ,6,8  ,8,8,6.5,7.5]
BCI03_mod =    [5,6.5,6,7.5,8,8,4  ,6,  7,6,  9,9,  9]
BCI03_no_mod = [7,8  ,6,8  ,8,8,6.5,7.5,8,8.5,9,8.5,9]

CRS08_no_mod = [4,3,4,4,2.25,7,7,5,7,4,6,4]
CRS08_mod =    [3,3,3,3,2   ,7,5,6,4,5,5,5]

# Plot ########################################################################

fig,axs=plt.subplots(figsize=(5.8,4.8))
ticks = ['C2', 'P2', 'P4']
barWidth = 0.35
x0 = np.arange(len(ticks)) 
x1 = [x + 0.5*barWidth for x in x0] 
x2 = [x + 1.5*barWidth for x in x0] 
axs.bar(x1,[np.mean(BCI03_no_mod),np.mean(CRS02_no_mod),np.mean(CRS08_no_mod)],
        yerr=[np.std(BCI03_no_mod)/np.sqrt(len(BCI03_no_mod)),
              np.std(CRS02_no_mod)/np.sqrt(len(CRS02_no_mod)),
              np.std(CRS08_no_mod)/np.sqrt(len(CRS08_no_mod))], width = barWidth, label = "Modulation OFF")
axs.bar(x2,[np.mean(BCI03_mod),np.mean(CRS02_mod),np.mean(CRS08_mod)],
        yerr=[np.std(BCI03_mod)/np.sqrt(len(BCI03_mod)),
              np.std(CRS02_mod)/np.sqrt(len(CRS02_mod)),
              np.std(CRS08_mod)/np.sqrt(len(CRS08_mod))], width = barWidth, label = "Modulation ON")
plt.grid()
plt.ylabel('Reported difficulty [-]')
axs.set_xticks([r + barWidth for r in range(len(ticks))],ticks)

# Automatize stat results #####################################################
            
def stat_results(no_mod_values, mod_values, x_pos_1, x_pos_2,alt):
    if len(no_mod_values) == len(mod_values):
        res_stats = stats.ttest_rel(no_mod_values, mod_values,alternative=alt)
    else:
        res_stats = stats.ttest_ind(no_mod_values, mod_values,alternative=alt)
    y_max = max([np.mean(no_mod_values),np.mean(mod_values)])*1.1
    if res_stats.pvalue < 0.001:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("***",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.01:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("**",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
    elif res_stats.pvalue < 0.05:
        axs.plot([x_pos_1,x_pos_2],[y_max,y_max],c='k')
        axs.annotate("*",xy = (x_pos_1 + (x_pos_2-x_pos_1)/2,y_max), ha='center')
        
stat_results(BCI03_no_mod, BCI03_mod, 0.175,0.525,'greater')
stat_results(CRS02_no_mod, CRS02_mod, 1.35-0.35*0.5,1.35+0.35*0.5,'greater')
stat_results(CRS08_no_mod, CRS08_mod, 2.35-0.35*0.5,2.35+0.35*0.5,'greater')

axs.legend()
    
plt.savefig('difficulty_report.png', dpi=200)
