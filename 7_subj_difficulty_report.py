# -*- coding: utf-8 -*-
"""
Created on Wed Jun 26 10:20:56 2024

@author: CAG329
"""

# Packages ####################################################################

import numpy as np
import pathlib
import os
import scipy.io
import matplotlib.pyplot as plt
from scipy import stats

# Parameters and data #########################################################

CRS02_no_mod = [1.5,3,1.5,4,2,2,3.75]
CRS02_mod = [1,2,1.5,1,1.25,1.25,1.25]

CRS07_no_mod = []
CRS07_mod = []

CRS08_no_mod = []
CRS08_mod = []

# Statistical analysis ########################################################

res_stats_CRS02 = stats.ttest_ind(CRS02_no_mod, CRS02_mod, alternative='greater')
res_stats_CRS07 = stats.ttest_ind(CRS07_no_mod, CRS07_mod, alternative='greater')
res_stats_CRS08 = stats.ttest_ind(CRS08_no_mod, CRS08_mod, alternative='greater')

# Plot ########################################################################

fig,axs=plt.subplots(figsize=(5.8,4.8))
ticks = ['P2', 'P3', 'P4']
no_mod_plot = plt.violinplot([CRS02_no_mod,CRS02_no_mod,CRS02_no_mod],
                                positions=np.array(np.arange(3))-0.15, 
                                widths=0.25)
mod_plot = plt.violinplot([CRS02_mod,CRS02_mod,CRS02_mod],
                                positions=np.array(np.arange(3))+0.15, 
                                widths=0.25)
def define_box_properties(plot_name, color_code, label):
    for k, v in plot_name.items():
        plt.setp(plot_name.get(k), color=color_code)         
    # use plot function to draw a small line to name the legend.
    plt.plot([], c=color_code, label=label)
    plt.legend() 
define_box_properties(no_mod_plot, 'tab:blue', 'w/o correction')
define_box_properties(mod_plot, 'tab:orange', 'With correction')
plt.xticks(np.arange(0, len(ticks)), ticks)
plt.ylabel('Reported difficulty [-]')
plt.grid()

# Add signficance results #####################################################

y_max = max([np.mean(CRS02_no_mod) + np.std(CRS02_no_mod),np.mean(CRS02_mod) + np.std(CRS02_mod)]) + 0.6
axs.plot([-0.15,0.15],[y_max,y_max],c='k')
if res_stats_CRS02.pvalue < 0.001:
    axs.annotate("***",xy = (0,y_max), ha='center')
elif res_stats_CRS02.pvalue < 0.01:
    axs.annotate("**",xy = (0,y_max), ha='center')
elif res_stats_CRS02.pvalue < 0.05:
    axs.annotate("*",xy = (0,y_max), ha='center')
else:
    axs.annotate("n.s.",xy = (0,y_max), ha='center')
    
y_max = max([np.mean(CRS07_no_mod) + np.std(CRS07_no_mod),np.mean(CRS07_mod) + np.std(CRS07_mod)]) + 0.5
axs.plot([-0.15+1,0.15+1],[y_max,y_max],c='k')
if res_stats_CRS07.pvalue < 0.001:
    axs.annotate("***",xy = (1,y_max), ha='center')
elif res_stats_CRS07.pvalue < 0.01:
    axs.annotate("**",xy = (1,y_max), ha='center')
elif res_stats_CRS07.pvalue < 0.05:
    axs.annotate("*",xy = (1,y_max), ha='center')
else:
    axs.annotate("n.s.",xy = (1,y_max), ha='center')
    
y_max = max([np.mean(CRS08_no_mod) + np.std(CRS08_no_mod),np.mean(CRS08_mod) + np.std(CRS08_mod)]) + 0.5
axs.plot([-0.15+2,0.15+2],[y_max,y_max],c='k')
if res_stats_CRS08.pvalue < 0.001:
    axs.annotate("***",xy = (2,y_max), ha='center')
elif res_stats_CRS08.pvalue < 0.01:
    axs.annotate("**",xy = (2,y_max), ha='center')
elif res_stats_CRS08.pvalue < 0.05:
    axs.annotate("*",xy = (2,y_max), ha='center')
else:
    axs.annotate("n.s.",xy = (2,y_max), ha='center')
    
plt.savefig('difficulty_report.png', dpi=200)