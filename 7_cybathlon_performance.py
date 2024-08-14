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

# CRS08_no_mod = [4*60+5,3*60+44,3*60+44]
# CRS08_mod = [3*60+52,3*60+42,3*60+26]

# CRS08_no_mod = [127,49,51,62,35,62,35,176,54,57]
# CRS08_mod = [53,49,62,88]

# CRS08_no_mod = [17,25,5,5,23,4,33,16,24,14]
# CRS08_mod = [10,6,11,14]

CRS08_no_mod = [17,25,5,5,23,4,33,16,24,14,127,49,51,62,35,62,35,176,54,57]
CRS08_mod = [10,6,11,14,53,49,62,88]

np.mean(CRS08_no_mod)
np.mean(CRS08_mod)


# Statistical analysis ########################################################

res_stats_CRS08 = stats.ttest_ind(CRS08_no_mod, CRS08_mod, alternative='greater')

# Plot ########################################################################

fig,axs=plt.subplots(figsize=(5.8,4.8))
ticks = ['P4']
no_mod_plot = plt.violinplot([CRS08_no_mod],
                                positions=np.array(np.arange(1))-0.15, 
                                widths=0.25)
mod_plot = plt.violinplot([CRS08_mod],
                                positions=np.array(np.arange(1))+0.15, 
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
plt.ylabel('Completion time [s]')
plt.grid()

# Add signficance results #####################################################
    
y_max = max([max(CRS08_no_mod),max(CRS08_mod)]) + 0.2
axs.plot([-0.15,0.15],[y_max,y_max],c='k')
if res_stats_CRS08.pvalue < 0.001:
    axs.annotate("***",xy = (0,y_max), ha='center')
elif res_stats_CRS08.pvalue < 0.01:
    axs.annotate("**",xy = (0,y_max), ha='center')
elif res_stats_CRS08.pvalue < 0.05:
    axs.annotate("*",xy = (0,y_max), ha='center')
else:
    axs.annotate("n.s.",xy = (0,y_max), ha='center')
    
plt.savefig('cybathlon_results.png', dpi=200)