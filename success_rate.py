# -*- coding: utf-8 -*-
"""
Created on Sun Jun  1 10:22:15 2025

@author: camille
"""

# Display of the overall success rate in the HR tasks

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import pathlib
import os

plot_df = pd.read_csv(pathlib.Path(os.getcwd(),"success_rate","success_data.csv"))

plt.figure(figsize=(8, 4))
sns.stripplot(data=plot_df, x='Participant', y='SuccessRate', jitter=True)
plt.ylabel('Success Rate (sum/length)')
plt.title('Success Rate per Participant')
plt.show()
# Print mean +/- std for each participant
for participant in plot_df['Participant'].unique():
    vals = plot_df.loc[plot_df['Participant'] == participant, 'SuccessRate'].dropna()
    mean = vals.mean()
    std = vals.std()
    print(f"{participant}: {mean:.3f} +/- {std:.3f}")