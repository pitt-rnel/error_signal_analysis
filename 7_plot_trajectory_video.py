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
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2
# %matplotlib qt

# Parameters ##################################################################

file_names = [
        # 'CRS02_2150_3_data.mat',
        # 'CRS02_2150_4_data.mat',

        # 'CRS02_2153_10_data.mat',
        # 'CRS02_2153_11_data.mat',

        'CRS02_2155_3_data.mat',
        'CRS02_2155_4_data.mat',
    
        # 'CRS02_2155_5_data.mat',
        # 'CRS02_2155_6_data.mat',


        # 'CRS02_2157_9_data.mat',
        # 'CRS02_2157_10_data.mat',

    # 'CRS02_2158_6_data.mat',
    # 'CRS02_2158_7_data.mat',


    # 'CRS02_2161_9_data.mat',
    # 'CRS02_2161_10_data.mat',
    
        # 'CRS08_73H_3_data.mat',
        # 'CRS08_73H_4_data.mat',
       
        # 'CRS08_76H_4_data.mat',
        # 'CRS08_76H_5_data.mat',
 ]

image_folder = 'video_images'
video_name = 'video.avi'

# Data reading ################################################################

    
dir_path = pathlib.Path(os.getcwd(),"Data_online",file_names[0])
mat = scipy.io.loadmat(dir_path.__str__())
kin_0 = mat["kin"]

dir_path = pathlib.Path(os.getcwd(),"Data_online",file_names[1])
mat = scipy.io.loadmat(dir_path.__str__())
kin_1 = mat["kin"]

# number_steps = np.min([kin_0.shape[0],kin_1.shape[0]])
number_steps = 5000


for i in tqdm(range(40,number_steps,10)):
    
    fig, axs = plt.subplots(1,2)

            

    axs[0].plot(kin_0[:i,0],kin_0[:i,1],alpha = 0.5)
    axs[1].plot(kin_1[:i,0],kin_1[:i,1],c='tab:orange',alpha = 0.5)    
    
    axs[0].scatter(kin_0[i,0],kin_0[i,1],c="tab:blue")
    axs[1].scatter(kin_1[i,0],kin_1[i,1],c="tab:orange")
   
    axs[0].scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k")
    axs[0].grid()
    axs[1].scatter(np.array([0,2,1.4,0,-1.4,-2,-1.4,0,1.4])*0.1,np.array([0,0,1.4,2,1.4,0,-1.4,-2,-1.4])*0.1,c="k")
    axs[1].grid()
    
    axs[0].set_title("No modulation")
    axs[0].set_ylim([-0.3,0.3])
    axs[0].set_xlim([-0.3,0.3])
    axs[1].set_ylim([-0.3,0.3])
    axs[1].set_xlim([-0.3,0.3])
    axs[1].set_title("Error modulation")

    axs[0].set_aspect('equal', adjustable='box')  
    axs[1].set_aspect('equal', adjustable='box')
    
    axs[0].set_yticklabels([])
    axs[0].set_xticklabels([])
    
    axs[1].set_yticklabels([])
    axs[1].set_xticklabels([])
    
    plt.tight_layout()
    
    plt.savefig(image_folder +'/' + str(i))
    plt.close(fig)
    




images = [img for img in os.listdir(image_folder) if img.endswith(".png")]
frame = cv2.imread(os.path.join(image_folder, images[0]))
height, width, layers = frame.shape

video = cv2.VideoWriter(video_name, 0, 50, (width,height))

for image in tqdm(images):
    video.write(cv2.imread(os.path.join(image_folder, image)))

cv2.destroyAllWindows()
video.release()