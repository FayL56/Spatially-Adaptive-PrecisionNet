import os
from PIL import Image
import numpy as np
import hdf5storage

# Define the folder path
folder_path = 'C:/Users/Huayu/Desktop/Huayu/Projects/HRME-LFOV/finetune/forwardModel/Training_Data/20240813continuous_allPos_256coords_newsensor/val_capture_select_coords/'
folder_savepath = 'C:/Users/Huayu/Desktop/Huayu/Projects/HRME-LFOV/finetune/forwardModel/Training_Data/20240813continuous_allPos_256coords_newsensor/val_capture_select_coords_npy/'
# Get a sorted list of image file names in the folder
image_files = sorted([f for f in os.listdir(folder_path) if f.endswith(('mat'))])
k = 0
# Loop through and open each image
for image_file in image_files:
    # Construct the full path to the image
    image_path = os.path.join(folder_path, image_file)
    
    # Open the image using PIL
    im_all = hdf5storage.loadmat(image_path)
    im_meas = im_all['measure_save']
  #  print(im_meas.shape)
    im_coords = im_all['coords_save']

    im_meas = im_meas.astype('float32')/np.max(im_meas)
    im_coords = im_coords.astype('float32')

    meas = np.concatenate((im_meas[np.newaxis, ...], im_coords), axis=0)

    save_path = os.path.join(folder_savepath, image_file)
   # np.savez(save_path, meas = im_meas, coords = im_coords)
    np.save(save_path, meas)
    k = k+1
    print('saved image: ', k)


