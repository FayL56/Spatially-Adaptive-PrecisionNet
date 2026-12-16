import skimage.io
#import glob
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
import cv2
import torch
import numpy as np
import scipy.io
import helper as hp


class load_data(Dataset):

    def __init__(self, all_files, filepath_meas, image_height_org, image_width_org,
                             image_height_crop, image_width_crop,
                             model_filepath_1, model_filepath_2,  model_filepath_3,  model_filepath_4,  model_filepath_5):#,transform=None):

        self.all_files_gt =  all_files
        self.filepath_meas = filepath_meas
        self.image_height_org = image_height_org
        self.image_width_org = image_width_org
        self.image_height_crop = image_height_crop
        self.image_width_crop = image_width_crop
       # self.image_shift_height = image_shift_height
       # self.image_shift_width = image_shift_width

        self.model_1, args_1 = hp.load_model(model_filepath_1)
        self.model_2, args_2 = hp.load_model(model_filepath_2)
        self.model_3, args_3 = hp.load_model(model_filepath_3)
        self.model_4, args_4 = hp.load_model(model_filepath_4)
        self.model_5, args_5 = hp.load_model(model_filepath_5)
        

    def __len__(self):
        return len(self.all_files_gt)

    def __getitem__(self, idx):

        im_gt = skimage.io.imread(self.all_files_gt[idx])
        im_meas = skimage.io.imread(self.filepath_meas[idx])
        sample = {'im_gt': im_gt.astype('float32')/255., 'meas': im_meas.astype('float32')/255.}
        
        im_gt, meas = sample['im_gt'], sample['meas']
        
        crop_start_x = (self.image_height_org - self.image_height_crop) // 2 #+ self.image_shift_height
        crop_end_x = self.image_height_org - (self.image_height_org - self.image_height_crop) // 2 #+ self.image_shift_height
        crop_start_y = (self.image_width_org - self.image_width_crop) // 2 #+ self.image_shift_width
        crop_end_y = self.image_width_org - (self.image_width_org - self.image_width_crop) // 2 #+ self.image_shift_width
        
        meas= meas[crop_start_x:crop_end_x,crop_start_y:crop_end_y]
        im_gt= im_gt[crop_start_x:crop_end_x,crop_start_y:crop_end_y]

       # padding = 128

       # padded_meas = np.pad(meas, padding, mode='edge')

      #  print(padded_meas.shape)

        
        return {'im_gt': torch.from_numpy(im_gt).unsqueeze(0),
                'meas': torch.from_numpy(meas).unsqueeze(0)}
