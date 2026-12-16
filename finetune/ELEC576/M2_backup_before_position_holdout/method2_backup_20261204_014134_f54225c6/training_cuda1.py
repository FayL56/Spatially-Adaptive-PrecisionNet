import numpy as np
import torch, torch.optim
import torch.nn as nn
import torch.nn.functional as F
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark =True
dtype = torch.cuda.FloatTensor
import os, sys, json, glob
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from math import ceil
import argparse
from PIL import Image
import hdf5storage

from torch.utils.data import Dataset, DataLoader
import cv2
import random

import models.ensemble as ensemble
import models.dataset as ds
#import models.dataset_coord as ds

import helper as hp
import models.loss_L1L2 as L
#from models_unets.unet import Unet
#from models_unets.unet_coordgate import Unet
from models.resunet_vb2 import ResUnet_VB
#from models.resunet_coordgate_small import ResUnet_VB
#from models.resunet_coordconv_small import ResUnet_VB
import models.save_loss as SL

import time

parser = argparse.ArgumentParser()
# Training settings
parser.add_argument('--epochs', default=300, type=int)
parser.add_argument('--lr', default=1e-4, type=float)
parser.add_argument('--batch_size', default=20, type=int)
parser.add_argument('--device', default='0,1')
parser.add_argument('--load_path',default=None)
#parser.add_argument('--load_path',default='./saved_data/trained_20240804continuous_allpos_size256_range500_resunetcoordgate_L2L1_51/')#default=None
parser.add_argument('--save_checkponts',default=True)

# Loss functions
parser.add_argument('--lambda_L1',default=0.2)
parser.add_argument('--lambda_DL1',default=0.0) # 0.5*lambda_L1
parser.add_argument('--lambda_L2',default=1.0)
parser.add_argument('--lambda_DL2',default=0.0) # 0.5*lambda_L2
parser.add_argument('--lambda_RMS',default=0.0)
parser.add_argument('--lambda_SSIM',default=0.0)


def main():

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device

    # Image cropping parameters
    image_height_org = 320 #486 #256 #1944
    image_width_org = 320 #648 #256 #2592
    image_height_crop = 320 #480 # 1904 #1936 #480#256 #1936
    image_width_crop = 320 #640 #2224 #1904 #2592 #640#256 #2592
    image_shift_height = 0
    image_shift_width = 0

    # Target reconstruction parameters
    target_height = image_height_crop #1936 #480#256 #1936 #256
    target_width = image_width_crop #2592 #640#256 #2592 #256

    # Training/testing dataset path
 #   filepath_gt = 'C:/Users/Huayu/Desktop/Huayu/Projects/HRME-LFOV/finetune/forwardModel/Training_Data/20240612continuous_allPos_256coords_range500/train_groundtruth_select/' #processed_gt_2048/'
 #   filepath_meas = 'C:/Users/Huayu/Desktop/Huayu/Projects/HRME-LFOV/finetune/forwardModel/Training_Data/20240612continuous_allPos_256coords_range500/train_capture_select/' #processed_cap_2048/'
 #   filepath_val_gt = 'C:/Users/Huayu/Desktop/Huayu/Projects/HRME-LFOV/finetune/forwardModel/Training_Data/20240612continuous_allPos_256coords_range500/val_groundtruth_select/' #processed_val_gt/'
 #   filepath_val_meas = 'C:/Users/Huayu/Desktop/Huayu/Projects/HRME-LFOV/finetune/forwardModel/Training_Data/20240612continuous_allPos_256coords_range500/val_capture_select/' #processed_val_cap/'

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.abspath(os.path.join(
        script_dir,
        '..',
        'forwardModel',
        'Training_Data',
        '20261001_v2_realPSF_500'
    ))

    filepath_gt = sorted(glob.glob(
        os.path.join(data_root, 'train_groundtruth_select', '*.png')
    ))
    filepath_meas = sorted(glob.glob(
        os.path.join(data_root, 'train_capture_select', '*.png')
    ))
    filepath_val_gt = sorted(glob.glob(
        os.path.join(data_root, 'val_groundtruth_select', '*.png')
    ))
    filepath_val_meas = sorted(glob.glob(
        os.path.join(data_root, 'val_capture_select', '*.png')
    ))

    assert len(filepath_gt) > 0, 'No training images found'
    assert len(filepath_val_gt) > 0, 'No validation images found'
    assert len(filepath_gt) == len(filepath_meas), \
        'Training capture and ground-truth counts do not match'
    assert len(filepath_val_gt) == len(filepath_val_meas), \
        'Validation capture and ground-truth counts do not match'
    assert [os.path.basename(x) for x in filepath_gt] == \
           [os.path.basename(x) for x in filepath_meas], \
           'Training filenames do not match'
    assert [os.path.basename(x) for x in filepath_val_gt] == \
           [os.path.basename(x) for x in filepath_val_meas], \
           'Validation filenames do not match'

    print('Dataset root:', data_root)

    print('training images:', len(filepath_gt),
            'testing images:', len(filepath_val_gt))

    dataset_train = ds.load_data(filepath_gt, filepath_meas, image_height_org, image_width_org,
                                image_height_crop, image_width_crop, image_shift_height, image_shift_width)
    dataloader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=1,
        pin_memory=True
    )

    dataset_test = ds.load_data(filepath_val_gt, filepath_val_meas, image_height_org, image_width_org,
                                image_height_crop, image_width_crop, image_shift_height, image_shift_width)
    dataloader_test = DataLoader(
        dataset_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=1,
        pin_memory=True
    )

    unet_layer = ResUnet_VB(channels=1, dim=16, out_dim=1, dim_mults=(1,2,4,8), resnet_block_groups=8)
    #unet_layer = Unet(n_channel_in=1, n_channel_out=1, residual=False, down='maxpool', up='bilinear', activation='relu').to(device)

    device = torch.device(
        'cuda:0' if torch.cuda.is_available() else 'cpu'
    )
    print('Training device:', device)
    if torch.cuda.is_available():
        print('GPU:', torch.cuda.get_device_name(0))
    Gloss = L.GLoss(args).to(device)
    model = ensemble.MyEnsemble(unet_layer)        
    model.to(device)
    

    if args.load_path is not None:
        checkpoint = torch.load(args.load_path, map_location=device)
        model.load_state_dict(checkpoint)
        print('Loaded pretrained weights:', args.load_path)

    best_loss = float('inf')
    starter = 0


    print("Start training")
    optimizer = torch.optim.Adam(model.parameters(), lr = args.lr)
    
    if args.save_checkponts == True:
        filepath_save = os.path.join(
            script_dir,
            'saved_data',
            'finetuned_20261001_realPSF_500'
        ) + os.sep

        if not os.path.exists(filepath_save):
            os.makedirs(filepath_save)
    
        with open(filepath_save + 'args.json', 'w') as fp:
            json.dump(vars(args), fp)
    

    for itr in range(starter,args.epochs):

  #      if itr % 1000 == 0 and itr > 1:
  #              args.lr = args.lr / 2
  #              for g in optimizer.param_groups:
  #                  g['lr'] = args.lr
  #                  print('Update LR: ', g['lr'])
        
        start = time.time()
        for i_batch, sample_batched in enumerate(dataloader_train):
            
            optimizer.zero_grad()

            out = model(sample_batched['meas'].to(device))
           # out = hp.crop_out_training(out, target_height, target_width, image_shift_height, image_shift_width)
            gt = sample_batched['im_gt'].to(device)
           # gt = hp.crop_out_training(gt, target_height, target_width, image_shift_height, image_shift_width)
            Gloss(output=out, target=gt)
            Gloss.total_loss.backward()
                
            
            optimizer.step()
            
            print('epoch: ', itr, 'LR:', args.lr, ' batch: ', i_batch, ' loss: ', Gloss.total_loss.item(), end='\r')
 
      #  output_numpy = out.detach().cpu().numpy()[0][0]
      #  gt_numpy = gt.detach().cpu().numpy()[0][0]
      #  meas_numpy = sample_batched['meas'].detach().cpu().numpy()[0][0]

        if args.save_checkponts == True:
            torch.save(model.state_dict(), filepath_save + 'model_noval.pt')
            if itr%30==0:
                    modelname = f'model_epoch_{itr}.pt'
                    modelpath = os.path.join(filepath_save, modelname)
                    torch.save(model.state_dict(), modelpath)
        
        
        if itr%1==0:
            total_loss=0
            batch_num = 0
            for i_batch, sample_batched in enumerate(dataloader_test):
                with torch.no_grad():
                    out = model(sample_batched['meas'].to(device))
                  #  out = hp.crop_out_training(out, target_height, target_width, image_shift_height, image_shift_width)
                    gt = sample_batched['im_gt'].to(device)
                  #  gt = hp.crop_out_training(gt, target_height, target_width, image_shift_height, image_shift_width)
              
                    Gloss(output=out, target=gt)
                    total_loss+=Gloss.total_loss.item()
                    batch_num = batch_num + 1
                    
                  #  print('loss for testing image ',itr,' ',i_batch, Gloss.total_loss.item())
            avg_loss = total_loss/batch_num

            print('Total loss for testing set ',itr,' ', total_loss, 'average loss ', avg_loss, end='\n')
        
            output_numpy = out.detach().cpu().numpy()[0][0]
            gt_numpy = gt.detach().cpu().numpy()[0][0]
            meas_numpy = sample_batched['meas'].detach().cpu().numpy()[0][0]    
                 
            if args.save_checkponts == True:

                im_gt = Image.fromarray((np.clip(gt_numpy/np.max(gt_numpy),0,1)*255).astype(np.uint8))
                im = Image.fromarray((np.clip(output_numpy/np.max(output_numpy),0,1)*255).astype(np.uint8))
                im.save(filepath_save + str(itr) + str() + '.png')
                im_gt.save(filepath_save + str(itr) + 'gt.png')
                SL.save_loss_to_file(itr, avg_loss, filename = filepath_save + 'loss_history.txt')
            
            
            if avg_loss<best_loss:
                best_loss=avg_loss
    
                # update best model
                if args.save_checkponts == True:
                    torch.save(model.state_dict(), filepath_save + 'model.pt')
                    SL.save_loss_to_file(itr, avg_loss, filename = filepath_save + 'best_loss.txt')
                   # np.savetxt(filepath_save + 'best_loss.txt', [best_loss])
            


        stop = time.time()
        print('Total time for epoch #', itr, ': ', stop-start,'s')

        
if __name__ == '__main__':
    main()
