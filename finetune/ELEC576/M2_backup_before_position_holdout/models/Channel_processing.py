import numpy as np
import torch, torch.optim
import torch.nn as nn
import torch.nn.functional as F
import helper as hp

   
def combine_channels(img, model_filepath_1, model_filepath_2,  model_filepath_3,  model_filepath_4,  model_filepath_5, device):
    
    model_1, args_1 = hp.load_model(model_filepath_1, device = device)
    model_2, args_2 = hp.load_model(model_filepath_2, device = device)
   # model_3, args_3 = hp.load_model(model_filepath_3, device = device)
   # model_4, args_4 = hp.load_model(model_filepath_4, device = device)
   # model_5, args_5 = hp.load_model(model_filepath_5, device = device)

    channel_1 = model_1((img))
    channel_2 = model_2((img))
  #  channel_3 = model_3((img))
  #  channel_4 = model_4((img))
  #  channel_5 = model_5((img))

    #x = torch.cat([channel_1, channel_2, channel_3, channel_4, channel_5], dim=1)
    x = torch.cat([channel_1, channel_2], dim=1)

  #  del model_1, model_2, model_3, model_4, model_5, channel_1, channel_2, channel_3, channel_4, channel_5

    
    torch.cuda.empty_cache() 
   # x = torch.cat([channel_1, channel_2, channel_3, channel_4], dim=1)
  #  print(x.shape)


    return x
