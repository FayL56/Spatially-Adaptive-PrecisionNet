"""
Author: Vivek Boominathan
Website: https://vivekboominathan.com/

Stripped down from https://github.com/lucidrains/denoising-diffusion-pytorch
Modified with added Pyramid Pooling Module (PPM from PSPNet)

model = ResUnet_VB(channels=3, dim=16, out_dim=1, dim_mults=(1,2,4,8), resnet_block_groups=8)
"""

from functools import partial

import torch
from torch import nn
import torch.nn.functional as F

from einops import reduce
from einops.layers.torch import Rearrange

# helpers functions

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

# small helper modules

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x

def Upsample(dim, dim_out = None):
    return nn.Sequential(
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding = 1)
        
    )

def Downsample(dim, dim_out = None):
    return nn.Sequential(
       # Rearrange('b c (h p1) (w p2) -> b (c p1 p2) h w', p1 = 2, p2 = 2),
       # nn.Conv2d(dim * 4, default(dim_out, dim), 1)
        nn.Conv2d(dim, default(dim_out, dim), kernel_size=2, stride=2, groups=dim)
    )

class WeightStandardizedConv2d(nn.Conv2d):
    """
    https://arxiv.org/abs/1903.10520
    weight standardization purportedly works synergistically with group normalization
    """
    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3

        weight = self.weight
        mean = reduce(weight, 'o ... -> o 1 1 1', 'mean')
        var = reduce(weight, 'o ... -> o 1 1 1', partial(torch.var, unbiased = False))
        normalized_weight = (weight - mean) * (var + eps).rsqrt()

        return F.conv2d(x, normalized_weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

# building block modules

class Block(nn.Module):
    def __init__(self, dim, dim_out, groups = 8):
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding = 1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)

        x = self.act(x)
        return x
    
class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, groups = 8):
        super().__init__()

        self.block1 = Block(dim, dim_out, groups = groups)
        self.block2 = Block(dim_out, dim_out, groups = groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x):

        h = self.block1(x)
        h = self.block2(h)

        return h + self.res_conv(x)
    

class PPM(nn.Module):
    def __init__(self, in_dim, reduction_dim, bins):
        super(PPM, self).__init__()
        self.features = nn.ModuleList([])
        for bin in bins:
            self.features.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(bin),
                nn.Conv2d(in_dim, reduction_dim, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=1, num_channels=reduction_dim), # original paper used nn.BatchNorm2d(reduction_dim),
                nn.SiLU(inplace=True), # original paper used nn.ReLU(inplace=True)
            ))

    def forward(self, x):
        x_size = x.size()
        out = [x]
        for f in self.features:
            out.append(F.interpolate(f(x), x_size[-2:], mode='bilinear', align_corners=True))
        return torch.cat(out, 1)

class AddCoords(nn.Module):
    def __init__(self):
        super(AddCoords, self).__init__()

    def forward(self, x):
        batch_size, _, height, width = x.size()
     #   print(x.size())

        # Create coordinate grid
        xx_channel = torch.arange(width).repeat(1, height, 1)
        yy_channel = torch.arange(height).repeat(1, width, 1).transpose(1, 2)

        xx_channel = xx_channel.float() / (width - 1)
        yy_channel = yy_channel.float() / (height - 1)

        xx_channel = xx_channel * 2 - 1
        yy_channel = yy_channel * 2 - 1

        xx_channel = xx_channel.repeat(batch_size, 1, 1, 1).to(x.device)
        yy_channel = yy_channel.repeat(batch_size, 1, 1, 1).to(x.device)

       # xx_channel = xx_channel.unsqueeze(1)
       # yy_channel = yy_channel.unsqueeze(1)
       
       # print(xx_channel.size())

        # Concatenate coordinate channels to input tensor
        coords = torch.stack([xx_channel, yy_channel], dim=1)
        coords = coords.view(batch_size, height, width, -1).permute(0, 3, 1, 2)
        
        return coords
    
class AddCoordGate(nn.Module):
    def __init__(self, reduction, out_channels):
        super(AddCoordGate, self).__init__()
        
        self.coord_encoder = nn.Sequential(
        nn.Conv2d(2, reduction, kernel_size=1, padding=0, bias=True),
        nn.ReLU(inplace=True),
        nn.Conv2d(reduction, out_channels, kernel_size=1, padding=0, bias=True),
        nn.Sigmoid()
        )

    def forward(self, coords):
        
        batch_size, _, height, width = coords.size()

        # Process coordinates through encoding network
        coord_features = self.coord_encoder(coords)
        coord_features = coord_features.view(batch_size, height, width, -1).permute(0, 3, 1, 2)
        
        return coord_features


class ResUnet_VB(nn.Module):
    def __init__(
        self,
        channels,
        dim,
        init_dim = None,
        out_dim = None,
        dim_mults=(1, 2, 4, 8),
        resnet_block_groups = 8,
        use_ppm = True,
        bins_ppm = (1, 2, 3, 6),
        reduction = 16
    ):
        super().__init__()

        # determine dimensions

        self.channels = channels
        self.use_ppm = use_ppm
        self.bins_ppm = bins_ppm
        self.reduction = reduction
        
        self.add_coordgate = AddCoordGate(reduction, out_dim)
        self.cal_coords = AddCoords()
        
        
        init_dim = default(init_dim, dim)

        self.init_conv = nn.Conv2d(self.channels, init_dim, 7, padding = 3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups = resnet_block_groups)

        # layers

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            
            if not is_last:
                self.downs.append(nn.ModuleList([
                    block_klass(dim_in, dim_in),
                    Downsample(dim_in, dim_out),
                    nn.AvgPool2d(kernel_size=2)
                ]))
        
        ### last down ###
        self.block_lastdown = block_klass(dim_in, dim_in)
        self.downsample_lastdown = nn.Conv2d(dim_in, dim_out, 3, padding = 1)

        mid_dim = dims[-1]
        self.mid_block = block_klass(mid_dim, mid_dim)

        if use_ppm:
            self.ppm = nn.Sequential(
                PPM(mid_dim, int(mid_dim/len(self.bins_ppm)), self.bins_ppm),
                block_klass(2*mid_dim, mid_dim)
            )

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            
            if not is_last:
                self.ups.append(nn.ModuleList([
                    block_klass(dim_out + dim_in, dim_out),
                    Upsample(dim_out, dim_in)
                ]))
                
        self.block_lastup = block_klass(dim_out + dim_in, dim_out)
        self.upsample_lastup = nn.Conv2d(dim_out, dim_in, 3, padding = 1)

        self.final_res_block = block_klass(dim * 2, dim)

        default_out_dim = channels
        self.out_dim = default(out_dim, default_out_dim)

        self.output_layer = nn.Conv2d(dim, self.out_dim, 1, bias=True)

    def forward(self, captimgs, *args, **kwargs):
        
        #x, coords = torch.split(captimgs, [1, 2], dim=1)
        x = captimgs
        coords = self.cal_coords(x)
        x = self.init_conv(x)
        
        #### add coordgate
        x = x * self.add_coordgate(coords)
        ####
        
        r = x.clone()

        h = []
        c = []

        for block, downsample, downcoords in self.downs:
            x = block(x)
            h.append(x)
            c.append(coords)
            
            #### add coordgate
            x = x * self.add_coordgate(coords)
            ####
            
            x = downsample(x)
            coords = downcoords(coords)
            
        ######## last down layer ############
        x = self.block_lastdown(x)
        h.append(x)
        c.append(coords)
        x = self.downsample_lastdown(x)
        ##########################################

        x = self.mid_block(x)
        

        if self.use_ppm:
            x = self.ppm(x)


        for block, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim = 1)
            x = block(x)
            
            #### add coordgate
            x = x * self.add_coordgate(c.pop())
            ####
            x = upsample(x)
           # coords = upcoords(coords)
           
        ######## last down layer ############
        x = torch.cat((x, h.pop()), dim = 1)
        x = self.block_lastup(x)
        x = self.upsample_lastup(x)
        ##########################################

        x = torch.cat((x, r), dim = 1)

        x = self.final_res_block(x)
        
        #### add coordgate
        x = x * self.add_coordgate(c.pop())
        ####

        est = self.output_layer(x)

        return est
