import torch.nn as nn
import torch

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=False, norm='batch', residual=True, activation='leakyrelu', transpose=False, reduction=16):
        super(ConvBlock, self).__init__()
        self.dropout = dropout
        self.residual = residual
        self.activation = activation
        self.transpose = transpose

        if self.dropout:
            self.dropout1 = nn.Dropout2d(p=0.05)
            self.dropout2 = nn.Dropout2d(p=0.05)

        self.norm1 = None
        self.norm2 = None
        if norm == 'batch':
            self.norm1 = nn.BatchNorm2d(out_channels)
            self.norm2 = nn.BatchNorm2d(out_channels)
        elif norm == 'instance':
            self.norm1 = nn.InstanceNorm2d(out_channels, affine=True)
            self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
        elif norm == 'mixed':
            self.norm1 = nn.BatchNorm2d(out_channels, affine=True)
            self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)

        if self.transpose:
            self.conv1 = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.conv2 = nn.ConvTranspose2d(out_channels, out_channels, kernel_size=3, padding=1)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if self.activation == 'relu':
            self.actfun1 = nn.ReLU()
            self.actfun2 = nn.ReLU()
        elif self.activation == 'leakyrelu':
            self.actfun1 = nn.LeakyReLU()
            self.actfun2 = nn.LeakyReLU()
        elif self.activation == 'elu':
            self.actfun1 = nn.ELU()
            self.actfun2 = nn.ELU()
        elif self.activation == 'selu':
            self.actfun1 = nn.SELU()
            self.actfun2 = nn.SELU()
        elif self.activation == 'silu':
            self.actfun1 = nn.SiLU()
            self.actfun2 = nn.SiLU()
        elif self.activation == 'none':
            self.actfun1 = nn.Identity()
            self.actfun2 = nn.Identity()
            
        self.coord_encoder = nn.Sequential(
         #   nn.Linear(2, coord_hidden_dim),  # First linear layer
         #   nn.ReLU(inplace=True),                       # Activation function
          #  nn.Linear(coord_hidden_dim, out_channels),  # Second linear layer
           # nn.Conv2d(2, reduction, kernel_size=3, padding=1, bias=True),  #kernel_size=1
            nn.Conv2d(2, reduction, kernel_size=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            #nn.Conv2d(reduction, out_channels, kernel_size=3, padding=1, bias=True),
            nn.Conv2d(reduction, out_channels, kernel_size=1, padding=0, bias=True),
            nn.Sigmoid()                     # Activation function to output values between 0 and 1
        )


    def forward(self, x):

        ox = x

        x = self.conv1(x)

        if self.dropout:
            x = self.dropout1(x)

        if self.norm1:
            x = self.norm1(x)

        x = self.actfun1(x)

        x = self.conv2(x)

        if self.dropout:
            x = self.dropout2(x)

        if self.norm2:
            x = self.norm2(x)

        if self.residual:
            x[:, 0:min(ox.shape[1], x.shape[1]), :, :] += ox[:, 0:min(ox.shape[1], x.shape[1]), :, :]
        
        x = self.actfun2(x)
        
        conv_out = x
        
        ############## Add coords ################
        batch_size, _, height, width = x.size()
        # print(x.size())

        # Create coordinate grid
        xx_channel = torch.arange(width).repeat(1, height, 1)
        yy_channel = torch.arange(height).repeat(1, width, 1).transpose(1, 2)

        xx_channel = xx_channel.float() / (width - 1)
        yy_channel = yy_channel.float() / (height - 1)

        xx_channel = xx_channel * 2 - 1
        yy_channel = yy_channel * 2 - 1

     #   coord_grid = torch.stack([xx_channel, yy_channel], dim=0).to(x.device)
     #   coord_grid = coord_grid.repeat(batch_size, 1, 1, 1)
        xx_channel = xx_channel.repeat(batch_size, 1, 1).to(x.device)
        yy_channel = yy_channel.repeat(batch_size, 1, 1).to(x.device)
        
       # print(xx_channel.size())

       # coord_grid = torch.stack([xx_channel, yy_channel], dim=0)
        coord_grid = torch.stack([xx_channel, yy_channel], dim=1)
    
      #  print(coord_grid.size())
        
      #  coord_grid = coord_grid.permute(0, 2, 3, 1).view(-1, 2)  # Reshape for fully connected network
        
        # Process coordinates through encoding network
        coord_features = self.coord_encoder(coord_grid)
        coord_features = coord_features.view(batch_size, height, width, -1).permute(0, 3, 1, 2)
        
        gated_output = conv_out * coord_features

        # print("shapes: x:%s ox:%s " % (x.shape,ox.shape))

        return gated_output
    
    
class ConvBlock_final(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=False, norm='batch', residual=True, activation='none', transpose=False):
        super(ConvBlock_final, self).__init__()
        self.dropout = dropout
        self.residual = residual
        self.activation = activation
        self.transpose = transpose

        if self.dropout:
            self.dropout1 = nn.Dropout2d(p=0.05)
            self.dropout2 = nn.Dropout2d(p=0.05)

        self.norm1 = None
        self.norm2 = None
        if norm == 'batch':
            self.norm1 = nn.BatchNorm2d(out_channels)
            self.norm2 = nn.BatchNorm2d(out_channels)
        elif norm == 'instance':
            self.norm1 = nn.InstanceNorm2d(out_channels, affine=True)
            self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
        elif norm == 'mixed':
            self.norm1 = nn.BatchNorm2d(out_channels, affine=True)
            self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)

        if self.transpose:
            self.conv1 = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.conv2 = nn.ConvTranspose2d(out_channels, out_channels, kernel_size=3, padding=1)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if self.activation == 'relu':
            self.actfun1 = nn.ReLU()
            self.actfun2 = nn.ReLU()
        elif self.activation == 'leakyrelu':
            self.actfun1 = nn.LeakyReLU()
            self.actfun2 = nn.LeakyReLU()
        elif self.activation == 'elu':
            self.actfun1 = nn.ELU()
            self.actfun2 = nn.ELU()
        elif self.activation == 'selu':
            self.actfun1 = nn.SELU()
            self.actfun2 = nn.SELU()
        elif self.activation == 'silu':
            self.actfun1 = nn.SiLU()
            self.actfun2 = nn.SiLU()
        elif self.activation == 'none':
            self.actfun1 = nn.Identity()
            self.actfun2 = nn.Identity()


    def forward(self, x):
        
        device = x.device
        ox = x

        x = self.conv1(x)

        if self.dropout:
            x = self.dropout1(x)

        if self.norm1:
            x = self.norm1(x)

        x = self.actfun1(x)

        x = self.conv2(x)

        if self.dropout:
            x = self.dropout2(x)

        if self.norm2:
            x = self.norm2(x)

        if self.residual:
            x[:, 0:min(ox.shape[1], x.shape[1]), :, :] += ox[:, 0:min(ox.shape[1], x.shape[1]), :, :]
        
        x = self.actfun2(x)
   
        return x
