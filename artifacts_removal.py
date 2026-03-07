import torch
import torch.nn as nn
import torch.nn.functional as F

from multi_head_nonlocal_block import *


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        # self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        # self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out += identity
        return self.relu(out)


class ArtifactsRemovalNet(nn.Module):

    def __init__(self, n_channels=32, n_heads=2):
        super().__init__()

        # Encoder (downsampling x4)
        self.enc1 = nn.Conv2d(3, n_channels, 3, padding=1)
        
        self.enc2 = nn.Conv2d(n_channels, n_channels * 2, 3, padding=1, padding_mode='reflect')
        self.conv12 = nn.Conv2d(n_channels * 2, n_channels * 2, 3, padding=1, padding_mode='reflect')

        self.enc3 = nn.Conv2d(n_channels * 2, n_channels * 4, 3, padding=1, padding_mode='reflect')
        self.conv13 = nn.Conv2d(n_channels * 4, n_channels * 4, 3, padding=1, padding_mode='reflect')

        self.enc4 = nn.Conv2d(n_channels * 4, n_channels * 8, 3, padding=1, padding_mode='reflect')
        self.conv14 = nn.Conv2d(n_channels * 8, n_channels * 8, 3, padding=1, padding_mode='reflect')

        self.enc5 = nn.Conv2d(n_channels * 8, n_channels * 16, 3, padding=1, padding_mode='reflect')
        self.conv15 = nn.Conv2d(n_channels * 16, n_channels * 16, 3, padding=1, padding_mode='reflect')


        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU(inplace=True)


        self.attn4 = MultiHeadNonLocalBlock(n_channels * 8, n_channels * 16, h=n_heads)
        self.attn3 = MultiHeadNonLocalBlock(n_channels * 4, n_channels * 8, h=n_heads)
        self.attn2 = MultiHeadNonLocalBlock(n_channels * 2, n_channels * 4, h=n_heads)

        
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dec4 = nn.Conv2d(n_channels*16 + n_channels*8, n_channels*8, 3, padding=1, padding_mode='reflect')
        self.conv24 = nn.Conv2d(n_channels*8, n_channels*8, 3, padding=1, padding_mode='reflect')

        self.dec3 = nn.Conv2d(n_channels*8 + n_channels*4, n_channels*4, 3, padding=1, padding_mode='reflect')
        self.conv23 = nn.Conv2d(n_channels*4, n_channels*4, 3, padding=1, padding_mode='reflect')

        self.dec2 = nn.Conv2d(n_channels*4 + n_channels*2, n_channels*2, 3, padding=1, padding_mode='reflect')
        self.conv22 = nn.Conv2d(n_channels*2, n_channels*2, 3, padding=1, padding_mode='reflect')

        self.dec1 = nn.Conv2d(n_channels*2, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv21 = nn.Conv2d(n_channels, n_channels, 3, padding=1, padding_mode='reflect')

        self.final = nn.Conv2d(n_channels, 3, 3, padding=1)

    def forward(self, x):
        x1 = self.relu(self.enc1(x))
        p1 = self.pool(x1)
        
        x2 = self.relu(self.enc2(p1))
        x2 = self.relu(self.conv12(x2))
        p2 = self.pool(x2)
        
        x3 = self.relu(self.enc3(p2))
        x3 = self.relu(self.conv13(x3))
        p3 = self.pool(x3)
        
        x4 = self.relu(self.enc4(p3))
        x4 = self.relu(self.conv14(x4))
        p4 = self.pool(x4)
        
        x5 = self.relu(self.enc5(p4))
        x5 = self.relu(self.conv15(x5))
        
        u4 = self.up(x5)
        att4 = self.attn4(x4, u4)
        d4 = self.relu(self.dec4(torch.cat([u4, att4], dim=1)))
        d4 = self.relu(self.conv24(d4))
        
        u3 = self.up(d4)
        att3 = self.attn3(x3, u3)
        d3 = self.relu(self.dec3(torch.cat([u3, att3], dim=1)))
        d3 = self.relu(self.conv23(d3))
        
        u2 = self.up(d3)
        att2 = self.attn2(x2, u2)
        d2 = self.relu(self.dec2(torch.cat([u2, att2], dim=1)))
        d2 = self.relu(self.conv22(d2))
        
        u1 = self.up(d2)
        d1 = self.relu(self.dec1(u1)) 
        d1 = self.relu(self.conv21(d1))
        
        out = self.final(d1)
        return torch.clamp(out, 0, 1)
    
    
class ArtifactsRemovalNetLoss(nn.Module):
    def __init__(self):
        super(ArtifactsRemovalNetLoss, self).__init__()

    def forward(self, Z, X):
        # loss = torch.mean(torch.pow((Z - X), 2))
        loss = torch.mean(torch.abs(Z - X))
        return loss