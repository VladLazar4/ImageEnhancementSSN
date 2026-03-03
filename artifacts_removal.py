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
        self.enc1 = nn.Sequential(nn.Conv2d(3, n_channels, 3, padding=1), nn.ReLU(inplace=True))
        self.enc2 = nn.Sequential(nn.Conv2d(n_channels, n_channels * 2, 3, padding=1), nn.ReLU(inplace=True))
        self.enc3 = nn.Sequential(nn.Conv2d(n_channels * 2, n_channels * 4, 3, padding=1), nn.ReLU(inplace=True))
        self.enc4 = nn.Sequential(nn.Conv2d(n_channels * 4, n_channels * 8, 3, padding=1), nn.ReLU(inplace=True))

        self.pool = nn.MaxPool2d(2)

        # Bottleneck (bottom block)
        self.bottom = nn.Sequential(
            nn.Conv2d(n_channels * 8, n_channels * 16, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Multi-Head Non-Local Modules (skip attention)
        self.attn4 = MultiHeadNonLocalBlock(n_channels * 8, n_channels * 16, h=n_heads)
        self.attn3 = MultiHeadNonLocalBlock(n_channels * 4, n_channels * 8, h=n_heads)
        self.attn2 = MultiHeadNonLocalBlock(n_channels * 2, n_channels * 4, h=n_heads)
        # self.attn1 = MultiHeadNonLocalBlock(n_channels, n_channels * 2, h=n_heads)

        # Decoder (upsampling x4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dec4 = nn.Sequential(nn.Conv2d(n_channels*16 + n_channels*8, n_channels*8, 3, padding=1), nn.ReLU(inplace=True))
        self.dec3 = nn.Sequential(nn.Conv2d(n_channels*8 + n_channels*4, n_channels*4, 3, padding=1), nn.ReLU(inplace=True))
        self.dec2 = nn.Sequential(nn.Conv2d(n_channels*4 + n_channels*2, n_channels*2, 3, padding=1), nn.ReLU(inplace=True))

        self.dec1 = nn.Sequential(nn.Conv2d(n_channels*2, n_channels, 3, padding=1), nn.ReLU(inplace=True))

        self.final = nn.Conv2d(n_channels, 3, 3, padding=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottom(self.pool(e4))

        # Decoder with MHNL skip attention (as in SSN)
        d4 = self.dec4(torch.cat([self.up(b), self.attn4(e4, b)], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), self.attn3(e3, d4)], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), self.attn2(e2, d3)], dim=1))
        d1 = self.dec1(self.up(d2))

        res = self.final(d1)

        # Global residual learning (artifact correction)
        out = x + res

        return torch.clamp(out, 0, 1)
    
    
class ArtifactsRemovalNetLoss(nn.Module):
    def __init__(self):
        super(ArtifactsRemovalNetLoss, self).__init__()

    def forward(self, Z, X):
        # loss = torch.mean(torch.pow((Z - X), 2))
        loss = torch.mean(torch.abs(Z - X))
        return loss