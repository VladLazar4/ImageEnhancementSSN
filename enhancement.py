import torch
import torch.nn as nn
import torch.nn.functional as F

from multi_head_nonlocal_block import *

class EnhancementNet(nn.Module):
    def __init__(self, n_channels=32, n_heads=2):
        super(EnhancementNet, self).__init__()
        
        self.conv1 = nn.Conv2d(3, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv2 = nn.Conv2d(n_channels, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv3 = nn.Conv2d(n_channels, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv4 = nn.Conv2d(n_channels, n_channels, 3, padding=1, padding_mode='reflect')
        
        self.mhnl1 = MultiHeadNonLocalBlock(n_channels, n_channels, h=n_heads)
        self.mhnl2 = MultiHeadNonLocalBlock(n_channels, n_channels, h=n_heads)
        self.mhnl3 = MultiHeadNonLocalBlock(n_channels, n_channels, h=n_heads)
        
        self.conv5 = nn.Conv2d(n_channels * 2, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv6 = nn.Conv2d(n_channels * 2, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv7 = nn.Conv2d(n_channels * 2, 24, 3, padding=1, padding_mode='reflect')

        self.final_conv = nn.Conv2d(24, 3, 3, padding=1, padding_mode='reflect') # 24 = 3 channels * 8 iterations

        self.relu = nn.ReLU(inplace=True)

        self._initialize_weights()


    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, C):
        x1 = self.relu(self.conv1(C))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        
        att3 = self.mhnl1(x3, x4)
        x5 = self.relu(self.conv5(torch.concat([x4, att3], dim=1)))
        
        att2 = self.mhnl2(x2, x5)
        x6 = self.relu(self.conv6(torch.concat([x5, att2], dim=1)))
        
        att1 = self.mhnl3(x1, x6)
        A = torch.tanh(self.conv7(torch.cat([x6, att1], dim=1)))
        
        E = C
        for i in range(8):
            phi = A[:, i*3:(i+1)*3, :, :]
            E = E + phi * E * (1 - E)

        return torch.clamp(E, 0, 1), A

class SpatialConsistencyLoss(nn.Module):
    def __init__(self, no_pixels=3):
        super(SpatialConsistencyLoss, self).__init__()
        kernel = torch.ones((1, 1, no_pixels, no_pixels))
        self.weight = nn.Parameter(data=kernel, requires_grad=False)

    def forward(self, E, C):
        # A function - extract max value from all 3 channels
        A_E = torch.max(E, dim=1, keepdim=True)[0]
        A_C = torch.max(C, dim=1, keepdim=True)[0]

        def get_neighbor_diffs(img):
            patches = F.unfold(img, kernel_size=3, padding=1)
            central = patches[:, 4:5, :]
            neighbors = torch.cat([patches[:, :4, :], patches[:, 5:, :]], dim=1)
            # return (central > neighbors).float()
            return central - neighbors

        rel_E = get_neighbor_diffs(A_E)
        rel_C = get_neighbor_diffs(A_C)

        loss = torch.mean(torch.abs(rel_E - rel_C))
        return loss
    
class ExposureLoss(nn.Module):
    def __init__(self, patch_size=16, target_exposure=0.6):
        super(ExposureLoss, self).__init__()
        self.patch_size = patch_size
        self.target_exposure = target_exposure

    def forward(self, E):
        # average on patch_size x patch_size regions
        gray = torch.mean(E, dim=1, keepdim=True)
        avg_intensity = F.avg_pool2d(gray, self.patch_size, stride=self.patch_size)
        
        loss = torch.mean(torch.abs(avg_intensity - self.target_exposure))
        
        return loss

class ColorLoss(nn.Module):
    def __init__(self):
        super(ColorLoss, self).__init__()
        
    def forward(self, E):
        r_avg = torch.mean(E[:,0,:,:], dim=[1,2])
        g_avg = torch.mean(E[:,1,:,:], dim=[1,2])
        b_avg = torch.mean(E[:,2,:,:], dim=[1,2])

        loss = torch.mean(
            (r_avg - g_avg)**2 +
            (r_avg - b_avg)**2 +
            (g_avg - b_avg)**2
        )
        
        return loss
    
class IlluminationSmoothnessLoss(nn.Module):
    def __init__(self, tv_weight=20):
        super(IlluminationSmoothnessLoss, self).__init__()
        self.tv_weight = tv_weight

    def forward(self, phi):
        batch_size = phi.size()[0]
        h_x = phi.size()[2]
        w_x = phi.size()[3]
        
        count_h = self._tensor_size(phi[:, :, 1:, :])
        count_v = self._tensor_size(phi[:, :, :, 1:])
        
        v_tv = torch.pow((phi[:, :, 1:, :] - phi[:, :, :h_x-1, :]), 2).sum()
        
        h_tv = torch.pow((phi[:, :, :, 1:] - phi[:, :, :, :w_x-1]), 2).sum()
        
        return self.tv_weight * 2 * (h_tv / count_h + v_tv / count_v) / batch_size

    def _tensor_size(self, t):
        return t.size()[1] * t.size()[2] * t.size()[3]

class EnhancementLoss(nn.Module):
    def __init__(self,
                 patch_size=16,
                 target_exposure=0.6,
                 w_exp=5,
                 w_color=0.5,
                 w_loe=10,
                 w_tv=20,
                 no_pixels=3):
        super().__init__()
        self.w_exp = w_exp
        self.w_color = w_color
        self.w_loe = w_loe
        self.w_tv = w_tv
        
        self.l_loe = SpatialConsistencyLoss(no_pixels=no_pixels)
        self.l_exposure = ExposureLoss(patch_size, target_exposure)
        self.l_color = ColorLoss()
        self.l_tv = IlluminationSmoothnessLoss(tv_weight=w_tv)

    def forward(self, E, C, A):
        l_loe = self.l_loe(E, C)
        loss_exp = self.l_exposure(E)
        loss_color = self.l_color(E)
        
        loss_tv = self.l_tv(A)

        total_loss = (
            self.w_loe * l_loe +
            self.w_exp * loss_exp +
            self.w_color * loss_color +
            self.w_tv * loss_tv
        )
        return total_loss
