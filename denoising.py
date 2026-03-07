import torch
import torch.nn as nn
import torch.nn.functional as F

class DenoisingNet(nn.Module):
    def __init__(self, n_channels=32):
        super(DenoisingNet, self).__init__()

        self.conv1 = nn.Conv2d(3, n_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(n_channels, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv3 = nn.Conv2d(n_channels, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv4 = nn.Conv2d(n_channels, n_channels, 3, padding=1, padding_mode='reflect')
        self.conv5 = nn.Conv2d(n_channels, n_channels, 3, padding=1, padding_mode='reflect')

        self.final_conv = nn.Conv2d(n_channels + 3, 3, 3, padding=1, padding_mode='reflect')

        self.relu = nn.ReLU(inplace=True)

        self._initialize_weights()

    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, nn.Conv2d): 
    #             nn.init.normal_(m.weight, mean=0.0, std=0.02)
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        x5 = self.relu(self.conv5(x4))

        x_final = self.final_conv(torch.concat([x,x5], dim=1))

        # print(f"Forward x5 min={x5.min()}, max={x5.max()}, mean={x5.mean()}, std={x5.std()}")

        # x5 - noise map
        c = x_final

        under_zero_ratio = (c < 0).float().mean()
        # print(f"Pixels < 0: {under_zero_ratio.item() * 100:.2f}%")

        return torch.clamp(c, 0, 1)


class DenoiseLoss(nn.Module):
    def __init__(self, mu=0.01, w_smo=0.25):
        super(DenoiseLoss, self).__init__()
        self.mu = mu
        self.w_smo = w_smo

    def gradient(self, x):
        h_grad = x[:, :, :, :-1] - x[:, :, :, 1:]
        v_grad = x[:, :, :-1, :] - x[:, :, 1:, :]
        return h_grad, v_grad

    def forward(self, C, X):
        l_rec = F.l1_loss(C, X)

        grad_C_h, grad_C_v = self.gradient(C)
        grad_X_h, grad_X_v = self.gradient(X)

        target_grad_h = torch.where(torch.abs(grad_X_h) < self.mu, torch.zeros_like(grad_X_h), grad_X_h)
        target_grad_v = torch.where(torch.abs(grad_X_v) < self.mu, torch.zeros_like(grad_X_v), grad_X_v)

        l_smooth = F.l1_loss(grad_C_h, target_grad_h) + F.l1_loss(grad_C_v, target_grad_v)

        keep_ratio_h = (torch.abs(grad_X_h) >= self.mu).float().mean()
        # print(f"Gradients kept: {keep_ratio_h.item() * 100:.2f}%")

        # noise_map = X - C

        # noise_color_loss = torch.mean((noise_map[:,0,:,:] - noise_map[:,1,:,:])**2 + (noise_map[:,1,:,:] - noise_map[:,2,:,:])**2)

        return l_rec + self.w_smo * l_smooth, l_rec, l_smooth