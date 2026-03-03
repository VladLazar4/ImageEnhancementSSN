import torch
import torch.nn as nn
import torch.nn.functional as F

class DenoisingNet(nn.Module):
    def __init__(self, n_channels=32):
        super(DenoisingNet, self).__init__()

        self.conv1 = nn.Conv2d(3, n_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(n_channels, n_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(n_channels, n_channels, 3, padding=1)

        self.conv4 = nn.Conv2d(n_channels * 2, n_channels, 3, padding=1)
        self.conv5 = nn.Conv2d(n_channels * 2, 3, 3, padding=1)

        self.relu = nn.ReLU(inplace=True)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d): 
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))

        x4 = self.relu(self.conv4(torch.cat([x3, x2], dim=1)))

        noise_map = self.conv5(torch.cat([x4, x1], dim=1))

        return torch.clamp(x - noise_map, 0, 1)


class DenoiseLoss(nn.Module):
    def __init__(self, mu=0.01, omega_smo=0.25):
        super(DenoiseLoss, self).__init__()
        self.mu = mu
        self.omega_smo = omega_smo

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

        return l_rec + self.omega_smo * l_smooth