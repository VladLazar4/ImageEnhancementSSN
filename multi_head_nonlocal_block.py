import torch
import torch.nn as nn
import torch.nn.functional as F

class PyramidPooling(nn.Module):
    def __init__(self, pool_sizes=[1, 3, 5, 10]):
        super(PyramidPooling, self).__init__()
        self.pool_layers = nn.ModuleList([nn.AdaptiveAvgPool2d(s) for s in pool_sizes])

    def forward(self, x):
        batch_size, channels, _, _ = x.size()
        out = []
        for layer in self.pool_layers:
            pooled = layer(x).view(batch_size, channels, -1)
            out.append(pooled)
        return torch.cat(out, dim=2)

class NLCUnit(nn.Module):
    def forward(self, phi, theta_p, gamma_p):
        energy = torch.bmm(phi, theta_p) 
        attention_map = F.softmax(energy, dim=-1)

        out = torch.bmm(attention_map, gamma_p)
        return out

class MultiHeadNonLocalBlock(nn.Module):
    def __init__(self, in_channels_m, in_channels_n, inter_channels=32, h=2):
        super().__init__()
        self.h = h
        self.inter_channels = inter_channels
        self.head_dim = inter_channels // h

        self.query_conv = nn.Conv2d(in_channels_m, inter_channels, 1)
        self.key_conv = nn.Conv2d(in_channels_n, inter_channels, 1)
        self.value_conv = nn.Conv2d(in_channels_n, inter_channels, 1)

        self.pyramid_pool = PyramidPooling()

        self.reconstruct_conv = nn.Conv2d(inter_channels, in_channels_m, 1)

    def forward(self, Vm, Vn):
        B, _, H, W = Vm.size()
        N = H * W

        phi = self.query_conv(Vm).view(B, self.inter_channels, -1)
        theta = self.key_conv(Vn)
        gamma = self.value_conv(Vn)

        theta_p = self.pyramid_pool(theta)
        gamma_p = self.pyramid_pool(gamma)

        outputs = []

        for i in range(self.h):
            phi_i = phi[:, i*self.head_dim:(i+1)*self.head_dim, :]
            phi_i = phi_i.permute(0, 2, 1)

            theta_i = theta_p[:, i*self.head_dim:(i+1)*self.head_dim, :]
            gamma_i = gamma_p[:, i*self.head_dim:(i+1)*self.head_dim, :].permute(0, 2, 1)

            energy = torch.bmm(phi_i, theta_i)
            attention = F.softmax(energy, dim=-1)

            out_i = torch.bmm(attention, gamma_i)
            outputs.append(out_i)

        out = torch.cat(outputs, dim=-1)
        out = out.permute(0, 2, 1).contiguous()
        out = out.view(B, self.inter_channels, H, W)

        return self.reconstruct_conv(out)
