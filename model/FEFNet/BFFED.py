import torch
import torch.nn as nn
import torch.nn.functional as F
from math import ceil, log
class ACAL(nn.Module):
    def __init__(self, channel, n=2, b=2):
        super(ACAL, self).__init__()
        # kernel_size = int(abs((log(channel, 2) + 1) / 2))
        # self.kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        self.kernel_size = 3
        # self.layer_size = 1 + (log(channel, 2) - b) / (2 * n)
        # self.layer_size = ceil(self.layer_size)
        self.layer_size = 2
        self.conv = nn.Conv1d(1, 1, kernel_size=self.kernel_size,
                              padding=int(self.kernel_size / 2), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h = self.conv(x.squeeze(-1).transpose(-1, -2))
        for _ in range(self.layer_size):
            h = self.conv(h)
        h = h.transpose(-1, -2).unsqueeze(-1)
        h = self.sigmoid(h)
        return x + h

class ChannelAttention(nn.Module):
    """通道注意力分支"""
    def __init__(self, in_channel, stride=1, ratio=4):
        super(ChannelAttention, self).__init__()
        inter_channel = in_channel // 2
        self.conv_1 = nn.Sequential(
            nn.Conv2d(in_channel, inter_channel, 1, stride, 0, bias=False),
            nn.BatchNorm2d(inter_channel),
            nn.ReLU(True),
            nn.Conv2d(inter_channel, 1, 1, stride, 0, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(True)
        )
        self.conv_2 = nn.Sequential(
            nn.Conv2d(in_channel, inter_channel, 1, stride, 0, bias=False),
            nn.BatchNorm2d(inter_channel),
            nn.ReLU(True),
            nn.Conv2d(inter_channel, inter_channel, 1, stride, 0, bias=False),
            nn.BatchNorm2d(inter_channel),
            nn.ReLU(True)
        )
        self.conv_up = nn.Sequential(
            nn.Conv2d(inter_channel, inter_channel // ratio, kernel_size=1),
            nn.LayerNorm([inter_channel // ratio, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channel // ratio, in_channel, kernel_size=1),
            nn.LayerNorm([in_channel, 1, 1]),
        )
        self.ACAL = ACAL(inter_channel)
        self.softmax = nn.Softmax(dim=2)
        self.sigmoid = nn.Sigmoid()
    def forward(self, E, D):
        D_ = self.conv_2(D)
        B, C, H, W = D_.size()
        D_ = D_.view(B, C, H * W)
        E = self.conv_1(E).view(B, 1, H * W)
        E = self.softmax(E)
        context = torch.matmul(D_, E.transpose(1, 2)).unsqueeze(-1)  # [B, IC, 1, 1]
        context = self.conv_up(self.ACAL(context))  # [B, C, 1, 1]
        out = D * self.sigmoid(context)
        return out
class SpatialAttention(nn.Module):
    """空间注意力分支"""
    def __init__(self, in_channel, stride=1,ratio=4):
        super(SpatialAttention, self).__init__()
        inter_channel = in_channel // 2
        self.inter_channel=inter_channel
        self.conv_3 = nn.Sequential(
            nn.Conv2d(in_channel, inter_channel, 1, stride, 0, bias=False),
            nn.BatchNorm2d(inter_channel),
            nn.ReLU(True),
            #nn.Conv2d(inter_channel, inter_channel, 1, stride, 0, bias=False),
            nn.Conv2d(inter_channel, 1, 1, stride, 0, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(True)
        )
        self.conv_3_ = nn.Sequential(
            nn.Conv2d(in_channel, inter_channel, kernel_size=1, stride=stride, padding=0, bias=False),
            nn.BatchNorm2d(self.inter_channel),
            nn.ReLU(True),
            nn.Conv2d(inter_channel, inter_channel, kernel_size=1, stride=stride, padding=0, bias=False),
            nn.BatchNorm2d(inter_channel),
            nn.ReLU(True)
        )
        self.conv_4 = nn.Sequential(
            nn.Conv2d(in_channel, inter_channel, 1, stride, 0, bias=False),
            nn.BatchNorm2d(inter_channel),
            nn.ReLU(True),
            nn.Conv2d(inter_channel, inter_channel, 1, stride, 0, bias=False),
            nn.BatchNorm2d(inter_channel),
            nn.ReLU(True)
        )
        self.conv_up = nn.Sequential(
            nn.Conv2d(inter_channel, inter_channel // ratio, kernel_size=1),
            nn.BatchNorm2d(inter_channel // ratio),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channel // ratio, in_channel, kernel_size=1),
        )

        self.softmax = nn.Softmax(dim=2)
        self.sigmoid = nn.Sigmoid()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.ACAL= ACAL(inter_channel)

    def forward(self, E, D):
        E_ = self.conv_3_(E)  # [N, IC, H, W]
        batch, channel, height, width = E_.size()
        E_ = self.ACAL(self.avg_pool(E_))  # [N, IC, 1, 1]
        batch, channel, avg_e_h, avg_e_w = E_.size()
        E_ = E_.view(batch, channel, avg_e_h * avg_e_w).permute(0, 2, 1)  # [N, 1, IC]
        E_ = self.softmax(E_)
        D = self.conv_4(D).view(batch, self.inter_channel, height * width)  # [N, IC, H*W]
        context = torch.matmul(E_, D).view(batch, 1, height, width)  # [N, 1, H, W]
        context = F.layer_norm(context, normalized_shape=(1, context.shape[-2], context.shape[-1]))
        out = E * self.sigmoid(context)  # [N, 1, H, W]
        return out
class BFFED(nn.Module):
    """融合 ChannelAttention 和 SpatialAttention """
    def __init__(self, in_channel, stride=1):
        super(BFFED, self).__init__()
        self.channel_att = ChannelAttention(in_channel, stride)
        self.spatial_att = SpatialAttention(in_channel, stride)
        self.out = nn.Sequential(
            nn.Conv2d(in_channel, in_channel * 2, 3, 1, 1),
            nn.BatchNorm2d(in_channel * 2),
            nn.ReLU(True)
        )

    def forward(self, E, D):
        chn = self.channel_att(E, D)
        spa = self.spatial_att(E, D)
        out = self.out(chn + spa)
        return out