import torch
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F
class SelfChannelAttention(nn.Module):
    def __init__(
            self,
            dim: int,  # 输入特征的维度
            head_num: int = 8,  # 注意力头的数量
            qkv_bias: bool = False,  # 是否使用qkv的偏置
            attn_drop_ratio: float = 0.,  # 注意力丢弃率
            gate_layer: str = 'sigmoid',  # 门控层的激活函数类型
):
        super(SelfChannelAttention, self).__init__()
        self.dim = dim  # 保存输入特征的维度
        self.head_num = head_num  # 保存注意力头的数量
        self.head_dim = dim // head_num  # 计算每个注意力头的维度
        self.scaler = self.head_dim ** -0.5  # 缩放因子，用于注意力计算

        # 断言输入特征的维度应能被4整除
        assert self.dim % 4 == 0, '输入特征的维度应能被4整除。'

        # 定义组归一化层
        self.norm = nn.GroupNorm(1, dim)
        # 定义查询（Q）卷积层
        self.q = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, bias=qkv_bias, groups=dim)
        # 定义键（K）卷积层
        self.k = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, bias=qkv_bias, groups=dim)
        # 定义值（V）卷积层
        self.v = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, bias=qkv_bias, groups=dim)
        # 定义注意力丢弃层
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        # 根据门控层类型选择激活函数用于通道注意力
        self.ca_gate = nn.Softmax(dim=1) if gate_layer == 'softmax'else nn.Sigmoid()

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        temp = y
        y = y.mean((2, 3), keepdim=True)
        _, _, h_, w_ = y.size()
        y = self.norm(y)

        # 计算查询（Q）
        q = self.q(y)
        # 计算键（K）
        k = self.k(y)
        # 计算值（V）
        v = self.v(y)
        # 调整Q、K、V的形状
        q = rearrange(q, 'b (head_num head_dim) h w -> b head_num head_dim (h w)', head_num=int(self.head_num),
                      head_dim=int(self.head_dim))
        k = rearrange(k, 'b (head_num head_dim) h w -> b head_num head_dim (h w)', head_num=int(self.head_num),
                      head_dim=int(self.head_dim))
        v = rearrange(v, 'b (head_num head_dim) h w -> b head_num head_dim (h w)', head_num=int(self.head_num),
                      head_dim=int(self.head_dim))
        # 计算注意力分数
        attn = q @ k.transpose(-2, -1) * self.scaler
        # 对注意力分数进行归一化并丢弃部分注意力
        attn = self.attn_drop(attn.softmax(dim=-1))
        # 计算注意力加权后的特征
        attn = attn @ v
        # 调整注意力加权后特征的形状
        attn = rearrange(attn, 'b head_num head_dim (h w) -> b (head_num head_dim) h w', h=int(h_), w=int(w_))

        # 在高度和宽度维度上求平均
        attn = attn.mean((2, 3), keepdim=True)
        # 对注意力进行通道注意力门控
        attn = self.ca_gate(attn)
        # 将通道注意力应用到输入特征上
        return (attn+1) * temp


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    # Pad to 'same' shape outputs
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAttention(nn.Module):
    """Coordinate Attention (lightweight) - adapted to avoid invalid AdaptiveAvgPool2d usage.

    This implementation computes average along width and height explicitly.
    """
    def __init__(self, inp, oup, reduction=32):
        super(CoordAttention, self).__init__()
        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        b, c, h, w = x.size()

        # average along width -> (b, c, h, 1)
        x_h = torch.mean(x, dim=3, keepdim=True)
        # average along height -> (b, c, 1, w)
        x_w = torch.mean(x, dim=2, keepdim=True).permute(0, 1, 3, 2)

        # concat -> (b, c, h + w, 1)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h
        return out


class CBR(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        res = x
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out) * res


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_source = x
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x) * x_source


class HFEE(nn.Module):
    def __init__(self, feature_low_channel, feature_high_channel, out_channel, kernel_size=1):
        super(HFEE, self).__init__()
        # attention maps (single-channel) derived from feature maps
        self.conv_block_low = nn.Sequential(
            CBR(feature_low_channel, max(feature_low_channel // 16, 1), kernel_size),
            nn.Conv2d(max(feature_low_channel // 16, 1), 1, 1, padding=0),
            nn.Sigmoid()
        )

        self.conv_block_high = nn.Sequential(
            CBR(feature_high_channel, max(feature_high_channel // 16, 1), kernel_size),
            nn.Conv2d(max(feature_high_channel // 16, 1), 1, 1, padding=0),
            nn.Sigmoid()
        )

        self.conv1 = CBR(feature_low_channel, out_channel, 1)
        self.conv2 = CBR(feature_high_channel, out_channel, 1)
        self.conv3 = CBR(feature_low_channel + feature_high_channel, out_channel, 1)

        self.Up_to_2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.feature_low_sa = SpatialAttention()
        self.feature_high_sa = SpatialAttention()

        self.ca = CoordAttention(out_channel, out_channel)

        self.conv_final = CBR(out_channel * 2, out_channel, 1)
        self.sca=SelfChannelAttention(feature_low_channel)

    def forward(self, x_low, x_high):
        # unpack sizes properly: (b, c, h, w)
        b1, c1, h1, w1 = x_low.size()
        b2, c2, h2, w2 = x_high.size()

        # If spatial sizes don't match, upsample x_high to x_low size
        if (h1, w1) != (h2, w2):
            x_high = F.interpolate(x_high, size=(h1, w1), mode='bilinear', align_corners=True)

        source_low = x_low
        source_high = x_high
        x_low=self.sca(x_low)
        # spatial attention on raw features (channel->spatial)
        x_low = self.feature_low_sa(x_low)
        x_high = self.feature_high_sa(x_high)

        # excitation maps
        x_low_map = self.conv_block_low(x_low)     # (b,1,h,w)
        x_high_map = self.conv_block_high(x_high)  # (b,1,h,w)

        # cross-weight and mix
        x_mix = torch.cat([source_low * x_high_map, source_high * x_low_map], dim=1)
        x_ca = torch.sigmoid(self.ca(self.conv3(x_mix)))

        x_low_att = x_ca * self.conv1((source_low + x_low))
        x_high_att = x_ca * self.conv2((source_high + x_high))

        out = self.conv_final(torch.cat([x_low_att, x_high_att], dim=1))

        return out+source_low


if __name__ == '__main__':
    # quick unit test / usage example
    model = HFEE(feature_low_channel=32, feature_high_channel=32, out_channel=32, kernel_size=1)
    x_low = torch.randn(1, 32, 64, 64)
    x_high = torch.randn(1, 32, 32, 32)  # smaller spatial size
    out = model(x_low, x_high)
    print('HFFE output shape:', out.shape)  # expected (1, out_channel, 64, 64)

