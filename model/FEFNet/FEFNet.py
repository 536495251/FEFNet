from typing import Union, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile
from model.FEFNet.BFFED import BFFED
from model.FEFNet.HFEE import HFEE

class ConvBNReLU(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()

        padding = kernel_size // 2 if dilation == 1 else dilation
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class DownConvBNReLU(ConvBNReLU):

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, flag: bool = True):
        super().__init__(in_ch, out_ch, kernel_size, dilation)
        self.down_flag = flag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.down_flag:
            x = F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)

        return self.relu(self.bn(self.conv(x)))


class UpConvBNReLU(ConvBNReLU):

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, flag: bool = True):
        super().__init__(in_ch, out_ch, kernel_size, dilation)
        self.up_flag = flag

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if self.up_flag:
            x1 = F.interpolate(x1, size=x2.shape[2:], mode='bilinear', align_corners=False)  # 插值上采样
        return self.relu(self.bn(self.conv(torch.cat([x1, x2], dim=1))))


class RSU(nn.Module):
    """ Residual U-block """

    def __init__(self, height: int, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()

        assert height >= 2
        self.conv_in = ConvBNReLU(in_ch, out_ch)  # stem
        encode_list = [DownConvBNReLU(out_ch, mid_ch, flag=False)]
        decode_list = [UpConvBNReLU(mid_ch * 2, mid_ch, flag=False)]
        for i in range(height - 2):
            encode_list.append(DownConvBNReLU(mid_ch, mid_ch))  # 包含height-1个上采样层
            decode_list.append(UpConvBNReLU(mid_ch * 2, mid_ch if i < height - 3 else out_ch))  # 添加height-2个中间下采样层
        encode_list.append(ConvBNReLU(mid_ch, mid_ch, dilation=2))  # 最后一个编码层使用膨胀卷积（dilation=2）增加感受野

        self.encode_modules = nn.ModuleList(encode_list)
        self.decode_modules = nn.ModuleList(decode_list)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.conv_in(x)
        x = x_in
        encode_outputs = []
        for m in self.encode_modules:
            x = m(x)
            encode_outputs.append(x)

        x = encode_outputs.pop()
        for m in self.decode_modules:
            x2 = encode_outputs.pop()
            x = m(x, x2)

        return x + x_in


class RSU4F(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        self.conv_in = ConvBNReLU(in_ch, out_ch)
        # RSU4F使用膨胀卷积而不是下采样来捕获多尺度信息，保持输入分辨率不变
        self.encode_modules = nn.ModuleList([ConvBNReLU(out_ch, mid_ch),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=2),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=4),
                                             ConvBNReLU(mid_ch, mid_ch, dilation=8)])

        self.decode_modules = nn.ModuleList([ConvBNReLU(mid_ch * 2, mid_ch, dilation=4),
                                             ConvBNReLU(mid_ch * 2, mid_ch, dilation=2),
                                             ConvBNReLU(mid_ch * 2, out_ch)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.conv_in(x)

        x = x_in
        encode_outputs = []
        for m in self.encode_modules:
            x = m(x)
            encode_outputs.append(x)

        x = encode_outputs.pop()
        for m in self.decode_modules:
            x2 = encode_outputs.pop()
            x = m(torch.cat([x, x2], dim=1))

        return x + x_in
class Net(nn.Module):
    def __init__(self, cfg: dict, out_ch: int = 1, sb=True):
        super().__init__()
        assert "encode" and "decode" in cfg
        self.encode_num = len(cfg["encode"])
        self.sb = sb
        encode_list = []
        loss_list = []
        side_list = []
        self.hfee_modules = nn.ModuleList()
        for i in range(len(cfg["encode"]) - 1):  # 忽略第一层和最后一层
            curr_out_ch = cfg["encode"][i][3]  # 当前层 out_ch
            next_out_ch = cfg["encode"][i+1][3]  # 下一层 out_ch
            hfee_out_ch = curr_out_ch  # 可以直接用当前层通道
            self.hfee_modules.append(HFEE(curr_out_ch, next_out_ch, hfee_out_ch))

        for c in cfg["encode"]:
            # c: [height, in_ch, mid_ch, out_ch, RSU4F, side]
            assert len(c) >= 6
            encode_list.append(RSU(*c[:4]) if c[4] is False else RSU4F(*c[1:4]))
            if c[5] is True:
                if self.sb:
                    loss_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))
                side_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))
        self.encode_modules = nn.ModuleList(encode_list)

        decode_list = []
        bffed_list = []
        for i, c in enumerate(cfg["decode"]):
            # c: [height, in_ch, mid_ch, out_ch, RSU4F, side]
            assert len(c) >= 6
            decode_list.append(RSU(*c[:4]) if c[4] is False else RSU4F(*c[1:4]))
            bffed_list.append(BFFED(int(c[1] / 2)))

            if c[5] is True:
                if self.sb:
                    loss_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))
                    side_list.append(nn.Conv2d(c[3], 2 ** i, kernel_size=3, padding=1))
                    self.side543 = nn.Conv2d(c[3], 1, kernel_size=3, padding=1)
                    self.side543_cat = nn.Conv2d(3, 1, kernel_size=1)
                else:
                    side_list.append(nn.Conv2d(c[3], out_ch, kernel_size=3, padding=1))

        self.decode_modules = nn.ModuleList(decode_list)
        self.side_modules = nn.ModuleList(side_list)
        if self.sb:
            self.loss_modules = nn.ModuleList(loss_list)
            self.out_conv = nn.Conv2d(32, out_ch, kernel_size=1)
        else:
            self.out_conv = nn.Conv2d(self.encode_num * out_ch, out_ch, kernel_size=1)

        self.bffed_modules = nn.ModuleList(bffed_list)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        _, _, h, w = x.shape

        encode_outputs = []
        for i, m in enumerate(self.encode_modules):
            x = m(x)
            encode_outputs.append(x)
            if i != self.encode_num - 1:
                x = F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)
        # 对中间层应用 HFEE（除最后一层）
        hfee_outputs = []
        for i in range(len(encode_outputs) - 1):
            x_curr_out = encode_outputs[i]
            x_next_out = encode_outputs[i + 1]
            hfee_outputs.append(self.hfee_modules[i](x_curr_out, x_next_out))

        x = encode_outputs.pop()
        decode_outputs = [x]
        for m in zip(self.decode_modules, self.bffed_modules):
            # x2 = encode_outputs.pop()
            x2=hfee_outputs.pop()
            x = F.interpolate(x, size=x2.shape[2:], mode='bilinear', align_corners=False)
            x = m[1](x, x2)
            x = m[0](x)
            decode_outputs.insert(0, x)

        side_outputs = []
        loss_outputs = []

        if self.sb:
            y3 = F.interpolate(self.side543(decode_outputs[2]), size=[512, 512], mode='bilinear', align_corners=False)
            y4 = F.interpolate(self.side543(decode_outputs[1]), size=[512, 512], mode='bilinear', align_corners=False)
            y5 = self.side543(decode_outputs[0])
            y = self.side543_cat(torch.concat([y3, y4, y5], dim=1))
            y = torch.sigmoid(y)
            for i, m in enumerate(zip(self.side_modules, self.loss_modules)):
                x = decode_outputs.pop()
                z = x.clone()
                z = F.interpolate(m[1](z), size=[h, w], mode='bilinear', align_corners=False)
                if i <= 2:
                    x = F.interpolate(m[0](x), size=[h, w], mode='bilinear', align_corners=False)
                    x = x * y
                else:
                    x = F.interpolate(m[0](x), size=[h, w], mode='bilinear', align_corners=False)
                side_outputs.insert(0, x)
                loss_outputs.insert(0, z)
        else:
            for m in self.side_modules:
                x = decode_outputs.pop()
                x = F.interpolate(m(x), size=[h, w], mode='bilinear', align_corners=False)
                side_outputs.insert(0, x)

        x = self.out_conv(torch.concat(side_outputs, dim=1))

        if self.training:
            # do not use torch.sigmoid for amp safe
            if self.sb:
                return [x] + loss_outputs
            else:
                return [x] + side_outputs
        else:
            return self.bn(x)

def FEFNet(out_ch: int = 1):
    cfg = {
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "encode": [[7, 3, 16, 32, False, False],  # En1
                   [6, 32, 16, 32, False, False],  # En2
                   [5, 32, 16, 32, False, False],  # En3
                   [4, 32, 16, 32, False, False],  # En4
                   [4, 32, 16, 32, True, False],  # En5
                   [4, 32, 16, 32, True, True]],  # En6
        # height, in_ch, mid_ch, out_ch, RSU4F, side
        "decode": [[4, 64, 16, 32, True, True],  # De5
                   [4, 64, 16, 32, False, True],  # De4
                   [5, 64, 16, 32, False, True],  # De3
                   [6, 64, 16, 32, False, True],  # De2
                   [7, 64, 16, 32, False, True]]  # De1
    }
    return Net(cfg, out_ch)

if __name__ == '__main__':
    model = FEFNet(out_ch=1)
    # 模式设置
    training_mode = True  # True 训练模式，False 推理模式
    model.train() if training_mode else model.eval()
    # 模拟输入数据
    input_tensor = torch.randn(1, 3, 512, 512)  # Batch=1, RGB图像
    # 推理
    with torch.no_grad():
        output = model(input_tensor)
    flops, params = profile(model, (input_tensor,))
    # 输出信息
    if training_mode:
        print(f"Training Mode Output (List of {len(output)} tensors):")
        print("-" * 50)
        print('FLOPs = ' + str(flops / 1000 ** 3) + ' G')
        print('Params = ' + str(params / 1000 ** 2) + ' M')
        for i, out in enumerate(output):
            print(f"  Output[{i}] shape: {out.shape}")
    else:  print(f"Inference Mode Output shape: {output.shape}")