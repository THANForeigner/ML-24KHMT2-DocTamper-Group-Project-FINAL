"""Self-contained MVSS-Net architecture matching dong03/MVSS-Net (ICCV 2021 / TPAMI 2022).

Pin reference: https://github.com/dong03/MVSS-Net @ cc2aed77a823723015f95e4a6a3e344f3ddb7ccc.
This implementation respects pretrained_base=False (no unwanted ImageNet downloads during
offline checkpoint loading) while matching upstream state_dict keys and forward math bit-for-bit.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

UPSTREAM_URL = "https://github.com/dong03/MVSS-Net"
UPSTREAM_COMMIT = "cc2aed77a823723015f95e4a6a3e344f3ddb7ccc"


def get_sobel(in_chan: int, out_chan: int) -> tuple[nn.Sequential, nn.Sequential]:
    filter_x = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
    filter_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)

    filter_x = np.repeat(np.repeat(filter_x.reshape((1, 1, 3, 3)), in_chan, axis=1), out_chan, axis=0)
    filter_y = np.repeat(np.repeat(filter_y.reshape((1, 1, 3, 3)), in_chan, axis=1), out_chan, axis=0)

    conv_x = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_x.weight = nn.Parameter(torch.from_numpy(filter_x), requires_grad=False)
    conv_y = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_y.weight = nn.Parameter(torch.from_numpy(filter_y), requires_grad=False)

    sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(out_chan))
    sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(out_chan))
    return sobel_x, sobel_y


def run_sobel(conv_x: nn.Module, conv_y: nn.Module, x: torch.Tensor) -> torch.Tensor:
    g_x = conv_x(x)
    g_y = conv_y(x)
    g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2))
    return torch.sigmoid(g) * x


def rgb2gray(rgb: torch.Tensor) -> torch.Tensor:
    b, g, r = rgb[:, 0, :, :], rgb[:, 1, :, :], rgb[:, 2, :, :]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    return torch.unsqueeze(gray, 1)


class BayarConv2d(nn.Module):
    """Constrained convolution suppressing scene content to expose noise residuals."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.minus1 = torch.ones(self.in_channels, self.out_channels, 1) * -1.0
        self.kernel = nn.Parameter(
            torch.rand(self.in_channels, self.out_channels, kernel_size**2 - 1),
            requires_grad=True,
        )

    def bayarConstraint(self) -> torch.Tensor:
        self.kernel.data = self.kernel.permute(2, 0, 1)
        self.kernel.data = torch.div(self.kernel.data, self.kernel.data.sum(0))
        self.kernel.data = self.kernel.permute(1, 2, 0)
        ctr = self.kernel_size**2 // 2
        real_kernel = torch.cat(
            (self.kernel[:, :, :ctr], self.minus1.to(self.kernel.device), self.kernel[:, :, ctr:]),
            dim=2,
        )
        return real_kernel.reshape((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.bayarConstraint(), stride=self.stride, padding=self.padding)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None, rate: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=rate,
            dilation=rate,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, layers: list[int], num_classes: int = 1000, n_input: int = 3) -> None:
        self.inplanes = 64
        super().__init__()
        self.conv1 = nn.Conv2d(n_input, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_deeplabv3_layer(block, 512, layers[3], rates=[1, 2, 4], stride=1)
        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def _make_deeplabv3_layer(
        self,
        block,
        planes: int,
        blocks: int,
        rates: list[int],
        stride: int = 1,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, rate=rates[i]))
        return nn.Sequential(*layers)


class ResNet50(nn.Module):
    def __init__(self, pretrained: bool = False, n_input: int = 3) -> None:
        super().__init__()
        self.model = ResNet(Bottleneck, [3, 4, 6, 3], n_input=n_input)
        if pretrained:
            import torch.utils.model_zoo as model_zoo

            pretrain_dict = model_zoo.load_url("https://download.pytorch.org/models/resnet50-19c8e357.pth")
            self.model.load_state_dict(pretrain_dict, strict=False)
        self.relu = self.model.relu
        layers_cfg = [4, 5, 6, 7]
        children = list(self.model.children())
        self.blocks = [children[idx] for idx in layers_cfg]

    def base_forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        feature_map: list[torch.Tensor] = []
        x = self.model.maxpool(self.model.relu(self.model.bn1(self.model.conv1(x))))
        for block in self.blocks:
            x = block(x)
            feature_map.append(x)
        out = nn.AvgPool2d(x.shape[2:])(x).view(x.shape[0], -1)
        return feature_map, out


class ERB(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor, relu: bool = True) -> torch.Tensor:
        x = self.conv1(x)
        res = self.conv3(self.bn(self.conv2(x)))
        return self.relu(x + res) if relu else (x + res)


class _PositionAttentionModule(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv_b = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_c = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_d = nn.Conv2d(in_channels, in_channels, 1)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, _, h, w = x.size()
        feat_b = self.conv_b(x).view(bs, -1, h * w).permute(0, 2, 1)
        feat_c = self.conv_c(x).view(bs, -1, h * w)
        attention_s = self.softmax(torch.bmm(feat_b, feat_c))
        feat_d = self.conv_d(x).view(bs, -1, h * w)
        feat_e = torch.bmm(feat_d, attention_s.permute(0, 2, 1)).view(bs, -1, h, w)
        return self.alpha * feat_e + x


class _ChannelAttentionModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, _, h, w = x.size()
        feat_a = x.view(bs, -1, h * w)
        feat_a_t = feat_a.permute(0, 2, 1)
        attention = torch.bmm(feat_a, feat_a_t)
        attention_new = torch.max(attention, dim=-1, keepdim=True)[0].expand_as(attention) - attention
        attention = self.softmax(attention_new)
        feat_e = torch.bmm(attention, feat_a).view(bs, -1, h, w)
        return self.beta * feat_e + x


class _DAHead(nn.Module):
    def __init__(self, in_channels: int, nclass: int, aux: bool = False) -> None:
        super().__init__()
        self.aux = aux
        inter_channels = in_channels // 4
        self.conv_p1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(True),
        )
        self.conv_c1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(True),
        )
        self.pam = _PositionAttentionModule(inter_channels)
        self.cam = _ChannelAttentionModule()
        self.conv_p2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(True),
        )
        self.conv_c2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(True),
        )
        self.out = nn.Sequential(
            nn.Dropout(0.1),
            nn.Conv2d(inter_channels, nclass, 1),
        )
        if aux:
            self.conv_p3 = nn.Sequential(nn.Dropout(0.1), nn.Conv2d(inter_channels, nclass, 1))
            self.conv_c3 = nn.Sequential(nn.Dropout(0.1), nn.Conv2d(inter_channels, nclass, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feat_p = self.conv_p2(self.pam(self.conv_p1(x)))
        feat_c = self.conv_c2(self.cam(self.conv_c1(x)))
        fusion_out = self.out(feat_p + feat_c)
        if self.aux:
            return fusion_out, self.conv_p3(feat_p), self.conv_c3(feat_c)
        return (fusion_out,)


class MVSSNet(ResNet50):
    def __init__(
        self,
        nclass: int = 1,
        aux: bool = False,
        sobel: bool = True,
        constrain: bool = True,
        n_input: int = 3,
        pretrained_base: bool = False,
    ) -> None:
        super().__init__(pretrained=pretrained_base, n_input=n_input)
        self.num_class = nclass
        self.aux = aux
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.upsample_4 = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=True)
        self.sobel = sobel
        self.constrain = constrain

        self.erb_db_1 = ERB(256, self.num_class)
        self.erb_db_2 = ERB(512, self.num_class)
        self.erb_db_3 = ERB(1024, self.num_class)
        self.erb_db_4 = ERB(2048, self.num_class)

        self.erb_trans_1 = ERB(self.num_class, self.num_class)
        self.erb_trans_2 = ERB(self.num_class, self.num_class)
        self.erb_trans_3 = ERB(self.num_class, self.num_class)

        if self.sobel:
            self.sobel_x1, self.sobel_y1 = get_sobel(256, 1)
            self.sobel_x2, self.sobel_y2 = get_sobel(512, 1)
            self.sobel_x3, self.sobel_y3 = get_sobel(1024, 1)
            self.sobel_x4, self.sobel_y4 = get_sobel(2048, 1)

        if self.constrain:
            self.noise_extractor = ResNet50(n_input=3, pretrained=pretrained_base)
            self.constrain_conv = BayarConv2d(in_channels=1, out_channels=3, padding=2)
            self.head = _DAHead(2048 + 2048, self.num_class, aux=aux)
        else:
            self.head = _DAHead(2048, self.num_class, aux=aux)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size = x.size()[2:]
        feature_map, _ = self.base_forward(x.clone())
        c1, c2, c3, c4 = feature_map

        if self.sobel:
            res1 = self.erb_db_1(run_sobel(self.sobel_x1, self.sobel_y1, c1))
            res1 = self.erb_trans_1(res1 + self.upsample(self.erb_db_2(run_sobel(self.sobel_x2, self.sobel_y2, c2))))
            res1 = self.erb_trans_2(res1 + self.upsample_4(self.erb_db_3(run_sobel(self.sobel_x3, self.sobel_y3, c3))))
            res1 = self.erb_trans_3(
                res1 + self.upsample_4(self.erb_db_4(run_sobel(self.sobel_x4, self.sobel_y4, c4))),
                relu=False,
            )
        else:
            res1 = self.erb_db_1(c1)
            res1 = self.erb_trans_1(res1 + self.upsample(self.erb_db_2(c2)))
            res1 = self.erb_trans_2(res1 + self.upsample_4(self.erb_db_3(c3)))
            res1 = self.erb_trans_3(res1 + self.upsample_4(self.erb_db_4(c4)), relu=False)

        if self.constrain:
            gray = rgb2gray(x)
            noise_in = self.constrain_conv(gray)
            constrain_features, _ = self.noise_extractor.base_forward(noise_in)
            c4 = torch.cat([c4, constrain_features[-1]], dim=1)

        head_outs = self.head(c4)
        seg_logits = F.interpolate(head_outs[0], size, mode="bilinear", align_corners=True)
        return res1, seg_logits


def build_mvss_net(
    pretrained_base: bool = False,
    nclass: int = 1,
    sobel: bool = True,
    constrain: bool = True,
    n_input: int = 3,
    aux: bool = False,
) -> MVSSNet:
    return MVSSNet(
        nclass=nclass,
        aux=aux,
        sobel=sobel,
        constrain=constrain,
        n_input=n_input,
        pretrained_base=pretrained_base,
    )
