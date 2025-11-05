__all__ = ["PUNet"]

import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import torch.nn.functional as F


class DepthwiseConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding,
                                   dilation=dilation, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class NonLocalBlock(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        inter_ch = in_ch // 2
        self.q = nn.Conv2d(in_ch, inter_ch, 1)
        self.k = nn.Conv2d(in_ch, inter_ch, 1)
        self.v = nn.Conv2d(in_ch, in_ch, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.size()
        q = self.q(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.k(x).view(B, -1, H * W)
        v = self.v(x).view(B, -1, H * W)

        attn = self.softmax(torch.bmm(q, k))
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return out + x



class PositionalEncoding2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        if channels % 4 != 0:
            raise ValueError("Channels should be divisible by 4")
        self.channels = channels

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        pe = torch.zeros(B, C, H, W, device=device)
        div_term = torch.exp(torch.arange(0, C // 4, device=device).float() * -(math.log(10000.0) / (C // 4)))

        pos_w = torch.arange(W, device=device).float().unsqueeze(1)
        pos_h = torch.arange(H, device=device).float().unsqueeze(1)

        pe[:, 0::4, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(2).expand(-1, H, -1)
        pe[:, 1::4, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(2).expand(-1, H, -1)
        pe[:, 2::4, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).permute(0, 2, 1).expand(-1, -1, W)
        pe[:, 3::4, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).permute(0, 2, 1).expand(-1, -1, W)

        return x + pe


class CompositeAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 4, ch, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=7, padding=3, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_attn(x)
        x = x * ca
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        sa = self.spatial_attn(torch.cat([avg_out, max_out], dim=1))
        return x * sa


class AttentionModule(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.posenc = PositionalEncoding2D(in_ch)
        self.selfattn = NonLocalBlock(in_ch)
        self.spatial = CompositeAttention(in_ch)
        self.fuse = nn.Conv2d(in_ch * 2, in_ch, kernel_size=1)

    def forward(self, x):
        pos_encoded = self.posenc(x)
        self_attn = self.selfattn(pos_encoded)
        spatial_attn = self.spatial(x)
        combined = torch.cat([self_attn, spatial_attn], dim=1)
        #return self.fuse(combined)
        return self_attn



class ResidualPULB(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.branch1 = nn.Sequential(DepthwiseConv(in_ch, out_ch, padding=1, dilation=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.branch2 = nn.Sequential(DepthwiseConv(in_ch, out_ch, padding=2, dilation=2), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.branch3 = nn.Sequential(DepthwiseConv(in_ch, out_ch, padding=3, dilation=3), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.branch4 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.branch5 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1), nn.ReLU(inplace=True))


        self.fusion = nn.Conv2d(out_ch * 5, out_ch, 1)
        # self.fusion = nn.Sequential(nn.Conv2d(out_ch * 5, out_ch, 1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        b5 = self.branch5(x).expand_as(b1)

        # b5 = F.interpolate(b5, size=b1.shape[2:], mode='bilinear')

        out = torch.cat([b1, b2, b3, b4, b5], dim=1)
        out = self.fusion(out)
        return out + self.residual(x)



class DownSample(nn.Module):
    def __init__(self, ch): super().__init__(); self.layer = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
    def forward(self, x): return self.layer(x)


class UpSample(nn.Module):
    def __init__(self, ch): super().__init__(); self.layer = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(ch, ch, 3, padding=1))
    def forward(self, x): return self.layer(x)



class PUNet(nn.Module):
    def __init__(self, num_channels=1):
        super().__init__()
        self.init = nn.Sequential(nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(inplace=True))

        self.enc1 = ResidualPULB(64, 64)
        self.down1 = DownSample(64)
        self.enc2 = ResidualPULB(64, 64)
        self.down2 = DownSample(64)
        self.enc3 = ResidualPULB(64, 64)

        self.attn_module = AttentionModule(64)
        self.bottleneck = ResidualPULB(64, 64)

        self.up2 = UpSample(64)
        self.skip2 = nn.Conv2d(64, 64, 1)
        self.dec2 = ResidualPULB(64, 64)

        self.up1 = UpSample(64)
        self.skip1 = nn.Conv2d(64, 64, 1)
        self.dec1 = ResidualPULB(64, 64)

        self.attn = CompositeAttention(64)
        self.outc = nn.Conv2d(64, num_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x0 = self.init(x)
        e1 = self.enc1(x0)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))

        b = self.attn_module(e3)
        b = self.bottleneck(b)

        d2 = self.dec2(self.up2(b) + self.skip2(e2))
        d1 = self.dec1(self.up1(d2) + self.skip1(e1))

        out = self.attn(d1)
        return self.outc(out)



if __name__ == "__main__":
    from torchinfo import summary
    model = PUNet(num_channels=1).cuda()
    summary(model, (1, 1, 180, 180), device='cuda')
    print(f"Total trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")