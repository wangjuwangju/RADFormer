from mmcv.runner import auto_fp16
import torch.nn as nn
import math
from mmdet3d.models.builder import MIDDLE_ENCODERS
import torch
import torch.nn.functional as F
from projects.mmdet3d_plugin.models.utils.positional_encoding import pos2posemb3d
from .self_attention import SelfAttention, PositionEmbeddingLearned
from .cross_attention import CrossAttention



@MIDDLE_ENCODERS.register_module()
class PointPillarsScatter_futr3d12(nn.Module):
    """Point Pillar Scatter + Density Map (point-based)."""

    def __init__(self, in_channels, output_shape):
        super().__init__()
        self.output_shape = output_shape
        self.ny = output_shape[0]
        self.nx = output_shape[1]
        self.in_channels = in_channels

    def forward(self, voxel_features, coors, batch_size=None, num_points_per_voxel=None, return_density=False):
        if batch_size is not None:
            return self.forward_batch(voxel_features, coors, batch_size, num_points_per_voxel, return_density)
        else:
            return self.forward_single(voxel_features, coors, num_points_per_voxel, return_density)

    def forward_single(self, voxel_features, coors, num_points_per_voxel=None, return_density=False):
        canvas = torch.zeros(
            self.in_channels,
            self.nx * self.ny,
            dtype=voxel_features.dtype,
            device=voxel_features.device)
        density_flat = torch.zeros(self.nx * self.ny, device=voxel_features.device)

        indices = (coors[:, 2] * self.nx + coors[:, 3]).long()
        voxels = voxel_features.t()
        canvas[:, indices] = voxels

        if return_density:
            if num_points_per_voxel is not None:
                density_flat.scatter_add_(0, indices, num_points_per_voxel.float())
            else:
                density_flat.scatter_add_(0, indices, torch.ones_like(indices, dtype=torch.float))
            density_map = density_flat.view(1, 1, self.ny, self.nx)
            return canvas.view(1, self.in_channels, self.ny, self.nx), density_map
        else:
            return canvas.view(1, self.in_channels, self.ny, self.nx)

    def forward_batch(self, voxel_features, coors, batch_size, num_points_per_voxel=None, return_density=False):
        batch_canvas, batch_density = [], []

        for batch_itt in range(batch_size):
            canvas = torch.zeros(
                self.in_channels,
                self.nx * self.ny,
                dtype=voxel_features.dtype,
                device=voxel_features.device)
            density_flat = torch.zeros(self.nx * self.ny, device=voxel_features.device)

            batch_mask = coors[:, 0] == batch_itt
            this_coors = coors[batch_mask]
            indices = (this_coors[:, 2] * self.nx + this_coors[:, 3]).long()

            voxels = voxel_features[batch_mask].t()
            canvas[:, indices] = voxels

            if return_density:
                if num_points_per_voxel is not None:
                    this_points = num_points_per_voxel[batch_mask].float()
                    density_flat.scatter_add_(0, indices, this_points)
                else:
                    density_flat.scatter_add_(0, indices, torch.ones_like(indices, dtype=torch.float))

            batch_canvas.append(canvas)
            if return_density:
                batch_density.append(density_flat)

        batch_canvas = torch.stack(batch_canvas, 0).view(batch_size, self.in_channels, self.ny, self.nx)
        if return_density:
            batch_density = torch.stack(batch_density, 0).view(batch_size, 1, self.ny, self.nx)
            return batch_canvas, batch_density
        else:
            return batch_canvas
class DSOP(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=32, max_offset=0.5):
        super().__init__()
        self.max_offset = max_offset
        
        # 深度可分离卷积
        self.depthwise_conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, 
            padding=1, groups=in_channels  # groups=in_channels 实现深度卷积
        )
        self.pointwise_conv1 = nn.Conv2d(in_channels, hidden_channels, 1)
        self.pointwise_conv2 = nn.Conv2d(hidden_channels, 2, 1)
        
        self.activation = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        self.alpha = nn.Parameter(torch.tensor(1.0))
        
        # 初始化
        nn.init.normal_(self.depthwise_conv.weight, mean=0, std=0.01)
        nn.init.constant_(self.depthwise_conv.bias, 0)
        
    def forward(self, density_map):
        # 归一化到 [-1, 1]
        D_min = density_map.amin(dim=(2,3), keepdim=True)
        D_max = density_map.amax(dim=(2,3), keepdim=True)
        density_norm = (density_map - D_min) / (D_max - D_min + 1e-6)  # 0~1
        density_norm = density_norm * 2 - 1  # 变换到 [-1,1]
        # 深度可分离卷积
        x = self.depthwise_conv(density_map)  # [B, 1, H, W]
        x = self.activation(x)
        x = self.pointwise_conv1(x)  # [B, hidden_channels, H, W]
        x = self.activation(x)
        x = self.pointwise_conv2(x)  # [B, 2, H, W]
        offset_map = self.tanh(x) * self.max_offset  # [B, 2, H, W]
        scale = torch.exp(-self.alpha * density_norm)
        offset_map = offset_map * scale
        
        # 重塑为 [B, H*W, 2]
        B, _, H, W = offset_map.shape
        offset = offset_map.view(B, 2, -1).permute(0, 2, 1)  # [B, H*W, 2]
        
        return offset

class DoubleConv(nn.Module):
    """(Conv => BN => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.double_conv(x)

class Down_block(nn.Module):
    """Downscaling guided by density map"""
    def __init__(self, in_channels, out_channels, use_density=True, base_down_factor=2, min_size=4):
        super().__init__()
        self.use_density = use_density
        self.base_down_factor = base_down_factor
        self.min_size = min_size
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, density_map=None):
        B, C, H, W = x.shape
        down_factor = self.base_down_factor

        if self.use_density and density_map is not None:
            d = F.interpolate(density_map, size=(H, W), mode='bilinear', align_corners=False)
            mean_density = d.view(B, -1).mean(dim=1)
            scale = torch.clamp(1.0 + (1.0 - mean_density) * 1.5, min=1.0, max=2.5)
            H_outs, W_outs = [], []
            for i in range(B):
                h_out = int(max(self.min_size, min(H, math.floor(H / (down_factor * float(scale[i].item()))))))
                w_out = int(max(self.min_size, min(W, math.floor(W / (down_factor * float(scale[i].item()))))))
                H_outs.append(h_out)
                W_outs.append(w_out)

            pooled_list = [F.adaptive_avg_pool2d(x[i:i+1], (H_outs[i], W_outs[i])) for i in range(B)]
            target_h, target_w = max(H_outs), max(W_outs)
            resized_list = [F.interpolate(p, size=(target_h, target_w), mode='bilinear', align_corners=False)
                            if p.shape[2]!=target_h or p.shape[3]!=target_w else p
                            for p in pooled_list]
            x_down = torch.cat(resized_list, dim=0)
        else:
            H_out = max(self.min_size, H // down_factor)
            W_out = max(self.min_size, W // down_factor)
            x_down = F.adaptive_avg_pool2d(x, (H_out, W_out))

        return self.conv(x_down)

class Up_block(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

@MIDDLE_ENCODERS.register_module()
class Radar_dense_encoder_tf12(nn.Module):
    """Radar UNet + SelfAttention with density-based learned query offset (DSOP)"""
    def __init__(self, in_channel=64, out_channel=64, bilinear=False, num_encoder_layers=3, max_offset=0.5):
        super().__init__()
        self.in_channels = in_channel
        self.out_classes = out_channel
        self.bilinear = bilinear
        self.num_encoder_layers = num_encoder_layers
        self.max_offset = max_offset
        factor = 2 if bilinear else 1

        # UNet
        self.inc = DoubleConv(in_channel, 64)
        self.down1 = Down_block(64, 128, use_density=True)
        self.down2 = Down_block(128, 256, use_density=True)
        self.down3 = Down_block(256, 512, use_density=True)

        self.up1 = Up_block(512, 256 // factor, bilinear)
        self.up2 = Up_block(256, 128 // factor, bilinear)
        self.up3 = Up_block(128, 64, bilinear)

        self.dropout = nn.Dropout(0.1)

        # SelfAttention layers
        self.encoder = nn.ModuleList([
            SelfAttention(512, 8, 1024, 0.1, "relu", self_posembed=PositionEmbeddingLearned(2, 512))
            for _ in range(num_encoder_layers)
        ])

        # -----------------------------
        # Density → offset DSOP
        # 输入 density 输出 dx, dy
        self.offset_predictor = DSOP(
            in_channels=1, 
            hidden_channels=32, 
            max_offset=max_offset
        )


    def create_2D_grid(self, x_size, y_size):
        meshgrid = [[0, x_size - 1, x_size], [0, y_size - 1, y_size]]
        batch_x, batch_y = torch.meshgrid(
            *[torch.linspace(it[0], it[1], it[2]) for it in meshgrid])
        batch_x = batch_x + 0.5
        batch_y = batch_y + 0.5
        coord_base = torch.cat([batch_x[None], batch_y[None]], dim=0)[None]
        coord_base = coord_base.view(1, 2, -1).permute(0, 2, 1)
        return coord_base

    def forward(self, x, density_map=None):
        x1 = self.inc(x)
        x2 = self.down1(x1, density_map)
        x3 = self.down2(x2, density_map)
        x4 = self.down3(x3, density_map)

        B, C, H, W = x4.shape
        bev_pos = self.create_2D_grid(H, W).to(x4.device).repeat(B, 1, 1)  # (B, H*W, 2)

        # Density-based learned offset
        
        if density_map is not None:
            d = F.interpolate(density_map, size=(H, W), mode='bilinear', align_corners=False)
            offset = self.offset_predictor(d)
            bev_pos = bev_pos + offset  # 偏移后的坐标

        # query features
        query_feat = x4.view(B, C, -1)  # B, C, H*W

        for attn_layer in self.encoder:
            query_feat = attn_layer(query_feat, bev_pos)

        x4 = x4 + self.dropout(query_feat.view(B, C, H, W))

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return x
