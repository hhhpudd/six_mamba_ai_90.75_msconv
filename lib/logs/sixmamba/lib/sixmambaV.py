# sixmambaV.py — HexMambaProcessorV4

import torch
import torch.nn as nn
import torch.nn.functional as F
from .sixtransform import SixTransform


class GatedSpatialConv(nn.Module):
    """选择性增强局部空间特征"""

    def __init__(self, ch):
        super().__init__()
        self.spatial_conv = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.gate_conv = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.norm = nn.BatchNorm2d(ch)

    def forward(self, x):
        spatial = self.spatial_conv(x)
        gate = torch.sigmoid(self.gate_conv(x))
        return x + self.norm(spatial * gate)


# ═══════════════════════════════════════════════════════════════════
# [Modified] v4.1 + MSConv: 硬掩码 + 3层Conv1d + GSC + MSConv + ssm_scale + max融合
#
# v4.1 方案:
#   1. 硬掩码 + crop/resize/rotate 管线（保留方向选择性）
#   2. 3层 Conv1d 扫描（k=5→k=3→k=3，感受野=9）
#   3. 可学习残差缩放 ssm_scale(0.3)
#   4. GSC 门控空间卷积（局部增强）
#   5. [Modified] MSConv 多尺度卷积（1×1 + 3×3 DW + 空洞3×3 DW）
#   6. Max 融合
#   7. [Modified] Batch 化重构：角度内所有 sample 拼成 batch 处理
#      旧: for b in range(B): conv → B×3 次串行
#      新: for angle: stack([B, C, ss, ss]) → conv → 1 次 batch
#      卷积调用次数: 48 → 3，预期加速 ~3×
# ═══════════════════════════════════════════════════════════════════
class HexMambaProcessorV4(nn.Module):

    def __init__(self, square_size=14, ch=1024):
        super().__init__()
        self.orig_h = square_size
        self.orig_w = square_size
        self.square_size = square_size

        # ① 局部特征增强（DW Conv）
        self.local_conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            nn.BatchNorm2d(ch),
            nn.GELU()
        )

        # ② 3层 Conv1d 扫描 k=5→k=3→k=3
        self.scanner = nn.Sequential(
            nn.Conv1d(ch, ch * 2, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(ch * 2, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(ch, ch, 3, padding=1),
        )

        # ③ 行+列结果融合
        self.fusion = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1),
            nn.BatchNorm2d(ch),
            nn.GELU()
        )

        # ④ 可学习残差缩放（初值0.3）
        self.ssm_scale = nn.Parameter(torch.ones(1, ch, 1, 1) * 0.3)

        # ⑤ GSC 门控空间卷积
        self.gsc = GatedSpatialConv(ch)

        # ═══════════════════════════════════════════════════════════════════
        # [Modified] ⑥ MSConv 多尺度卷积（空洞 3×3 替代 5×5 DW）
        #
        # 并行分支:
        #   1×1 Conv（非DW）        → 逐点特征变换
        #   3×3 DW Conv             → 局部纹理
        #   3×3 DW Conv(dilation=2) → 等效感受野 5×5，参数量减少 64%
        # ═══════════════════════════════════════════════════════════════════
        self.msconv_1x1 = nn.Conv2d(ch, ch, 1)
        self.msconv_3x3 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.msconv_dil = nn.Conv2d(ch, ch, 3, padding=2, dilation=2, groups=ch)  # RF=5
        self.msconv_fuse = nn.Sequential(
            nn.Conv2d(ch * 3, ch, 1),
            nn.BatchNorm2d(ch),
            nn.GELU()
        )
        # ═══════════════════════════════════════════════════════════════════

    # ===============================
    # resize tensor
    # ===============================
    @staticmethod
    def resize_tensor(x, size):
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x_resized = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
        return x_resized.squeeze(0)

    # ===============================
    # rotate tensor
    # ===============================
    @staticmethod
    def rotate_tensor(x, angle_deg):
        import math
        C, H, W = x.shape
        theta = torch.tensor([
            [math.cos(math.radians(angle_deg)), -math.sin(math.radians(angle_deg)), 0.0],
            [math.sin(math.radians(angle_deg)),  math.cos(math.radians(angle_deg)), 0.0]
        ], dtype=torch.float32, device=x.device).unsqueeze(0)

        x_batch = x.unsqueeze(0)
        grid = F.affine_grid(theta, x_batch.size(), align_corners=False)
        rotated = F.grid_sample(x_batch, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        return rotated.squeeze(0)

    # ===============================
    # ═══ [Modified] 行列独立 Conv1d 扫描（支持 batch 输入）═══
    # 原: 仅支持 [1, C, H, W]
    # 新: 支持 [B, C, H, W]，B 个 sample 的对应行同时扫描
    # ===============================
    def process_scan(self, feat):
        """
        feat: [B, C, H, W]  (B>=1)
        return: [B, C, H, W]
        """
        B, C, H, W = feat.shape
        ss = H

        # 行扫描：每行视为独立序列，所有 sample 的行拼在一起
        # [B, C, H, W] → [B, H, C, W] → [B*H, C, W]
        x_rows = feat.permute(0, 2, 1, 3).reshape(B * ss, C, ss)
        row_out = self.scanner(x_rows)                          # [B*H, C, W]
        row_out = row_out.reshape(B, ss, C, ss).permute(0, 2, 1, 3)  # [B, C, H, W]

        # 列扫描
        x_cols = feat.permute(0, 3, 1, 2).reshape(B * ss, C, ss)
        col_out = self.scanner(x_cols)                          # [B*W, C, H]
        col_out = col_out.reshape(B, ss, C, ss).permute(0, 2, 3, 1)  # [B, C, H, W]

        # 融合
        combined = torch.cat([row_out, col_out], dim=1)
        out = self.fusion(combined)

        return feat + self.ssm_scale * out

    # ===============================
    # ═══ [Modified] forward — batch 化重构 ═══
    #
    # 旧:
    #   for b in range(B):
    #     for angle in angles:
    #       crop → resize → conv(1,C,ss,ss)  ← 每次 [1, C, ss, ss]
    #       卷积调用 = B × 3 次
    #
    # 新:
    #   for angle in angles:
    #     crop×B + resize×B → stack → conv(B,C,ss,ss)  ← 一次 [B, C, ss, ss]
    #     卷积调用 = 3 次
    #
    # 效果: local_conv/GSC/MSConv/scanner 调用次数: 48 → 3
    # ===============================
    def forward(self, x):
        B, C, H, W = x.shape
        angles = [0, 60, 120]
        outputs = []

        # ─── Phase 1: 对每个角度，收集所有 sample 的 square → batch conv ───
        # 存储每个角度的 batch 处理结果 + 对应的 crop 尺寸
        angle_results = []  # [(colored_batch [B, C, ss, ss], crop_sizes [[(h,w)]*B]), ...]

        for angle in angles:
            mask = SixTransform.Mask.create(H, W, angle=angle, device=x.device)
            squares = []
            crop_sizes = []

            for b in range(B):
                img = x[b]
                masked = img * mask.unsqueeze(0)
                cropped = SixTransform.Crop.crop(masked, mask)
                crop_sizes.append(cropped.shape[-2:])           # 记录裁剪尺寸
                square = self.resize_tensor(cropped, [self.square_size, self.square_size])
                squares.append(square.unsqueeze(0))              # [1, C, ss, ss]

            # 拼成 batch → [B, C, ss, ss]
            squares_batch = torch.cat(squares, dim=0)

            # batch 卷积（1 次代替 B 次）
            feat = self.local_conv(squares_batch)
            feat = self.gsc(feat)

            # MSConv（batch）
            ms_1 = self.msconv_1x1(feat)
            ms_3 = self.msconv_3x3(feat)
            ms_d = self.msconv_dil(feat)
            ms_out = self.msconv_fuse(torch.cat([ms_1, ms_3, ms_d], dim=1))
            feat = feat + ms_out

            # 扫描（batch）
            colored_batch = self.process_scan(feat)              # [B, C, ss, ss]

            angle_results.append((colored_batch, crop_sizes, mask))

        # ─── Phase 2: 逐 sample 几何逆变换 + 角度融合 ───
        for b in range(B):
            restored_imgs = []

            for ai, angle in enumerate(angles):
                colored_batch, crop_sizes, _ = angle_results[ai]
                colored = colored_batch[b]                       # [C, ss, ss]
                crop_h, crop_w = crop_sizes[b]

                # square → rect
                compressed = self.resize_tensor(colored.unsqueeze(0), [crop_h, crop_w])
                if angle == 0:
                    compressed = compressed.flip(1).flip(2)

                # rotate back
                rotated_back = self.rotate_tensor(compressed, angle)

                # tight crop
                valid_mask = rotated_back.sum(0) > 0
                if valid_mask.any():
                    ys, xs = valid_mask.nonzero(as_tuple=True)
                    rmin, rmax = ys.min(), ys.max() + 1
                    cmin, cmax = xs.min(), xs.max() + 1
                    rotated_back = rotated_back[:, rmin:rmax, cmin:cmax]

                restored_imgs.append(rotated_back)

            # ── Max 融合 ──
            max_h = max(im.shape[1] for im in restored_imgs)
            max_w = max(im.shape[2] for im in restored_imgs)
            C_ch = restored_imgs[0].shape[0]
            merged_imgs = []
            for im in restored_imgs:
                canvas = torch.zeros(C_ch, max_h, max_w, device=im.device)
                y0 = (max_h - im.shape[1]) // 2
                x0 = (max_w - im.shape[2]) // 2
                canvas[:, y0:y0 + im.shape[1], x0:x0 + im.shape[2]] = im
                merged_imgs.append(canvas)
            merged = torch.stack(merged_imgs, 0).max(0)[0]

            # ── center pad ──
            H_m, W_m = merged.shape[-2:]
            canvas = torch.zeros(C_ch, self.orig_h, self.orig_w, device=merged.device)
            y0 = (self.orig_h - H_m) // 2
            x0 = (self.orig_w - W_m) // 2
            canvas[:, y0:y0 + H_m, x0:x0 + W_m] = merged

            outputs.append(canvas)

        return torch.stack(outputs, 0)
