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
# [回退 v4.1] 硬掩码 + 3层Conv1d + GSC + ssm_scale + max融合
#
# v4.1 方案:
#   1. 硬掩码 + crop/resize/rotate 管线（保留方向选择性）
#   2. 3层 Conv1d 扫描（k=5→k=3→k=3，感受野=9）
#   3. 可学习残差缩放 ssm_scale(0.3)
#   4. GSC 门控空间卷积（局部增强）
#   5. Max 融合
# ═══════════════════════════════════════════════════════════════════
class HexMambaProcessorV4(nn.Module):

    def __init__(self, square_size=14, ch=1024):
        super().__init__()
        self.orig_h = square_size
        self.orig_w = square_size
        self.square_size = square_size

        # ① 局部特征增强
        self.local_conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            nn.BatchNorm2d(ch),
            nn.GELU()
        )

        # ② [回退 v4.1] 3层 Conv1d 扫描 k=5→k=3→k=3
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
    # 行列独立 Conv1d 扫描
    # ===============================
    def process_scan(self, feat):
        _, C, H, W = feat.shape
        ss = H

        x_rows = feat.permute(0, 2, 1, 3).reshape(ss, C, ss)
        row_out = self.scanner(x_rows)
        row_out = row_out.reshape(1, ss, C, ss).permute(0, 2, 1, 3)

        x_cols = feat.permute(0, 3, 1, 2).reshape(ss, C, ss)
        col_out = self.scanner(x_cols)
        col_out = col_out.reshape(1, ss, C, ss).permute(0, 2, 3, 1)

        combined = torch.cat([row_out, col_out], dim=1)
        out = self.fusion(combined)

        return feat + self.ssm_scale * out

    # ===============================
    # forward
    # ===============================
    def forward(self, x):
        B, C, H, W = x.shape
        angles = [0, 60, 120]
        outputs = []

        for b in range(B):
            img = x[b]
            restored_imgs = []

            for angle in angles:
                # ── 硬掩码 + crop ──
                mask = SixTransform.Mask.create(H, W, angle=angle, device=img.device)
                masked = img * mask.unsqueeze(0)
                cropped = SixTransform.Crop.crop(masked, mask)
                crop_h, crop_w = cropped.shape[-2:]

                # ── resize → square ──
                square = self.resize_tensor(cropped, [self.square_size, self.square_size])

                # ── local_conv + GSC + 扫描 ──
                feat = self.local_conv(square.unsqueeze(0))
                feat = self.gsc(feat)
                colored_square = self.process_scan(feat)
                if colored_square.ndim == 4:
                    colored_square = colored_square.squeeze(0)

                # ── square → rect ──
                compressed = self.resize_tensor(colored_square, [crop_h, crop_w])
                if angle == 0:
                    compressed = compressed.flip(1).flip(2)

                # ── rotate back ──
                rotated_back = self.rotate_tensor(compressed, angle)

                # ── tight crop ──
                valid_mask = rotated_back.sum(0) > 0
                if valid_mask.any():
                    ys, xs = valid_mask.nonzero(as_tuple=True)
                    rmin, rmax = ys.min(), ys.max() + 1
                    cmin, cmax = xs.min(), xs.max() + 1
                    rotated_back = rotated_back[:, rmin:rmax, cmin:cmax]

                restored_imgs.append(rotated_back)

            # ── [回退 v4.1] Max 融合 ──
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

            # ── center pad to original size ──
            H_m, W_m = merged.shape[-2:]
            canvas = torch.zeros(C_ch, self.orig_h, self.orig_w, device=merged.device)
            y0 = (self.orig_h - H_m) // 2
            x0 = (self.orig_w - W_m) // 2
            canvas[:, y0:y0 + H_m, x0:x0 + W_m] = merged

            outputs.append(canvas)

        return torch.stack(outputs, 0)
