import torch
import torch.nn as nn
import torch.nn.functional as F

class HardGELU(nn.Module):
    """用于解码器的分段多项式激活函数。"""

    def forward(self, x):
        left_mask = (x < -1.5)
        right_mask = (x > 1.5)
        middle_mask = ~(left_mask | right_mask)

        out = torch.zeros_like(x)
        out[left_mask] = 0.0
        out[right_mask] = x[right_mask]
        out[middle_mask] = x[middle_mask] / 3.0 * (x[middle_mask] + 1.5)
        return out


def tri(x, offset=0.5):
    """三角波基底计算函数"""
    return 2.0 * torch.abs((x - offset) % 2.0 - 1.0) - 1.0


class TriangularPositionalEncoding(nn.Module):
    """按 U、V 分别计算多个频率和相位的三角波。"""
    def __init__(self, num_frequencies=4):
        super().__init__()
        self.num_frequencies = num_frequencies

        # 每个轴都跳过第一频率的第二个相位。
        self.out_dim = 2 * (2 * num_frequencies - 1)

    def forward(self, uv):
        # uv: [B, 2] ，数值范围在 [0, 1]
        encodings = []

        for axis in range(2): # 遍历 U 和 V 轴
            coord = uv[:, axis:axis+1] * 8.0 # 缩放到基频尺度
            for octave in range(self.num_frequencies):
                div = 2.0 ** octave
                for offset in (0.0, 0.5):
                    if octave == 0 and offset == 0.5:
                        continue # 跳过第一倍频的第二个偏移
                    enc = tri(coord / div, offset=offset)
                    encodings.append(enc)

        return torch.cat(encodings, dim=-1) # [B, out_dim]


class QuantizedMultiLevelNeuralTextureModel(nn.Module):
    def __init__(self, feature_dim=4, hidden_dim=64, out_channels=3, bits=8):
        super().__init__()
        self.feature_dim = feature_dim
        self.bits = bits

        self.N_k = 2 ** bits
        self.Q_k = 1.0 / self.N_k
        self.min_val = - ((self.N_k - 1) / 2.0) * self.Q_k
        self.max_val = (self.N_k / 2.0) * self.Q_k

        self.is_hard_quantized = False

        self.level_configs = [
            (256, 128),  # Level 0
            (64, 32),    # Level 1
            (16, 8),     # Level 2
            (4, 2)       # Level 3
        ]

        self.g0_grids = nn.ParameterList()
        self.g1_grids = nn.ParameterList()

        for g0_res, g1_res in self.level_configs:
            g0 = nn.Parameter(torch.FloatTensor(1, feature_dim, g0_res, g0_res).uniform_(self.min_val, self.max_val))
            g1 = nn.Parameter(torch.FloatTensor(1, feature_dim, g1_res, g1_res).uniform_(self.min_val, self.max_val))
            self.g0_grids.append(g0)
            self.g1_grids.append(g1)

        self.pos_encoder = TriangularPositionalEncoding(num_frequencies=4)
        # G0 四个采样点、G1 一个插值向量、UV 编码和 LOD。
        input_dim = 5 * feature_dim + self.pos_encoder.out_dim + 1
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  # 自动匹配 35 -> 64
            HardGELU(),
            nn.Linear(hidden_dim, hidden_dim),
            HardGELU(),
            nn.Linear(hidden_dim, out_channels),
            nn.Sigmoid()
        )

    def clamp_grids_(self):
        """将优化后的网格参数限制在量化区间内。"""
        with torch.no_grad():
            for g0, g1 in zip(self.g0_grids, self.g1_grids):
                g0.clamp_(self.min_val, self.max_val)
                g1.clamp_(self.min_val, self.max_val)

    @torch.no_grad()
    def quantize_grid_and_freeze(self):
        """将参数映射到各自量化区间的中心，再冻结网格。"""
        bin_edges = torch.linspace(self.min_val, self.max_val, steps=self.N_k + 1, device=self.g0_grids[0].device)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

        for g0, g1 in zip(self.g0_grids, self.g1_grids):
            # G0 量化与锁定
            idx_g0 = torch.bucketize(g0.data, bin_edges, right=True) - 1
            idx_g0.clamp_(0, self.N_k - 1)
            g0.data = bin_centers[idx_g0]
            g0.requires_grad_(False)

            # G1 量化与锁定
            idx_g1 = torch.bucketize(g1.data, bin_edges, right=True) - 1
            idx_g1.clamp_(0, self.N_k - 1)
            g1.data = bin_centers[idx_g1]
            g1.requires_grad_(False)

        self.is_hard_quantized = True

    def _get_quantized_grid(self, grid):
        """前向传播中的模拟量化 (Simulated Quantization) 与硬量化"""
        if not self.training or self.is_hard_quantized:
            q_grid = torch.round(grid / self.Q_k) * self.Q_k
            return q_grid.clamp(self.min_val, self.max_val)
        else:
            # 注入 (-Q_k/2, Q_k/2) 的均匀连续噪声
            noise = (torch.rand_like(grid) - 0.5) * self.Q_k
            noisy_grid = grid + noise
            return noisy_grid.clamp(self.min_val, self.max_val)

    def _get_feature_level_indices(self, lod_raw):
        levels = torch.zeros_like(lod_raw, dtype=torch.long)
        levels[lod_raw > 3.5] = 1
        levels[lod_raw > 5.5] = 2
        levels[lod_raw > 7.5] = 3
        return levels.squeeze(-1)

    def _sample_g0_fast(self, grid_g0, grid_uv):
        """全向量化并行提取周边 4 角离散 Texel 特征，极速运行"""
        B = grid_uv.shape[0]
        H, W = grid_g0.shape[2], grid_g0.shape[3]
        dx, dy = 1.0 / W, 1.0 / H

        offsets = torch.tensor([[-dx, -dy], [dx, -dy], [-dx, dy], [dx, dy]], device=grid_uv.device)
        uv_expanded = grid_uv.unsqueeze(0).unsqueeze(2)        # [1, B, 1, 2]
        offsets_expanded = offsets.unsqueeze(1).unsqueeze(2)  # [4, 1, 1, 2]

        four_corners_uv = uv_expanded + offsets_expanded
        four_corners_flatten = four_corners_uv.reshape(1, 4 * B, 1, 2)

        sampled = F.grid_sample(grid_g0, four_corners_flatten, mode='nearest', padding_mode='border', align_corners=True)
        sampled = sampled.squeeze(0).squeeze(2).reshape(self.feature_dim, 4, B).permute(1, 2, 0)

        c0, c1, c2, c3 = sampled[0], sampled[1], sampled[2], sampled[3]
        return torch.cat([c0, c1, c2, c3], dim=-1)

    def forward(self, x):
        uv = x[:, :2]          # [B, 2]
        lod_norm = x[:, 2:]    # [B, 1]
        B = x.shape[0]

        lod_raw = lod_norm * 10.0
        level_indices = self._get_feature_level_indices(lod_raw)

        grid_uv = uv * 2.0 - 1.0  # 映射至 [-1, 1]
        grid_uv_4d = grid_uv.unsqueeze(0).unsqueeze(2)

        g0_feats = torch.zeros(B, 4 * self.feature_dim, device=x.device)
        g1_feats = torch.zeros(B, self.feature_dim, device=x.device)

        for lvl in range(4):
            mask = (level_indices == lvl)
            if not mask.any():
                continue

            sub_uv = grid_uv[mask]
            sub_uv_4d = grid_uv_4d[:, mask, :, :]

            g0_q = self._get_quantized_grid(self.g0_grids[lvl])
            g1_q = self._get_quantized_grid(self.g1_grids[lvl])

            # 采样 G0 (4 角离散点)
            g0_feats[mask] = self._sample_g0_fast(g0_q, sub_uv)

            # 采样 G1 (双线性插值)
            g1_sub = F.grid_sample(g1_q, sub_uv_4d, mode='bilinear', padding_mode='border', align_corners=True)
            g1_feats[mask] = g1_sub.squeeze(0).squeeze(2).permute(1, 0)

        # 三角波位置编码
        pe_uv = self.pos_encoder(uv)

        # 拼接特征并输入 MLP
        input_feature = torch.cat([g0_feats, g1_feats, pe_uv, lod_norm], dim=-1)
        return self.mlp(input_feature)

    def export_int8_assets(self):
        """把网格舍入并饱和到有符号 INT8，返回两组整型张量。"""
        int8_g0_list, int8_g1_list = [], []
        with torch.no_grad():
            for g0, g1 in zip(self.g0_grids, self.g1_grids):
                q_g0 = torch.round(g0.clamp(self.min_val, self.max_val) / self.Q_k)
                q_g1 = torch.round(g1.clamp(self.min_val, self.max_val) / self.Q_k)
                int8_g0 = q_g0.clamp(-128, 127).to(torch.int8)
                int8_g1 = q_g1.clamp(-128, 127).to(torch.int8)
                int8_g0_list.append(int8_g0)
                int8_g1_list.append(int8_g1)
        return int8_g0_list, int8_g1_list
