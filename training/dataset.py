import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image


MIP_FILENAME = re.compile(r"mip_([0-9]+)\.png", re.IGNORECASE)


class GPUFastMipDataset:
    """Load mip texels once and sample them directly on the training device."""

    def __init__(self, mip_dir, device, max_lod=10.0):
        self.device = device
        self.max_lod = max_lod

        mip_paths = {}
        for path in Path(mip_dir).iterdir():
            match = MIP_FILENAME.fullmatch(path.name)
            if match is None or not path.is_file():
                continue
            lod = int(match.group(1))
            if lod in mip_paths:
                raise ValueError(f"Duplicate mip level {lod} in {mip_dir}")
            mip_paths[lod] = path

        if 0 not in mip_paths:
            raise ValueError(f"Missing mip_0.png in {mip_dir}")
        mip_levels = sorted(mip_paths)
        for expected_lod, lod in enumerate(mip_levels):
            if lod != expected_lod:
                raise ValueError(f"Missing mip_{expected_lod}.png in {mip_dir}")

        all_inputs = []
        all_rgbs = []
        for lod in mip_levels:
            with Image.open(mip_paths[lod]) as img:
                img_np = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
            h, w, _ = img_np.shape
            if lod == 0:
                self.mip0_size = (w, h)

            grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            u = (grid_x.astype(np.float32) + 0.5) / float(w)
            v = (grid_y.astype(np.float32) + 0.5) / float(h)
            lod_norm = np.full_like(u, lod / self.max_lod, dtype=np.float32)

            all_inputs.append(np.stack([u, v, lod_norm], axis=-1).reshape(-1, 3))
            all_rgbs.append(img_np.reshape(-1, 3))

        self.inputs = torch.from_numpy(np.concatenate(all_inputs, axis=0)).to(device)
        self.targets = torch.from_numpy(np.concatenate(all_rgbs, axis=0)).to(device)
        self.total_pixels = len(self.inputs)
        print(f"--> 已加载 {self.total_pixels} 个 texel 至 {device}。")

    def sample_batch(self, batch_size):
        rand_indices = torch.randint(0, self.total_pixels, (batch_size,), device=self.device)
        return self.inputs[rand_indices], self.targets[rand_indices]
