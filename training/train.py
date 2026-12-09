import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.utils import save_image

from dataset import GPUFastMipDataset
from model import QuantizedMultiLevelNeuralTextureModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def train(
    mip_dir=PROJECT_ROOT / "data" / "mips",
    output_dir=PROJECT_ROOT / "output_results",
    epochs=2000,
    steps_per_epoch=30,
    batch_size=8192,
    device="auto",
    seed=None,
):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable. Use --device cpu or auto.")
    device = torch.device(device)
    if seed is not None:
        torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    print(f"--> 使用设备进行训练: {device}")

    dataset = GPUFastMipDataset(mip_dir=mip_dir, device=device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = QuantizedMultiLevelNeuralTextureModel(
        feature_dim=4, hidden_dim=64, out_channels=3, bits=8
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    warmup_epochs = 5
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    exp_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9975)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, exp_scheduler], milestones=[warmup_epochs]
    )

    hard_quant_epoch = int(epochs * 0.95)
    print("--> 开始训练量化感知多层级神经纹理模型 (QAT INT8)。")
    for epoch in range(1, epochs + 1):
        model.train()
        if epoch >= hard_quant_epoch and not model.is_hard_quantized:
            print(f"--> 第 {epoch} 轮开启硬量化微调，冻结特征网格。")
            model.quantize_grid_and_freeze()

        running_loss = 0.0
        for _ in range(steps_per_epoch):
            inputs, targets = dataset.sample_batch(batch_size)
            pred_rgb = model(inputs)
            loss = criterion(pred_rgb, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if not model.is_hard_quantized:
                model.clamp_grids_()
            running_loss += loss.item()

        scheduler.step()
        if epoch % 10 == 0 or epoch == epochs:
            epoch_loss = running_loss / steps_per_epoch
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch [{epoch:04d}/{epochs:04d}] - Loss: {epoch_loss:.6f} - LR: {current_lr:.6f}")

        if epoch % 100 == 0 or epoch == epochs:
            torch.save(model.state_dict(), output_dir / f"quant_ntc_epoch_{epoch}.pth")
            render_reconstructed_mip(
                model,
                device,
                output_dir / f"recon_mip0_epoch_{epoch}.png",
                res=dataset.mip0_size,
            )


def render_reconstructed_mip(model, device, save_path, target_lod=0, res=1024):
    width, height = (res, res) if isinstance(res, int) else res
    width = max(1, width >> target_lod)
    height = max(1, height >> target_lod)
    model.eval()

    with torch.no_grad():
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height), torch.arange(width), indexing="ij"
        )
        u = (grid_x.float() + 0.5) / float(width)
        v = (grid_y.float() + 0.5) / float(height)
        lod_norm = torch.full_like(u, target_lod / 10.0)
        inputs = torch.stack([u, v, lod_norm], dim=-1).reshape(-1, 3).to(device)

        preds = [model(chunk) for chunk in inputs.split(65536)]
        pred_image = torch.cat(preds, dim=0).reshape(height, width, 3).permute(2, 0, 1)
        save_image(pred_image, save_path)
        print(f"--> 已导出 mip {target_lod} 的重建图: {save_path}")

    model.train()


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train the NTC model on a texture mip chain.")
    parser.add_argument(
        "--mip-dir", type=Path, default=PROJECT_ROOT / "data" / "mips",
        help="directory containing mip_0.png, mip_1.png, ... (default: data/mips)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "output_results",
        help="directory for checkpoints and preview images (default: output_results)",
    )
    parser.add_argument("--epochs", type=positive_int, default=2000, help="training epochs (default: 2000)")
    parser.add_argument("--steps-per-epoch", type=positive_int, default=30, help="batches per epoch (default: 30)")
    parser.add_argument("--batch-size", type=positive_int, default=8192, help="texels per batch (default: 8192)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="training device (default: auto)")
    parser.add_argument("--seed", type=int, help="optional PyTorch random seed")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
