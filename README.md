# Neural Texture Compression 实验

一个受 NVIDIA NTC 启发的 PyTorch 实验。用同一组特征网格和小型 MLP 拟合一张 RGB 纹理的多个 mip。输入是 `(u, v, lod)`，输出是该位置的 RGB。代码实现了 G0 四点采样、G1 双线性采样、三角波位置编码，以及先注入量化噪声、再冻结网格的两阶段训练。[NVIDIA 原论文](https://doi.org/10.1145/3592407)

## 快速跑通

需要 Python 3.10 或以上版本。下面命令使用程序生成的纹理，在 CPU 上完成一次短训练。已在 WSL Ubuntu 的 Python 3.10、PyTorch 2.5.1 和 torchvision 0.20.1 环境中验证。需要使用 CUDA 时，按 PyTorch 安装指引选对应的包。[PyTorch 安装指引](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
python training/prepare_data.py --demo --size 128
python training/train.py --device cpu --epochs 3 --steps-per-epoch 1 --batch-size 64 --seed 42
```

示例的 mip 链保存在 `data/mips/`。训练输出在 `output_results/`，包括 `quant_ntc_epoch_3.pth`（模型权重）和 `recon_mip0_epoch_3.png`（mip 0 预览）。三轮训练用于检查流程，画质评估需要更长的训练。

| 程序生成的纹理 | CUDA 训练 100 轮的 mip 0 重建 |
|---|---|
| ![128×128 程序纹理](examples/procedural_mip0.png) | ![模型重建纹理](examples/procedural_reconstruction.png) |

这组 128×128 示例的 RGB PSNR 为 **46.18 dB**。可在生成示例后用下面的命令重跑。

```bash
python training/train.py --device cuda --epochs 100 --steps-per-epoch 10 --batch-size 1024 --seed 42 --output-dir output_results/demo
```

## 使用自己的图片

```bash
python training/prepare_data.py --input /path/to/texture.png --size 1024 --mip-dir data/own_mips
python training/train.py --mip-dir data/own_mips --output-dir output_results/own --device auto
```

预处理把图像等比缩放后填充为正方形，再生成从 `mip_0.png` 到 `1×1` 的 mip 链。目标目录应为空或尚未创建。训练默认 2,000 轮、每轮 30 步，每 100 轮及结束时保存权重与预览。`auto` 在可用时使用 CUDA。也可以用 `--mip-dir` 指向已有的连续编号 mip 链。

## 历史实验

在本地的 1024×1024 RGB 纹理上，第 2,000 轮的重建 PNG 对照 mip 0 得到 **31.79 dB PSNR**，第 1,800 轮为 **31.76 dB**。这是单张纹理的像素误差结果。公开版的示例纹理由代码生成，历史原图、衍生图和对应权重保存在本地。

当前输出格式是 PyTorch `state_dict` 和重建预览。实际压缩文件大小、BCn 对照和 UE GPU 解码属于后续实验。

## 文件

| 文件 | 用途 |
|---|---|
| `training/prepare_data.py` | 生成示例纹理，预处理输入和生成 mip 链 |
| `training/dataset.py` | 按 mip 编号加载纹理，构造 UV、LOD 与 RGB 训练样本 |
| `training/model.py` | 多层特征网格、量化和 MLP 解码器 |
| `training/train.py` | 训练、保存 checkpoint 和输出重建图 |
