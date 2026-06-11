# Unified Keypoint Backbone Project

统一关键点定位工程：只切换主干网络，其余训练配置保持一致。总体结构是 `backbone + DPT + heatmap`。

支持主干：

- `dinov3`
- `usfm`
- `fetalclip`
- `openus`

## Train

```bash
cd /sdb1/liran/downsteam_code/keypoint
bash scripts/train_dinov3.sh
bash scripts/train_usfm.sh
bash scripts/train_fetalclip.sh
bash scripts/train_openus.sh
```

也可以直接指定主干和权重：

```bash
python train.py --backbone dinov3 --dinov3_weight /path/to/weight.pth --output_dir outputs/dinov3_keypoint_dot
```

## Test

```bash
python test.py --ckpt outputs/dinov3_keypoint_dot/best.pth --output_dir outputs/dinov3_keypoint_dot/test
```

## Infer One

```bash
python infer_one.py --image /path/to/image.png --ckpt outputs/dinov3_keypoint_dot/best.pth --save outputs/infer_vis.jpg
```

训练得到的 checkpoint 会保存 `backbone` 和 `weight_path`，测试和推理会自动按训练主干恢复模型。
