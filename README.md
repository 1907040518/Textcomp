# TextComp

TextComp is a cleaned source-code release for compressed-domain video action recognition with text-guided semantic fusion. The repository keeps code, configurations, dataset list files, and attribute prompt resources, while intentionally excluding experiment outputs, logs, checkpoints, prediction files, and generated visualization results.

## Repository status

This is prepared as a fresh initial repository with no old commit history. Large or generated files are not part of the source release:

- checkpoints: `*.pt`, `*.pth`, `*.pth.tar`, `*.ckpt`, `*.safetensors`
- experiment folders: `exps/`, `exps_few/`, `outputs*/`, `runs/`, `wandb/`
- generated results: logs, predictions, comparison reports, Grad-CAM outputs, retrieval outputs
- local datasets and pretrained weights must be provided outside the repository

## Main training and evaluation entry points

### Recommended TextComp training

The main training entry for the current TextComp compressed-video pipeline is:

```bash
bash scripts/run_train_23.sh configs/sthv2/sthv2_pre_fix_B16.yaml
```

This script launches:

```bash
torchrun --nproc_per_node=3 train_comp_CoAPT.py --config <config.yaml> --log_time <timestamp>
```

Use `train_comp_CoAPT.py` as the primary training script for compressed inputs with CoAPT/TextComp-style attribute prompts and fusion.

### Fusion-development training

For debugging or developing the attribute-guided fusion branch, use:

```bash
python train_comp_CoAPT_fusion.py --config configs/sthv2/sthv2_pre_fix_B16.yaml --log_time debug
```

This script contains the fusion-specific training path and is useful when verifying the IADF module behavior.

### Baseline compressed training

For older compressed-video baselines, use:

```bash
bash scripts/run_train_compress.sh configs/hmdb51/hmdb_k400_finetune_compress.yaml
```

This launches `train_compress.py`.

### Testing a trained checkpoint

After training, provide the config and checkpoint explicitly:

```bash
bash scripts/run_test.sh configs/sthv2/sthv2_pre_fix_B16.yaml checkpoints/model_best.pt lists/sthv2/val_rgb.txt outputs/predictions.txt
```

This launches `test_comp_CoAPT.py`. The checkpoint path in the example is only a placeholder; checkpoints are intentionally not committed.

### Zero-shot testing

```bash
bash scripts/run_test_zeroshot.sh configs/hmdb51/hmdb_CLIP_fix_B16_0_11_fusion.yaml checkpoints/model_best.pt
```

This launches `test_zeroshot.py`.

### Data loader sanity check

```bash
bash scripts/run_debug_compress.sh configs/sthv2/sthv2_pre_fix_B16.yaml
```

This launches `dataloader_test.py` and is useful for checking dataset paths, MPEG-4/COViar extraction, list files, and label mappings.

### Visualization

```bash
bash scripts/run_test_visualization.sh configs/hmdb51/hmdb_CLIP_fix_B16_0_11_fusion.yaml checkpoints/model_best.pt /path/to/video.mp4 outputs/gradcam
```

Visualization output is generated under `outputs/` and ignored by Git.

## Important source locations

- `train_comp_CoAPT.py`: main TextComp training entry.
- `test_comp_CoAPT.py`: compressed-video evaluation entry.
- `train_comp_CoAPT_fusion.py`: fusion-focused training/debug entry.
- `clip/model.py`: CLIP backbone, compressed encoders, and active `InstanceAwareDynamicFusion` implementation.
- `modules/textcomp.py`: standalone/prototype TextComp fusion modules.
- `utils/solver.py`: optimizer parameter grouping, including higher learning rate for `attribute_guided_fusion` parameters.
- `configs/`: dataset/model training configs.
- `lists/`: dataset list and label files.
- `attributes/`: class attribute/prompt resources.
- `scripts/`: runnable shell wrappers.

## Dataset and pretrained-weight requirements

Compressed-domain experiments expect MPEG-4 encoded videos from which COViar can extract:

- I-frames
- motion vectors
- residuals

The YAML configs under `configs/` may contain local absolute paths inherited from the original machine. Before running, update these fields to match your environment:

- `pretrain`
- `data.train_root`
- `data.val_root`
- `data.train_list`
- `data.val_list`
- `data.label_list`
- `network.action_prompt.vocab_root`

Pretrained weights and trained checkpoints should be stored outside Git, for example under a local `checkpoints/` directory that remains ignored.

## Typical workflow

1. Prepare MPEG-4 videos and list files.
2. Update the selected YAML config in `configs/`.
3. Run `bash scripts/run_debug_compress.sh <config>` to validate the loader.
4. Run `bash scripts/run_train_23.sh <config>` for main TextComp training.
5. Run `bash scripts/run_test.sh <config> <checkpoint> <test_list> <prediction_output>` for evaluation.

## Notes on cleaned release

This repository was cleaned to remove experimental artifacts before publishing. If you generate new results locally, keep them in ignored directories such as `outputs/` or `exps/` and do not commit them.
