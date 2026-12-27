# WSL_3D_SQN

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.segmentation` |
| Learning paradigm (method) | weakly_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 1/1 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI object LiDAR scans, about 0.1 % of the points labelled |
| Verdict | **pass** - converged, above the weak-label-only reference |
| Metric | val point mIoU (4 classes) = **0.5332** (reference: chance / trivial baseline = 0.5039) |
| Training loss, first 10 % → last 10 % | 0.45289 → 0.00017 |
| Compute | 0.292 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 1/1 pass |

![training loss](results/curve.png)

## Notes

SQN (Hu et al. 2022): labelled points query the features of every encoder level by interpolation, an MLP classifies the concatenation. Workshop: voxel encoder instead of RandLA-Net; class IoU [0.97, 0.588, 0.297, 0.278], reference [0.964, 0.57, 0.267, 0.214]; 8000 steps, batch 8, 35147 labelled points; peak VRAM 4.0 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/wsl_scene.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/wsl_scene.py --model sqn
python - <<'EOF'
import json; print(json.load(open("runs/wsl4_sqn/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
