# MK-SGN: A Spiking Graph Convolutional Network with Multimodal Fusion and Knowledge Distillation for Skeleton-Based Action Recognition

**Official implementation** of:

> **MK-SGN: A spiking graph convolutional network with multimodal fusion and knowledge distillation for skeleton-based action recognition**  
> [**Neurocomputing** 662 (2026) 131796](https://doi.org/10.1016/j.neucom.2025.131796)

**Authors:** Naichuan Zheng, Hailun Xia, Zhenyu Liang, Yuchen Du

**Abstract (short):** MK-SGN performs skeleton-based action recognition with a **spiking** student network (**SGN**), **Spiking Multimodal Fusion (SMF)**, **Self-Attention Spiking Graph Convolution (SA-SGC)** and **Spiking Temporal Convolution (STC)**, and **knowledge distillation** from pretrained multimodal **CTR-GCN** teachers (soft logits and optional intermediate features via **FTM**). This codebase supports **NTU RGB+D** (60/120-style `.npz` feeders) and **NW-UCLA** (JSON sequences), with a four-stream layout (joint / bone / joint-motion / bone-motion) aligned for training.

<p align="center">
  <img src="mk-sgn-code/all.jpg" alt="Overview of MK-SGN" width="85%">
</p>

---

## Table of Contents

- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Model Configuration](#model-configuration)
- [Output Files](#output-files)
- [Evaluation](#evaluation)
- [Core Features](#core-features)
- [Citation](#citation)

---

## Installation

```bash
pip install -r requirements.txt
```

Requires **PyTorch** (CUDA recommended) and **[SpikingJelly](https://github.com/fangwei123456/spikingjelly)** for spiking layers.

---

## Project Structure

```
MK-SGN/
├── all.jpg                    # Method / architecture figure (see paper)
├── model/
│   ├── mk_sgn.py              # Student MK-SGN (SMF, SA-SGC, STC)
│   ├── ctrgcns.py             # CTR-GCN teachers (joint, bone, motion, multi)
│   ├── fuse_teacher.py        # Fusion module for teacher-side features
│   └── extro_fea.py           # Intermediate feature hooks (optional KD)
├── feeders/
│   ├── feeder_ntu.py          # NTU RGB+D (.npz, 25 joints, 2 persons, four streams out)
│   ├── feeder_nw_ucla.py    # NW-UCLA four-stream (JSON, 20 joints, 1 person)
│   ├── feeder_ucla.py         # NW-UCLA single-stream variant
│   ├── bone_pairs.py          # NTU / UCLA bone topology pairs
│   └── tools.py
├── graph/
│   ├── ntu_rgb_d.py           # 25-joint graph (NTU)
│   ├── ucla.py                # 20-joint graph (NW-UCLA)
│   └── tools.py
├── config/
│   ├── nturgbd-cross-subject/
│   │   ├── defaultmmfMK.yaml  # MK-SGN + multi-teacher KD (main)
│   │   └── defaultmmf.yaml
│   └── ucla/
│       └── defaultmmfMK.yaml  # NW-UCLA, num_point=20, num_person=1
├── scripts/
│   └── train_kd_weights.py    # Thin wrapper → train.py
├── train.py
├── requirements.txt
└── README.md
```

---

## Usage

### 1. Prepare Data

**NTU RGB+D 60 / 120** — `.npz` with `x_train`, `y_train`, `x_test`, `y_test` (same layout as common 2s-AGCN / CTR-GCN feeders).

| Setting | Example `.npz` |
|--------|----------------|
| NTU60 Cross-Subject | `NTU60_CS.npz` |
| NTU60 Cross-View | `NTU60_CV.npz` |
| NTU120 (as supported by your `.npz`) | e.g. `NTU120_CSub.npz` / `NTU120_CSet.npz` |

**NW-UCLA** — JSON per sequence under `nw_ucla_root` (default e.g. `data/NW-UCLA/all_sqe/`). The feeder loads `{"skeletons": ...}` with shape `(T, 20, 3)`. Splits are controlled via `label_path` (if the path string contains `val`, the embedded validation list is used; otherwise training — see `feeders/feeder_ucla.py`).

### 2. Modify Configuration File

- **NTU60 + MK-SGN (KD):** `config/nturgbd-cross-subject/defaultmmfMK.yaml`  
  Set `train_feeder_args.data_path` / `test_feeder_args.data_path`, `work_dir`, `device`, `batch_size`, and `model_args` (e.g. `num_class: 60`, `num_point: 25`, `num_person: 2`, `graph: graph.ntu_rgb_d.Graph`).

- **NW-UCLA:** `config/ucla/defaultmmfMK.yaml`  
  Set `nw_ucla_root`, `num_class: 10`, `num_point: 20`, `num_person: 1`, `graph: graph.ucla.Graph`.

### 3. Train Model

Provide **CTR-GCN** teacher checkpoints (joint / bone / multi / motion). Example:

```bash
python train.py \
  --config config/nturgbd-cross-subject/defaultmmfMK.yaml \
  --work-dir ./work_dir/ntu60/xsub/mk-sgn \
  --Jonit_weights /path/to/CTRGCN_joint.pt \
  --Bone_weights /path/to/CTRGCN_bone.pt \
  --Multi_weights /path/to/CTRGCN_multi.pt \
  --Motion_weights /path/to/CTRGCN_motion.pt \
  --seed 1
```

Optional distilled caches: `--logit_label`, `--features` (defaults under `data/distill/`).  
Same CLI via: `python scripts/train_kd_weights.py ...`

### 4. Arguments

| Argument | Description |
|----------|-------------|
| `--config` | YAML configuration path |
| `--work-dir` | Logs, `config.yaml`, checkpoints, and TensorBoard runs |
| `--phase` | `train` or `test` |
| `--weights` | Student checkpoint for `--phase test` |
| `--Jonit_weights` / `--Bone_weights` / `--Multi_weights` / `--Motion_weights` | Teacher checkpoints |
| `--seed` | Random seed |

---

## Model Configuration

Main entries in YAML / `model_args`:

- `model`: `model.mk_sgn.Model` (student)
- `joint_teacher_model`, `bone_teacher_model`, `multi_model`, `motion_model`: `model.ctrgcns.Model`
- `fusion_model`: `model.fuse_teacher.densenet_Fusion_module`
- `num_class`: 60 (NTU-60), 120 (NTU-120), 10 (NW-UCLA)
- `num_point` / `num_person`: 25 / 2 (NTU); 20 / 1 (NW-UCLA)
- `graph`: `graph.ntu_rgb_d.Graph` or `graph.ucla.Graph`
- **Loss weights:** `gamma1`, `gamma2` (task vs. distillation); `alpha_joint`, `alpha_bone`, `alpha_joint_motion`, `alpha_bone_motion` (teacher logit mixing)

---

## Output Files

Under `work_dir` during / after training:

- `config.yaml` — saved training configuration  
- `log.txt` — text log  
- `mk_sgn.py` (copy) — snapshot of the student model file  
- `runs-*.pt` — checkpoints (`model_saved_name` defaults under `work_dir/runs`)  
- `runs/train`, `runs/val` — TensorBoard event files  
- Per-epoch test artifacts may include `epoch*_*_result.pkl`, `epoch*_*_each_class_acc.csv` (when enabled by the training loop)

---

## Evaluation

```bash
python train.py \
  --config config/nturgbd-cross-subject/defaultmmfMK.yaml \
  --work-dir ./work_dir/ntu60/xsub/mk-sgn \
  --phase test \
  --weights /path/to/runs-XX-XXXXX.pt
```

Adjust `--weights` to your saved `runs-*.pt` path.

---

## Core Features

1. **Multimodal spike fusion (SMF)** — Mutual-information–weighted fusion of four spike streams.  
2. **SA-SGC & STC** — Spatial graph conv with spiking self-attention; temporal spiking convolutions.  
3. **GCN → SGN distillation** — Soft-label KD plus optional feature-level alignment (FTM / cached features).  
4. **Four-stream data** — `feeder_ntu.py` / `feeder_nw_ucla.py` output four tensors per sample matching the multimodal teacher setup.

---

## Citation

If you use this code or the method in your research, please cite the **Neurocomputing** paper:

```bibtex
@article{zheng2026mk-sgn,
  title   = {{MK-SGN}: A spiking graph convolutional network with multimodal fusion and knowledge distillation for skeleton-based action recognition},
  author  = {Zheng, Naichuan and Xia, Hailun and Liang, Zhenyu and Du, Yuchen},
  journal = {Neurocomputing},
  volume  = {662},
  pages   = {131796},
  year    = {2026},
  doi     = {10.1016/j.neucom.2025.131796}
}
```

**Paper:** [https://doi.org/10.1016/j.neucom.2025.131796](https://doi.org/10.1016/j.neucom.2025.131796)
