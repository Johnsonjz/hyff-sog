# HyFF-SOG

Long-range electrostatics extension of Tencent Hunyuan's **HyFF** (`hyff-v15-flash`:
`mat-flash` / `mol-flash`) powered by **[SOG 2.0](https://github.com/Johnsonjz/sog)**
real-space sum-of-Gaussians electrostatics.

Official lightweight HyFF V1.5 Flash models (`mat-flash` 2.97M, `mol-flash` 3.69M)
and Gen-1 models (`presto`–`andante`) are purely short-range (while the much heavier
`mat-pro` / `mol-pro` / `largo` models run at 42–123 ms/step). **HyFF-SOG** attaches
a lightweight `[64, 64]` SiLU latent-charge head (`SOGLongRange`, +9.6k parameters,
+0.32% of `mat-flash`) and a trainable 7-Gaussian real-space `SOGKernel`
($r_{\text{cut}} = 6.0\text{ Å}$) onto `mat-flash`, delivering:

- **Training (`hyff.finetune`)**: exact periodic direct $k$-sum / non-periodic pair
  sum in a single PyTorch autograd graph (`E`, `F`, and affine `stress`/`virial`).
- **Deployment (`FastEngine` 1F+1B + CUDA Graph Replay)**: compiled Triton short-range
  backbone fused with the custom CUDA op `sogkspace::latent_charge_sum` (`midtown`
  CubeS₂ order 6, `ad` forces) and pinned CPU box updates for zero-recapture variable-cell
  NPT replay.
- **LAMMPS MD (`HyFFLAMMPSDriver`)**: drop-in `fix external pf/callback` (`units metal`)
  for NVE, NVT, and NPT production trajectories.

## Converged Benchmark Results (`mat-flash` vs `mat-flash + SOG 2.0`)

Pretrained `mat-flash` (2.97M parameters, 0.19M active/atom, largest lightweight periodic
tier in HyFF V1.5) fine-tuned to full saturation via a two-stage cosine schedule (Stage 1:
35 epochs, peak LR `3e-4`; Stage 2: +80 epochs on H2O-SCAN0 & LGPS-PBE / +100 epochs on
LGPS-PBEsol, peak LR `1e-4 → 1e-6`, EMA 0.995, `batch_atoms=2048`) on the exact same
splits as `dpa4c-sog`:
- **H2O-SCAN0** (5,936 train / 697 val / 716 test, 192 atoms/frame): **energy + forces only**
  (virial excluded because H2O-SCAN0 virials are invalid; Stage 2 `energy_weight=50.0`).
- **LGPS-PBE** (5,241 train / 654 val / 654 test) and **LGPS-PBEsol**
  (2,265 train / 285 val / 285 test): energy + forces + stress (`energy_weight=30.0`,
  `stress_weight=20.0`, automatically masked on `sys_50_novir`).

### Held-out Test Accuracy (Fully Saturated)

| Dataset | Model | Params | E MAE (meV/at) | E RMSE (meV/at) | F MAE (meV/Å) | F RMSE (meV/Å) | S MAE (GPa) | V RMSE (meV/at) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H2O-SCAN0** *(E+F, 115 ep)* | `mat-flash` (SR) | 2.97M | **0.171** | **0.215** | 27.03 | 44.83 | — | — |
| **H2O-SCAN0** *(E+F, 115 ep)* | **`mat-flash + SOG`** | 2.98M | 0.186 | 0.234 | **26.78 (-0.9%)** | **44.64 (-0.4%)** | — | — |
| **LGPS-PBE** *(115 ep)* | `mat-flash` (SR) | 2.97M | 0.575 | 0.867 | 27.47 | 37.39 | 0.0375 | 6.098 |
| **LGPS-PBE** *(115 ep)* | **`mat-flash + SOG`** | 2.98M | **0.544 (-5.4%)** | **0.830 (-4.3%)** | **25.76 (-6.2%)** | **35.24 (-5.7%)** | **0.0350 (-6.8%)** | **5.683 (-6.8%)** |
| **LGPS-PBEsol** *(135 ep)* | `mat-flash` (SR) | 2.97M | 0.554 | 0.856 | 29.59 | 40.59 | **0.0305** | 5.170 |
| **LGPS-PBEsol** *(135 ep)* | **`mat-flash + SOG`** | 2.98M | **0.523 (-5.6%)** | **0.821 (-4.1%)** | **28.10 (-5.0%)** | **38.74 (-4.6%)** | 0.0310 | **5.101 (-1.4%)** |

### MD Performance Overhead (1× NVIDIA H20, CUDA Graph `FastEngine` & Real LAMMPS)

| System | Mode (`dt`) | `mat-flash` SR (ms/step) | `mat-flash + SOG` (ms/step) | Throughput (ns/day) | Overhead |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **H2O (192 atoms)** | GPU `FastEngine` NVE (0.5 fs) | 0.561 | 0.683 | 63.2 | +21.7% (+0.122 ms) |
| **H2O (192 atoms)** | LAMMPS NVE (0.5 fs) | 1.068 | 1.296 | 33.3 | +21.3% (+0.228 ms) |
| **H2O (192 atoms)** | LAMMPS NPT (0.5 fs) | 1.687 | 1.860 | 23.2 | +10.3% (+0.173 ms) |
| **H2O (1,536 atoms)** | GPU `FastEngine` NVE (0.5 fs) | 0.669 | 0.865 | 50.0 | +29.2% (+0.195 ms) |
| **H2O (1,536 atoms)** | LAMMPS NVE (0.5 fs) | 1.408 | 1.588 | 27.2 | +12.8% (+0.180 ms) |
| **H2O (1,536 atoms)** | LAMMPS NPT (0.5 fs) | 2.128 | 2.319 | 18.6 | +8.9% (+0.190 ms) |
| **LGPS (400 atoms)** | GPU `FastEngine` NVE (1.0 fs) | 0.502 | 0.662 | 130.6 | +31.9% (+0.160 ms) |
| **LGPS (3,200 atoms)** | GPU `FastEngine` NVE (1.0 fs) | 0.787 | 1.003 | 86.2 | +27.4% (+0.216 ms) |
| **LGPS (3,200 atoms)** | LAMMPS NVE (1.0 fs) | 1.703 | 1.916 | 45.1 | +12.5% (+0.213 ms) |
| **LGPS (3,200 atoms)** | LAMMPS NPT (1.0 fs) | 2.544 | 2.765 | 31.2 | +8.7% (+0.221 ms) |

## Quick Start

```bash
# 1. Install SOG 2.0 (and build libsog_kspace_op.so for CUDA deployment)
git clone https://github.com/Johnsonjz/sog.git && pip install -e sog

# 2. Install HyFF-SOG
pip install -e . -c constraints.txt
```

```python
from hyff.models.sog_lr import attach_sog_to_checkpoint
import hyff

# Attach a [64, 64] SOG 2.0 head onto pretrained mat-flash
init_dir = attach_sog_to_checkpoint(
    "~/.cache/hyff/checkpoints/mat-flash",
    "init_mat_flash_sog64",
    sog_r_cut=6.0,
    sog_charge_hidden=(64, 64),
)

# Fine-tune with hyff.finetune (stress_weight=0.0 for E+F datasets, >0 for E+F+S)
summary = hyff.finetune(
    weights=init_dir,
    train="train.npz",
    valid="val.npz",
    output="ft_sog",
    epochs=35,
    lr=3e-4,
    stress_weight=10.0,
)

# Run CUDA-graphed GPU inference or LAMMPS NVE/NPT via HyFFLAMMPSDriver
model = hyff.load(weights=summary["best"], device="cuda")
```

See [`examples/finetune_hyff_sog.py`](examples/finetune_hyff_sog.py),
[`examples/hyff_sog_train_and_lammps.py`](examples/hyff_sog_train_and_lammps.py),
and [`tests/gpu/test_sog_integration.py`](tests/gpu/test_sog_integration.py).

## References

If you use **HyFF-SOG** in academic work, please cite HyFF, SOG, and the underlying
datasets/simulation tools:

```bibtex
@article{ji2025sognet,
  author  = {Ji, Yajie and Liang, Jiuyang and Xu, Zhenli},
  title   = {Machine-learning interatomic potentials for long-range systems},
  journal = {Phys. Rev. Lett.},
  volume  = {135},
  number  = {17},
  pages   = {178001},
  year    = {2025},
  doi     = {10.1103/ssp9-7s81},
}

@article{ji2026sognet,
  author  = {Ji, Yajie and Liang, Jiuyang and Xu, Zhenli},
  title   = {Accurate learning of long-range interatomic potentials by coupling
             {C}artesian atomic cluster expansion and sum-of-{G}aussians neural
             networks},
  journal = {J. Chem. Phys.},
  volume  = {164},
  number  = {2},
  pages   = {024109},
  year    = {2026},
  doi     = {10.1063/5.0303312},
}

@techreport{hyff2026,
  author      = {{Hyra Team}},
  title       = {{HyFF}: Atomic Foundation Models on the Speed--Accuracy Frontier},
  institution = {Tencent Hunyuan},
  year        = {2026},
  url         = {https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff},
}

@article{predescu2020midtown,
  author  = {Predescu, Cristian and Bergdorf, Michael and Shaw, David E.},
  title   = {Midtown splines: An optimal charge assignment for electrostatics
             calculations},
  journal = {J. Chem. Phys.},
  volume  = {153},
  number  = {22},
  pages   = {224117},
  year    = {2020},
  doi     = {10.1063/5.0021496},
}

@article{zhang2021scan0,
  author  = {Zhang, Chunyi and Tang, Fujie and Chen, Mohan and Xu, Jianhang and
             Zhang, Linfeng and Qiu, Diana Y. and Perdew, John P. and
             Klein, Michael L. and Wu, Xifan},
  title   = {Modeling liquid water by climbing up {J}acob's ladder in density
             functional theory facilitated by using deep neural network potentials},
  journal = {J. Phys. Chem. B},
  volume  = {125},
  number  = {41},
  pages   = {11444--11456},
  year    = {2021},
  doi     = {10.1021/acs.jpcb.1c03884},
}

@article{huang2021lgps,
  author  = {Huang, Jianxing and Zhang, Linfeng and Wang, Han and Zhao, Jinbao and
             Cheng, Jun and E, Weinan},
  title   = {Deep potential generation scheme and simulation protocol for the
             {Li$_{10}$GeP$_2$S$_{12}$}-type superionic conductors},
  journal = {J. Chem. Phys.},
  volume  = {154},
  number  = {9},
  pages   = {094703},
  year    = {2021},
  doi     = {10.1063/5.0041849},
}

@article{lammps,
  author  = {Thompson, Aidan P. and Aktulga, H. Metin and Berger, Richard and
             Bolintineanu, Dan S. and Brown, W. Michael and Crozier, Paul S.
             and in 't Veld, Pieter J. and Kohlmeyer, Axel and Moore, Stan G.
             and Nguyen, Trung Dac and others},
  title   = {{LAMMPS}---a flexible simulation tool for particle-based materials
             modeling at the atomic, meso, and continuum scales},
  journal = {Comput. Phys. Commun.},
  volume  = {271},
  pages   = {108171},
  year    = {2022},
  doi     = {10.1016/j.cpc.2021.108171},
}
```
