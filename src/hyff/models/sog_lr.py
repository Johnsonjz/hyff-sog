"""SOG 2.0 real-space long-range electrostatics head for HyFF v1.5 Flash models.

Bridges HyFF's ``FastPotential`` (training / eager E/F/S) and ``FastEngine``
(CUDA-graphed 1F+1B deployment via ``sogkspace::latent_charge_sum``) to
``sog`` 2.0.0:

- Training & eager evaluation: :class:`SOGLongRange` uses :func:`sog.build_sog`
  and :func:`sog.lr_energy` with a real-space :class:`sog.v2.SOGKernel` built
  from the single-hop cutoff ``r_cut`` (never ``r_cut * nlayers``).
- Fast CUDA MD & LAMMPS deployment: :class:`FastEngine` computes ``(e_sr, q_raw)``
  with its fused Triton/compiled backbone, evaluates the long-range field with
  :class:`sog.v2.LongRangeSolver` (backed by ``sogkspace::latent_charge_sum``),
  and combines SR + charge-response forces & exact strain virial in a single
  1F+1B backward captured inside a CUDA graph (including NPT variable-cell
  replay with pinned CPU ``box``).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from sog import ChargeConstraint, build_sog, lr_energy
from sog.v2 import SOG_DEFAULT_B, SOG_DEFAULT_M


def _linear(in_dim: int, out_dim: int, bias: bool = True) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim, bias=bias)
    nn.init.xavier_uniform_(layer.weight)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


def _even_fft_size_2357(n: int) -> int:
    m = max(2, n + (n % 2))
    while True:
        rest = m
        for p in (2, 3, 5, 7):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return m
        m += 2


def _next_factorable_235(n: int) -> int:
    m = max(4, n)
    while True:
        rest = m
        for p in (2, 3, 5):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return m
        m += 1


def mesh_dims(cell: np.ndarray, spacing: float, mesh_backend: str = "midtown") -> tuple[int, int, int]:
    """Exact FFT mesh dimensions matching ``sogkspace::latent_charge_sum``."""
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    lengths = np.linalg.norm(c, axis=1)
    pts = [int(math.ceil(float(L) / float(spacing))) for L in lengths]
    if mesh_backend == "bspline":
        return tuple(_even_fft_size_2357(p) for p in pts)
    return tuple(_next_factorable_235(p) for p in pts)


class SOGLongRange(nn.Module):
    """Per-atom latent-charge readout + SOG 2.0 real-space long-range energy head."""

    def __init__(
        self,
        hidden: int,
        chem_dim: int,
        *,
        r_cut: float,
        n_channels: int = 1,
        n_gaussian: int = SOG_DEFAULT_M,
        width_ratio: float = SOG_DEFAULT_B,
        trainable_kernel: bool = True,
        charge_neutral: bool = True,
        constrained_channel: int = 0,
        kspace_tolerance: float = 1e-8,
        charge_scale: float = 0.1,
        charge_hidden: tuple[int, ...] | list[int] = (64, 64),
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.chem_dim = int(chem_dim)
        self.r_cut = float(r_cut)
        self.n_channels = int(n_channels)
        self.charge_scale = float(charge_scale)
        self.kspace_tolerance = float(kspace_tolerance)
        self.charge_hidden = tuple(int(h) for h in charge_hidden)

        self.norm = nn.LayerNorm(self.hidden)
        layers: list[nn.Module] = []
        in_dim = self.hidden + self.chem_dim + 2
        for h_dim in self.charge_hidden:
            layers.append(_linear(in_dim, h_dim))
            layers.append(nn.SiLU())
            in_dim = h_dim
        layers.append(_linear(in_dim, self.n_channels))
        self.charge_mlp = nn.Sequential(*layers)
        # Small init so attaching SOG onto a pretrained HyFF checkpoint starts
        # close to the pretrained short-range PES while keeping nonzero gradients.
        nn.init.normal_(self.charge_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.charge_mlp[-1].bias)

        self.sog = build_sog(
            r_cut=self.r_cut,
            n_channels=self.n_channels,
            n_gaussian=int(n_gaussian),
            width_ratio=float(width_ratio),
            trainable_kernel=bool(trainable_kernel),
            mode="direct",
            kspace_tolerance=float(kspace_tolerance),
            constraint=ChargeConstraint(
                channel=int(constrained_channel),
                neutral=bool(charge_neutral),
            ),
            dtype=torch.float64,
        )

    def predict_charges(
        self,
        scalar: torch.Tensor,
        chem: torch.Tensor,
        elec_alloc: torch.Tensor,
    ) -> torch.Tensor:
        """Predict raw per-atom latent charges ``(N, C)``."""
        inp = torch.cat((self.norm(scalar), chem, elec_alloc), dim=-1)
        return self.charge_mlp(inp) * self.charge_scale

    def forward(
        self,
        *,
        pos: torch.Tensor,
        scalar: torch.Tensor,
        vector: torch.Tensor,
        chem: torch.Tensor,
        elec_alloc: torch.Tensor,
        z: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        dist: torch.Tensor,
        outer_env: torch.Tensor,
        batch_idx: torch.Tensor,
        total_charge: torch.Tensor,
        n_graphs: int,
        cell: torch.Tensor | None = None,
        pbc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del vector, z, src, dst, dist, outer_env, n_graphs
        with torch.amp.autocast(device_type=pos.device.type, enabled=False):
            q_raw = self.predict_charges(scalar, chem, elec_alloc).double()
            cell_in: torch.Tensor | None = None
            if cell is not None:
                if pbc is not None:
                    is_per = pbc.any(dim=-1)
                    if bool(is_per.any()):
                        cell_in = torch.where(
                            is_per[:, None, None],
                            cell.double(),
                            torch.zeros_like(cell, dtype=torch.float64),
                        )
                else:
                    cell_in = cell.double()
            q_tot = (
                total_charge.double()
                if (self.sog.charge_neutral and total_charge is not None)
                else None
            )
            e_lr = lr_energy(
                self.sog,
                positions=pos.double(),
                cell=cell_in,
                latent_charges=q_raw,
                batch=batch_idx,
                total_charge=q_tot,
            )
            return e_lr.double()


def attach_sog_to_checkpoint(
    source_weights: str | Path,
    output_dir: str | Path,
    *,
    sog_r_cut: float | None = None,
    sog_n_channels: int = 1,
    sog_n_gaussian: int = SOG_DEFAULT_M,
    sog_trainable_kernel: bool = True,
    sog_charge_neutral: bool = True,
    sog_charge_hidden: tuple[int, ...] | list[int] = (64, 64),
    seed: int = 0,
) -> Path:
    """Attach a fresh :class:`SOGLongRange` head onto a HyFF v1.5 Flash checkpoint.

    Preserves all pretrained short-range weights and ``energy_reference``,
    updates ``weights.json`` with ``use_long_range=True, lr_mode="sog"``, and
    writes a verified standalone checkpoint directory usable directly by
    ``hyff.finetune``, ``hyff.load``, ``hyff.create_engine``, and
    ``HyFFLAMMPSDriver``.
    """
    from safetensors.torch import save_file
    from hyff.models.factory import build_model
    from hyff.weights import read_config, read_weights, sha256

    src_path, cfg = read_config(source_weights)
    if cfg.get("model_id") != "hyff-v15-flash":
        raise ValueError(f"attach_sog_to_checkpoint expects hyff-v15-flash, got {cfg.get('model_id')!r}")

    new_cfg = json.loads(json.dumps(cfg))
    mc = new_cfg["model_config"]
    mc["use_long_range"] = True
    mc["lr_mode"] = "sog"
    mc["sog_n_channels"] = int(sog_n_channels)
    mc["sog_n_gaussian"] = int(sog_n_gaussian)
    mc["sog_trainable_kernel"] = bool(sog_trainable_kernel)
    mc["sog_charge_neutral"] = bool(sog_charge_neutral)
    mc["sog_charge_hidden"] = [int(h) for h in sog_charge_hidden]
    if sog_r_cut is not None:
        mc["sog_r_cut"] = float(sog_r_cut)
    new_cfg.pop("weights_sha256", None)

    torch.manual_seed(int(seed))
    spec = {k: v for k, v in new_cfg.items() if k not in ("weights_sha256", "energy_reference")}
    if "numerical_execution" in spec:
        spec.pop("numerical_execution")
    model = build_model(spec)
    src_state = read_weights(src_path)
    missing, unexpected = model.load_state_dict(src_state, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected keys from source checkpoint: {unexpected[:5]}")
    non_sog_missing = [k for k in missing if not k.startswith("physical_lr.")]
    if non_sog_missing:
        raise ValueError(f"Missing non-SOG weights from source checkpoint: {non_sog_missing[:5]}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to("cpu").contiguous().clone() for k, v in model.state_dict().items()}
    target = out / "weights.safetensors"
    tmp = out / "weights.safetensors.pending"
    save_file(state, str(tmp))
    os.replace(tmp, target)
    new_cfg["numerical_execution"] = dict(model.numerical_execution)
    new_cfg["weights_sha256"] = sha256(target)
    (out / "weights.json").write_text(json.dumps(new_cfg, indent=1) + "\n")
    return out


__all__ = ["SOGLongRange", "attach_sog_to_checkpoint", "mesh_dims"]
