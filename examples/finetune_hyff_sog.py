#!/usr/bin/env python3
"""Converged fine-tuning & held-out test evaluation for HyFF (mat-flash) SR vs SOG 2.0.

Usage:
  CUDA_VISIBLE_DEVICES=4 python3 train_hyff_job.py \
      --dataset h2o_scan0 --variant sog --epochs 35 --lr 3e-4 --batch-atoms 2048
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import hyff
from hyff.finetuning import _batches, _collate, _predict, read_structures
from hyff.graph import EV_A3_TO_GPA
from hyff.models.sog_lr import attach_sog_to_checkpoint
from hyff.weights import load_model

DATA_ROOT = Path("/root/code/sog_benchmarks/data")
OUT_ROOT = Path("/root/code/sog_benchmarks/runs/hyff")
INIT_SOG_DIR = Path("/root/code/sog_benchmarks/init_ckpts/hyff_mat_flash_sog64")
BASE_MAT_FLASH = Path("/root/.cache/hyff/checkpoints/mat-flash")


def evaluate_test_split(weights_dir: Path, test_npz: Path, *, batch_atoms: int = 2048, device: str = "cuda") -> dict:
    model, _ = load_model(str(weights_dir), device=device)
    model.eval()
    data = read_structures(test_npz)
    with np.load(test_npz, allow_pickle=False) as z:
        sys_names = z["sys_names"].astype(str) if "sys_names" in z else np.full(len(data), "all")

    n_frames = len(data)
    e_err = np.zeros(n_frames, dtype=np.float64)  # eV/atom
    f_abs_per_frame = np.zeros(n_frames, dtype=np.float64)
    f_sq_per_frame = np.zeros(n_frames, dtype=np.float64)
    f_cnt_per_frame = np.zeros(n_frames, dtype=np.int64)
    s_abs_per_frame = np.zeros(n_frames, dtype=np.float64)
    s_sq_per_frame = np.zeros(n_frames, dtype=np.float64)
    v_abs_per_frame = np.zeros(n_frames, dtype=np.float64)
    v_sq_per_frame = np.zeros(n_frames, dtype=np.float64)
    has_s = data.has_stress.copy()

    indices = np.arange(n_frames)
    groups = _batches(data, indices, batch_atoms, None)
    for group in groups:
        batch, targets = _collate(data, group, device)
        need_stress = bool(targets["has_stress"].any())
        energy, forces, stress = _predict(model, batch, create_graph=False, need_stress=need_stress)
        de = ((energy.detach() - targets["energy"]) / batch["n_atoms"].double()).cpu().numpy()
        df = (forces.detach() - targets["forces"]).double().cpu().numpy()
        ptr = batch["ptr"].cpu().numpy()
        for k, frame_idx in enumerate(group):
            e_err[frame_idx] = de[k]
            df_k = df[ptr[k] : ptr[k + 1]]
            f_abs_per_frame[frame_idx] = np.abs(df_k).sum()
            f_sq_per_frame[frame_idx] = np.square(df_k).sum()
            f_cnt_per_frame[frame_idx] = df_k.size
            if need_stress and bool(has_s[frame_idx]):
                ds_k = (stress.detach()[k] - targets["stress"][k]).double().cpu().numpy()
                s_abs_per_frame[frame_idx] = np.abs(ds_k).sum()
                s_sq_per_frame[frame_idx] = np.square(ds_k).sum()
                # Convert Voigt stress error to virial/atom (eV/atom) for direct comparison with DeePMD-kit
                vol_k = abs(float(np.linalg.det(data.cells[frame_idx])))
                nat_k = int(data.sizes[frame_idx])
                # Full 9-component virial error from 6-component symmetric Voigt: [xx, yy, zz, yz, xz, xy]
                dw9 = -vol_k * np.array([ds_k[0], ds_k[5], ds_k[4], ds_k[5], ds_k[1], ds_k[3], ds_k[4], ds_k[3], ds_k[2]]) / nat_k
                v_abs_per_frame[frame_idx] = np.abs(dw9).sum()
                v_sq_per_frame[frame_idx] = np.square(dw9).sum()
        del energy, forces, stress

    def summarize(mask: np.ndarray) -> dict:
        idx = np.flatnonzero(mask)
        res = {
            "n_frames": int(len(idx)),
            "e_mae_meV_atom": float(1e3 * np.mean(np.abs(e_err[idx]))),
            "e_rmse_meV_atom": float(1e3 * np.sqrt(np.mean(e_err[idx] ** 2))),
            "f_mae_meV_A": float(1e3 * f_abs_per_frame[idx].sum() / f_cnt_per_frame[idx].sum()),
            "f_rmse_meV_A": float(1e3 * np.sqrt(f_sq_per_frame[idx].sum() / f_cnt_per_frame[idx].sum())),
        }
        smask = mask & has_s
        sidx = np.flatnonzero(smask)
        if len(sidx) > 0:
            s_mae_ev = float(s_abs_per_frame[sidx].sum() / (len(sidx) * 6))
            s_rmse_ev = float(np.sqrt(s_sq_per_frame[sidx].sum() / (len(sidx) * 6)))
            res["s_mae_meV_A3"] = 1e3 * s_mae_ev
            res["s_rmse_meV_A3"] = 1e3 * s_rmse_ev
            res["s_mae_GPa"] = EV_A3_TO_GPA * s_mae_ev
            res["s_rmse_GPa"] = EV_A3_TO_GPA * s_rmse_ev
            res["v_mae_meV_atom"] = float(1e3 * v_abs_per_frame[sidx].sum() / (len(sidx) * 9))
            res["v_rmse_meV_atom"] = float(1e3 * np.sqrt(v_sq_per_frame[sidx].sum() / (len(sidx) * 9)))
        return res

    out = {"all": summarize(np.ones(n_frames, dtype=bool))}
    uniq = sorted(set(sys_names.tolist()))
    if len(uniq) > 1 and len(uniq) <= 10:
        for u in uniq:
            out[u] = summarize(sys_names == u)

    if getattr(model, "physical_lr", None) is not None and hasattr(model.physical_lr, "sog"):
        k = model.physical_lr.sog.kernel
        out["sog_kernel"] = {
            "amplitudes_invA": [round(float(x), 6) for x in k.amplitude.detach().cpu().tolist()],
            "widths_A": [round(float(x), 4) for x in k.widths().detach().cpu().tolist()],
        }
    out["n_params"] = int(sum(p.numel() for p in model.parameters()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["h2o_scan0", "lgps_pbe", "lgps_pbesol"])
    ap.add_argument("--variant", required=True, choices=["sr", "sog"])
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.02)
    ap.add_argument("--batch-atoms", type=int, default=2048)
    ap.add_argument("--energy-weight", type=float, default=20.0)
    ap.add_argument("--force-weight", type=float, default=1.0)
    ap.add_argument("--stress-weight", type=float, default=None)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    ds_dir = DATA_ROOT / args.dataset
    out_dir = OUT_ROOT / f"{args.dataset}_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.variant == "sog":
        if not (INIT_SOG_DIR / "weights.safetensors").exists():
            attach_sog_to_checkpoint(
                BASE_MAT_FLASH,
                INIT_SOG_DIR,
                sog_r_cut=6.0,
                sog_n_channels=1,
                sog_n_gaussian=7,
                sog_trainable_kernel=True,
                sog_charge_neutral=True,
                sog_charge_hidden=(64, 64),
                seed=args.seed,
            )
        start_weights = str(INIT_SOG_DIR)
    else:
        start_weights = str(BASE_MAT_FLASH)

    if args.stress_weight is not None:
        sw = float(args.stress_weight)
    else:
        sw = 0.0 if args.dataset == "h2o_scan0" else 10.0

    t0 = time.perf_counter()
    summary = hyff.finetune(
        weights=start_weights,
        train=str(ds_dir / "train.npz"),
        valid=str(ds_dir / "val.npz"),
        output=str(out_dir),
        epochs=args.epochs,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_fraction=0.05,
        batch_atoms=args.batch_atoms,
        energy_weight=args.energy_weight,
        force_weight=args.force_weight,
        stress_weight=sw,
        refit_element_energies=True,
        ema_decay=args.ema_decay,
        clip_grad_norm=10.0,
        seed=args.seed,
        resume=args.resume,
    )
    train_s = time.perf_counter() - t0

    best_dir = Path(summary["best"])
    test_metrics = evaluate_test_split(best_dir, ds_dir / "test.npz", batch_atoms=args.batch_atoms)
    report = {
        "framework": "hyff",
        "base_model": "mat-flash",
        "dataset": args.dataset,
        "variant": args.variant,
        "charge_hidden": [64, 64] if args.variant == "sog" else None,
        "epochs": args.epochs,
        "best_epoch": summary["best_epoch"],
        "train_wall_s": round(train_s, 1),
        "best_weights": str(best_dir),
        "test_metrics": test_metrics,
    }
    (out_dir / "test_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== TEST REPORT [{args.dataset} / hyff-{args.variant}] ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
