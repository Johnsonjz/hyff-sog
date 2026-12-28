"""End-to-end acceptance script: HyFF (mat-flash) + SOG 2.0 training on H2O-SCAN0 DFT
and real LAMMPS NVE + NPT molecular dynamics using the CUDA-graphed FastEngine (1F+1B).

Usage::

    source /root/code/sog_h20/env_h20.sh
    export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
    unset OMP_NUM_THREADS
    python examples/hyff_sog_train_and_lammps.py --output /tmp/hyff_sog_acceptance
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

import hyff
from hyff.lammps import HyFFLAMMPSDriver
from hyff.models.sog_lr import attach_sog_to_checkpoint
from hyff.registry import resolve


def load_h2o_scan0_npz(
    data_root: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    n_train: int = 200,
    n_valid: int = 40,
    seed: int = 0,
) -> tuple[pathlib.Path, pathlib.Path, dict]:
    """Pack real H2O-SCAN0 periodic liquid water DFT frames into HyFF .npz files."""
    sets = sorted(data_root.rglob("set.000"))
    if not sets:
        raise FileNotFoundError(f"No set.000 directories under {data_root}")

    rng = np.random.default_rng(seed)
    pos_all, num_all, eng_all, frc_all, box_all, vir_all = [], [], [], [], [], []
    z_lookup = {"O": 8, "H": 1}
    need = n_train + n_valid

    for sdir in sets:
        parent = sdir.parent
        tmap = (parent / "type_map.raw").read_text().split()
        raw_types = np.loadtxt(parent / "type.raw", dtype=np.int64)
        z_frame = np.array([z_lookup[tmap[t]] for t in raw_types], dtype=np.int64)
        n_at = len(z_frame)
        c = np.load(sdir / "coord.npy").reshape(-1, n_at, 3).astype(np.float64)
        b = np.load(sdir / "box.npy").reshape(-1, 3, 3).astype(np.float64)
        e = np.load(sdir / "energy.npy").reshape(-1).astype(np.float64)
        f = np.load(sdir / "force.npy").reshape(-1, n_at, 3).astype(np.float64)
        v = np.load(sdir / "virial.npy").reshape(-1, 3, 3).astype(np.float64)
        take = min(len(e), max(1, (need - len(eng_all))))
        stride = max(1, len(e) // take)
        sel = np.arange(0, len(e), stride)[:take]
        for idx in sel:
            pos_all.append(c[idx])
            num_all.append(z_frame)
            eng_all.append(e[idx])
            frc_all.append(f[idx])
            box_all.append(b[idx])
            vir_all.append(v[idx])
        if len(eng_all) >= need:
            break

    total = len(eng_all)
    perm = rng.permutation(total)
    train_idx = perm[:n_train]
    valid_idx = perm[n_train : n_train + n_valid]

    def _write_npz(path: pathlib.Path, indices: np.ndarray) -> None:
        sizes = np.array([len(num_all[i]) for i in indices], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        np.savez(
            path,
            positions=np.concatenate([pos_all[i] for i in indices], axis=0),
            numbers=np.concatenate([num_all[i] for i in indices], axis=0),
            offsets=offsets,
            energies=np.array([eng_all[i] for i in indices], dtype=np.float64),
            forces=np.concatenate([frc_all[i] for i in indices], axis=0),
            cells=np.stack([box_all[i] for i in indices], axis=0),
            virials=np.stack([vir_all[i] for i in indices], axis=0),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "h2o_scan0_train.npz"
    valid_path = out_dir / "h2o_scan0_valid.npz"
    _write_npz(train_path, train_idx)
    _write_npz(valid_path, valid_idx)
    sample_idx = int(valid_idx[0])
    sample = dict(
        positions=pos_all[sample_idx].copy(),
        numbers=num_all[sample_idx].copy(),
        cell=box_all[sample_idx].copy(),
        energy=float(eng_all[sample_idx]),
        forces=frc_all[sample_idx].copy(),
        virial=vir_all[sample_idx].copy(),
    )
    return train_path, valid_path, sample


def _write_lammps_data(path: pathlib.Path, pos: np.ndarray, numbers: np.ndarray, cell: np.ndarray) -> None:
    """Write orthogonal/triclinic LAMMPS atomic data file (type 1 = O, type 2 = H)."""
    lx, ly, lz = float(cell[0, 0]), float(cell[1, 1]), float(cell[2, 2])
    xy, xz, yz = float(cell[1, 0]), float(cell[2, 0]), float(cell[2, 1])
    triclinic = abs(xy) > 1e-10 or abs(xz) > 1e-10 or abs(yz) > 1e-10
    lines = [
        "H2O-SCAN0 periodic water box for HyFF+SOG LAMMPS acceptance",
        "",
        f"{len(numbers)} atoms",
        "2 atom types",
        "",
        f"0.0 {lx:.10f} xlo xhi",
        f"0.0 {ly:.10f} ylo yhi",
        f"0.0 {lz:.10f} zlo zhi",
    ]
    if triclinic:
        lines.append(f"{xy:.10f} {xz:.10f} {yz:.10f} xy xz yz")
    lines += [
        "",
        "Masses",
        "",
        "1 15.9994",
        "2 1.00794",
        "",
        "Atoms # atomic",
        "",
    ]
    for i, (r, z) in enumerate(zip(pos, numbers), start=1):
        atype = 1 if int(z) == 8 else 2
        lines.append(f"{i} {atype} {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}")
    path.write_text("\n".join(lines) + "\n")


def run_lammps_md(
    weights_dir: pathlib.Path,
    sample: dict,
    out_dir: pathlib.Path,
    *,
    ensemble: str,
    steps: int = 200,
    timestep_ps: float = 0.0005,
    temperature_K: float = 300.0,
) -> dict:
    """Run real LAMMPS NVE or NPT MD with HyFFLAMMPSDriver backed by FastEngine + SOG 2.0."""
    import lammps
    lammps.__version__ = 0  # Allow using system-built OpenMPI/Kokkos liblammps.so
    from lammps import lammps as Lmp

    out_dir.mkdir(parents=True, exist_ok=True)
    data_file = out_dir / f"water_{ensemble}.data"
    log_file = out_dir / f"lammps_{ensemble}.log"
    _write_lammps_data(data_file, sample["positions"], sample["numbers"], sample["cell"])

    lmp = Lmp(cmdargs=["-screen", "none", "-log", str(log_file)])
    if ensemble == "nve":
        integrator = "fix             int all nve"
    elif ensemble == "npt":
        integrator = (
            f"fix             int all npt temp {temperature_K} {temperature_K} 0.05 "
            "iso 1.0 1.0 0.5"
        )
    else:
        raise ValueError(ensemble)

    lmp.commands_string(f"""
units           metal
dimension       3
boundary        p p p
atom_style      atomic
read_data       {data_file}

pair_style      zero 1.0 nocoeff
pair_coeff      * *
neighbor        0.3 bin
neigh_modify    every 1 delay 1000000 check no

fix             hyff all external pf/callback 1 1
fix_modify      hyff energy yes virial yes
{integrator}
velocity        all create {temperature_K} 20261228 mom yes rot no

thermo          10
thermo_style    custom step temp pe ke etotal press vol density
timestep        {timestep_ps}
""")

    trace_step, trace_T, trace_pe, trace_ke, trace_etot, trace_P, trace_vol, trace_rho = (
        [] for _ in range(8)
    )
    with HyFFLAMMPSDriver(
        None, {1: 8, 2: 1}, weights=str(weights_dir), device="cuda", engine="auto"
    ) as driver:
        lmp.set_fix_external_callback("hyff", driver.callback, lmp)
        # 5 warmup steps (includes Triton compile + CUDA graph capture)
        lmp.command("run 5")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        block = 10
        n_blocks = steps // block
        for b in range(n_blocks):
            lmp.command(f"run {block} pre no post no")
            trace_step.append(int(lmp.get_thermo("step")))
            trace_T.append(float(lmp.get_thermo("temp")))
            trace_pe.append(float(lmp.get_thermo("pe")))
            trace_ke.append(float(lmp.get_thermo("ke")))
            trace_etot.append(float(lmp.get_thermo("etotal")))
            trace_P.append(float(lmp.get_thermo("press")))
            trace_vol.append(float(lmp.get_thermo("vol")))
            trace_rho.append(float(lmp.get_thermo("density")))
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        used_fast = driver._fast is not None
        engine_kind = None if driver._fast is None else driver._fast.engine
        graph_captured = (
            driver._fast is not None
            and getattr(driver._fast._made["engine"]._inner, "_sg", None) is not None
            and bool(driver._fast._made["engine"]._inner._sg["graphs"])
        )
    lmp.close()

    n_atoms = len(sample["numbers"])
    etot = np.asarray(trace_etot, dtype=np.float64)
    times_ps = (np.asarray(trace_step, dtype=np.float64) - trace_step[0]) * timestep_ps
    etot_mev = (etot - etot[0]) * (1000.0 / n_atoms)
    if len(times_ps) > 1:
        tc = times_ps - times_ps.mean()
        drift_mev_atom_ps = float(np.dot(tc, etot_mev - etot_mev.mean()) / np.dot(tc, tc))
        detrended_std_mev_atom = float((etot_mev - drift_mev_atom_ps * times_ps).std())
    else:
        drift_mev_atom_ps = 0.0
        detrended_std_mev_atom = 0.0

    return dict(
        ensemble=ensemble,
        lammps_version=20260331,
        steps=int(n_blocks * block),
        timestep_fs=float(timestep_ps * 1000.0),
        used_fast_engine=bool(used_fast),
        engine_kind=engine_kind,
        cuda_graph_captured=bool(graph_captured),
        ms_per_step=float(1000.0 * elapsed_s / (n_blocks * block)),
        temp_mean_K=float(np.mean(trace_T)),
        temp_range_K=[float(np.min(trace_T)), float(np.max(trace_T))],
        etot_drift_meV_atom_ps=drift_mev_atom_ps,
        etot_detrended_std_meV_atom=detrended_std_mev_atom,
        press_mean_bar=float(np.mean(trace_P)),
        vol_start_end_A3=[float(trace_vol[0]), float(trace_vol[-1])],
        density_mean_g_cm3=float(np.mean(trace_rho)),
        density_range_g_cm3=[float(np.min(trace_rho)), float(np.max(trace_rho))],
        finite=bool(np.isfinite(etot).all() and np.isfinite(trace_T).all() and np.isfinite(trace_vol).all()),
        log_file=str(log_file),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/root/code/sog_h20/data_scan0")
    parser.add_argument("--output", default="/tmp/hyff_sog_acceptance")
    parser.add_argument("--n-train", type=int, default=200)
    parser.add_argument("--n-valid", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--md-steps", type=int, default=200)
    parser.add_argument("--skip-train", action="store_true", help="Reuse existing finetune/best checkpoint")
    args = parser.parse_args()

    out = pathlib.Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print("[1/5] Preparing H2O-SCAN0 periodic liquid water DFT dataset...", flush=True)
    train_npz, valid_npz, sample = load_h2o_scan0_npz(
        pathlib.Path(args.data_root), out / "data", n_train=args.n_train, n_valid=args.n_valid
    )

    print("[2/5] Attaching SOG 2.0 real-space head onto pretrained mat-flash...", flush=True)
    base = resolve("mat-flash")
    init_ckpt = attach_sog_to_checkpoint(
        base.weights,
        out / "init_mat_flash_sog",
        sog_r_cut=6.0,
        sog_n_channels=1,
        sog_n_gaussian=7,
        sog_trainable_kernel=True,
        sog_charge_neutral=True,
        seed=0,
    )

    if args.skip_train and (out / "finetune" / "best").is_dir():
        print("[3/5] Reusing existing fine-tuned checkpoint...", flush=True)
        summary = json.loads((out / "finetune" / "finetune.json").read_text())
    else:
        print(f"[3/5] Running hyff.finetune ({args.epochs} epochs, E+F+stress loss) on H20 GPU...", flush=True)
        summary = hyff.finetune(
            weights=str(init_ckpt),
            train=str(train_npz),
            valid=str(valid_npz),
            output=str(out / "finetune"),
            epochs=args.epochs,
            lr=args.lr,
            energy_weight=10.0,
            force_weight=1.0,
            stress_weight=10.0,
            batch_atoms=768,
            device="cuda",
        )
    best_ckpt = pathlib.Path(summary["best"])

    print("[4/5] Verifying learned SOG kernel, latent charges, and Eager vs FastEngine 1F+1B parity...", flush=True)
    eager = hyff.load(weights=str(best_ckpt), device="cuda")
    model = eager._potential.model
    kernel = model.physical_lr.sog.kernel
    amp = kernel.amplitude.detach().cpu().numpy().tolist()
    sig = torch.exp(kernel.log_width).detach().cpu().numpy().tolist()

    # Inspect latent charges & parity on held-out water frame
    e_eg, f_eg, s_eg = eager.energy_forces_stress(sample["positions"], sample["numbers"], sample["cell"], voigt=True)
    with hyff.create_engine(
        None, sample["positions"], sample["numbers"], sample["cell"], weights=str(best_ckpt), precision="fp32"
    ) as eng:
        for _ in range(3):
            e_fa, f_fa, s_fa = eng.energy_forces_stress(sample["positions"], voigt=True)
        # Grab latent charges from FastEngine
        inner = eng._made["engine"]._inner
        pos_t = torch.as_tensor(sample["positions"], dtype=torch.float32, device="cuda")
        with torch.no_grad():
            e_sr_t, q_raw_t = inner._sr_q_forward(pos_t, inner.cell)
        q_np = (q_raw_t[:, 0] - q_raw_t[:, 0].mean()).cpu().numpy()
        q_o = float(q_np[sample["numbers"] == 8].mean())
        q_h = float(q_np[sample["numbers"] == 1].mean())
        e_lr_val = float(e_fa - e_sr_t.item())

    parity = dict(
        energy_diff_eV=float(abs(e_fa - e_eg)),
        force_max_diff_eV_A=float(np.max(np.abs(f_fa - f_eg))),
        stress_max_diff_eV_A3=float(np.max(np.abs(s_fa - s_eg))),
        e_lr_eV=e_lr_val,
        q_mean_O=q_o,
        q_mean_H=q_h,
        q_rms=float(np.sqrt(np.mean(q_np ** 2))),
        kernel_amplitude=amp,
        kernel_sigma_A=sig,
    )
    print(f"  Parity: dE={parity['energy_diff_eV']:.2e} eV, dF_max={parity['force_max_diff_eV_A']:.2e} eV/A, "
          f"dS_max={parity['stress_max_diff_eV_A3']:.2e} eV/A^3", flush=True)
    print(f"  Learned SOG: E_lr={e_lr_val:.4f} eV, <q_O>={q_o:+.4f}, <q_H>={q_h:+.4f}, q_rms={parity['q_rms']:.4f}",
          flush=True)

    print(f"[5/5] Running real LAMMPS NVE ({args.md_steps} steps) and NPT ({args.md_steps} steps) MD...", flush=True)
    nve = run_lammps_md(best_ckpt, sample, out / "lammps_nve", ensemble="nve", steps=args.md_steps)
    print(f"  LAMMPS NVE: {nve['ms_per_step']:.2f} ms/step, graph={nve['cuda_graph_captured']}, "
          f"T_mean={nve['temp_mean_K']:.1f} K, Etot drift={nve['etot_drift_meV_atom_ps']:+.4f} meV/atom/ps, "
          f"std={nve['etot_detrended_std_meV_atom']:.4f} meV/atom", flush=True)

    npt = run_lammps_md(best_ckpt, sample, out / "lammps_npt", ensemble="npt", steps=args.md_steps)
    print(f"  LAMMPS NPT: {npt['ms_per_step']:.2f} ms/step, graph={npt['cuda_graph_captured']}, "
          f"T_mean={npt['temp_mean_K']:.1f} K, rho_mean={npt['density_mean_g_cm3']:.4f} g/cm^3, "
          f"vol={npt['vol_start_end_A3'][0]:.1f}->{npt['vol_start_end_A3'][1]:.1f} A^3", flush=True)

    report = dict(
        train_epoch0_valid=summary["history"][0]["valid"],
        train_best_epoch=summary["best_epoch"],
        train_best_valid=summary["history"][summary["best_epoch"]]["valid"],
        best_checkpoint=str(best_ckpt),
        parity=parity,
        lammps_nve=nve,
        lammps_npt=npt,
    )
    (out / "acceptance_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[DONE] Report saved to {out / 'acceptance_report.json'}", flush=True)


if __name__ == "__main__":
    main()
