"""GPU acceptance tests for HyFF v1.5 Flash + SOG 2.0 long-range integration."""
from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest
import torch

import hyff
from hyff.models.sog_lr import attach_sog_to_checkpoint
from hyff.registry import resolve


def _make_water_box(n_mol: int = 8, L: float = 12.2, triclinic: bool = False):
    """Build a small periodic water box from H2O-SCAN0 or synthetic geometry."""
    scan0 = pathlib.Path("/root/code/sog_h20/data_scan0/data_scan0/data1/set.000")
    if scan0.is_dir() and n_mol == 64:
        pos = np.load(scan0 / "coord.npy")[0].reshape(-1, 3).astype(np.float64)
        cell = np.load(scan0 / "box.npy")[0].reshape(3, 3).astype(np.float64)
        types = np.loadtxt(scan0.parent / "type.raw", dtype=int)
        tmap = (scan0.parent / "type_map.raw").read_text().split()
        z_map = {"O": 8, "H": 1}
        nums = np.array([z_map[tmap[t]] for t in types], dtype=np.int64)
        if triclinic:
            cell = cell.copy()
            cell[1, 0] += 0.35
            cell[2, 0] -= 0.25
            cell[2, 1] += 0.20
        return pos, nums, cell

    rng = np.random.default_rng(42)
    cell = np.diag([L, L, L]).astype(np.float64)
    if triclinic:
        cell[1, 0] = 0.6
        cell[2, 0] = -0.4
        cell[2, 1] = 0.5
    pos_list, z_list = [], []
    grid = int(np.ceil(n_mol ** (1 / 3)))
    idx = 0
    for ix in range(grid):
        for iy in range(grid):
            for iz in range(grid):
                if idx >= n_mol:
                    break
                frac = (np.array([ix, iy, iz]) + 0.5 + rng.uniform(-0.08, 0.08, 3)) / grid
                o = frac @ cell
                h1 = o + np.array([0.96, 0.0, 0.0])
                h2 = o + np.array([-0.24, 0.93, 0.0])
                pos_list.extend([o, h1, h2])
                z_list.extend([8, 1, 1])
                idx += 1
    return np.asarray(pos_list, dtype=np.float64), np.asarray(z_list, dtype=np.int64), cell


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("triclinic", [False, True])
def test_hyff_sog_fd_and_fast_engine_parity(tmp_path, triclinic):
    base = resolve("mat-flash")
    ckpt = attach_sog_to_checkpoint(base.weights, tmp_path / "mat_flash_sog", seed=7)

    # Boost charge_mlp output weight slightly so E_lr is O(1 eV) and strongly tested
    from safetensors.torch import load_file, save_file
    from hyff.weights import sha256
    import json
    st = load_file(str(ckpt / "weights.safetensors"))
    st["physical_lr.charge_mlp.2.weight"] = st["physical_lr.charge_mlp.2.weight"] * 5.0
    save_file(st, str(ckpt / "weights.safetensors"))
    cfg = json.loads((ckpt / "weights.json").read_text())
    cfg["weights_sha256"] = sha256(ckpt / "weights.safetensors")
    (ckpt / "weights.json").write_text(json.dumps(cfg, indent=1) + "\n")

    pos, nums, cell = _make_water_box(n_mol=8, L=10.5, triclinic=triclinic)

    eager = hyff.load(weights=ckpt, device="cuda")
    e_eg, f_eg, s_eg = eager.energy_forces_stress(pos, nums, cell, voigt=True)

    # 1. Central FD check on eager model (force & stress; FP32 backbone uses eps=1e-3)
    eps_r = 1e-3
    f_fd = np.zeros_like(f_eg)
    for i in range(4):
        for a in range(3):
            p_p = pos.copy(); p_p[i, a] += eps_r
            p_m = pos.copy(); p_m[i, a] -= eps_r
            ep, _ = eager.energy_forces(p_p, nums, cell)
            em, _ = eager.energy_forces(p_m, nums, cell)
            f_fd[i, a] = -(ep - em) / (2.0 * eps_r)
    assert np.max(np.abs(f_eg[:4] - f_fd[:4])) < 2e-3, f"eager force FD err: {np.max(np.abs(f_eg[:4] - f_fd[:4]))}"

    eps_h = 1e-3
    vol = abs(float(np.linalg.det(cell)))
    s_fd = np.zeros(6, dtype=np.float64)
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    for k, (a, b) in enumerate(pairs):
        def _eval_strain(delta):
            E_mat = np.zeros((3, 3), dtype=np.float64)
            if a == b:
                E_mat[a, a] = delta
            else:
                E_mat[a, b] = 0.5 * delta
                E_mat[b, a] = 0.5 * delta
            I_E = np.eye(3) + E_mat
            e_val, _ = eager.energy_forces(pos @ I_E, nums, cell @ I_E)
            return e_val
        s_fd[k] = (_eval_strain(eps_h) - _eval_strain(-eps_h)) / (2.0 * eps_h * vol)
    assert np.max(np.abs(s_eg - s_fd)) < 5e-4, f"eager stress FD err: {np.max(np.abs(s_eg - s_fd))}"

    # 2. FastEngine 1F+1B parity with eager (including CUDA Graph Capture + Replay!)
    with hyff.create_engine(None, pos, nums, cell, weights=ckpt, precision="fp32") as eng:
        assert eng.engine == "v15_flash"
        # Call 3 times: 2 warmups + 3rd triggers CUDA graph capture & replay on 4th
        for step in range(4):
            e_fa, f_fa, s_fa = eng.energy_forces_stress(pos, voigt=True)
        assert abs(e_fa - e_eg) < 2e-3, f"energy mismatch: fast={e_fa} eager={e_eg}"
        assert np.max(np.abs(f_fa - f_eg)) < 2e-3, f"force mismatch: {np.max(np.abs(f_fa - f_eg))}"
        assert np.max(np.abs(s_fa - s_eg)) < 2e-4, f"stress mismatch: {np.max(np.abs(s_fa - s_eg))}"

        # 3. NPT in-place cell mutation + CUDA Graph Replay (within same mesh bucket)
        cell_npt = cell * 1.003
        pos_npt = pos * 1.003
        e_fa2, f_fa2, s_fa2 = eng.energy_forces_stress(pos_npt, cell=cell_npt, voigt=True)
        e_eg2, f_eg2, s_eg2 = eager.energy_forces_stress(pos_npt, nums, cell_npt, voigt=True)
        assert abs(e_fa2 - e_eg2) < 2e-3, f"NPT replay energy mismatch: {abs(e_fa2 - e_eg2)}"
        assert np.max(np.abs(f_fa2 - f_eg2)) < 2e-3, f"NPT replay force mismatch: {np.max(np.abs(f_fa2 - f_eg2))}"
        assert np.max(np.abs(s_fa2 - s_eg2)) < 2e-4, f"NPT replay stress mismatch: {np.max(np.abs(s_fa2 - s_eg2))}"

        # 4. Larger cell jump crossing mesh-size bucket -> automatic recapture
        cell_big = cell * 1.15
        pos_big = pos * 1.15
        e_fa3, f_fa3, s_fa3 = eng.energy_forces_stress(pos_big, cell=cell_big, voigt=True)
        e_eg3, f_eg3, s_eg3 = eager.energy_forces_stress(pos_big, nums, cell_big, voigt=True)
        assert abs(e_fa3 - e_eg3) < 2e-3
        assert np.max(np.abs(f_fa3 - f_eg3)) < 2e-3
        assert np.max(np.abs(s_fa3 - s_eg3)) < 2e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hyff_sog_nonperiodic_direct_sum_parity(tmp_path):
    base = resolve("mat-flash")
    ckpt = attach_sog_to_checkpoint(base.weights, tmp_path / "mat_flash_sog_mol", seed=3)
    pos, nums, _ = _make_water_box(n_mol=4, L=9.0, triclinic=False)

    eager = hyff.load(weights=ckpt, device="cuda")
    e_eg, f_eg = eager.energy_forces(pos, nums, cell=None)

    with hyff.create_engine(None, pos, nums, cell=None, weights=ckpt, precision="fp32") as eng:
        for _ in range(3):
            e_fa, f_fa = eng.energy_forces(pos)
        assert abs(e_fa - e_eg) < 2e-3
        assert np.max(np.abs(f_fa - f_eg)) < 2e-3
