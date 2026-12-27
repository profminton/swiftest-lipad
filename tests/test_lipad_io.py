"""
Copyright 2026 - The Minton Group at Purdue University.

This file is part of Swiftest.
Swiftest is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

Input and output of the LIPAD extension: the LIPAD_* parameter keys, and the planetesimal size of each body
(mass_ps and radius_ps in pl_states.arrows).
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pa_ipc = pytest.importorskip("pyarrow.ipc")

import swiftest  # noqa: E402
import swiftest.io as sw_io  # noqa: E402

GMTINY = 1e-9 * 4 * np.pi**2  # G * 1e-9 solar masses, in AU^3 / y^2
NTRACER = 6


def _read(path: Path):
    with pa.OSFile(str(path), "rb") as src:
        return pa_ipc.open_stream(src).read_all()


def _write(path: Path, table) -> None:
    with pa.OSFile(str(path), "wb") as sink, pa_ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)


def _patch(param: Path, updates: dict[str, str]) -> None:
    """Replace or add keys of a parameter file, param.yaml or a classic one; an empty value removes the key."""
    if param.suffix == ".yaml":
        values = sw_io.read_yaml_param(param, {}, verbose=False)
        for key, val in updates.items():
            if val == "":
                values.pop(key.upper(), None)
            else:
                values[key.upper()] = val
        sw_io.write_yaml_param(values, param)
        return
    keep = [ln for ln in param.read_text().splitlines() if not (ln.split()[:1] and ln.split()[0].upper() in updates)]
    keep += [f"{key:<32} {val}" for key, val in updates.items() if val != ""]
    param.write_text("\n".join(keep) + "\n")


def _run(simdir: Path, param_file: str) -> subprocess.CompletedProcess:
    # The driver stops the process it runs in on an error, so run it in its own
    code = f"from swiftest.core import driver; driver('symba', '{param_file}', 'QUIET')"
    return subprocess.run([sys.executable, "-c", code], cwd=simdir, capture_output=True, text=True, timeout=600)


@pytest.fixture
def lipad_sim(tmp_path: Path) -> tuple[Path, dict[str, float]]:
    """Two embryos and six tracers. T0-T2 have mass_ps, T3 has radius_ps, T4-T5 have no size in the initial conditions."""
    simdir = tmp_path / "sim"
    sim = swiftest.Simulation(
        simdir=simdir,
        integrator="symba",
        extensions=["lipad"],
        tstop=2.0,
        dt=0.01,
        istep_out=50,
        dump_cadence=2,
        compute_conservation_values=True,
        gmtiny=GMTINY,
        seed=[4, 2],  # the statistical operators draw deviates keyed on SEED, which is random if not set
    )
    sim.clean()
    sim.add_solar_system_body("Sun")
    sim.add_body(
        name=["E1", "E2"],
        a=[1.0, 1.6],
        e=[0.02, 0.05],
        inc=[0.5, 1.0],
        capom=[0.0, 40.0],
        omega=[10.0, 80.0],
        capm=[0.0, 200.0],
        mass=[3e-6, 1e-6],
        radius=[4e-5, 3e-5],
    )
    rng = np.random.default_rng(1)
    sim.add_body(
        name=[f"T{i}" for i in range(NTRACER)],
        a=rng.uniform(0.8, 1.8, NTRACER),
        e=rng.uniform(0, 0.1, NTRACER),
        inc=rng.uniform(0, 2, NTRACER),
        capom=rng.uniform(0, 360, NTRACER),
        omega=rng.uniform(0, 360, NTRACER),
        capm=rng.uniform(0, 360, NTRACER),
        mass=np.full(NTRACER, 2e-10),
        radius=np.full(NTRACER, 1e-7),
    )
    sim.save()

    ic_dir = simdir / "init_cond.swiftest"
    ic_bodies = _read(ic_dir / "bodies.arrows")
    names = dict(zip(ic_bodies["id"].to_pylist(), ic_bodies["name"].to_pylist(), strict=True))
    states = _read(ic_dir / "pl_states.arrows")
    mass_ps = np.zeros(states.num_rows)
    radius_ps = np.zeros(states.num_rows)
    given = {}
    for i, pid in enumerate(states["id"].to_pylist()):
        name = names[pid]
        if name in ("T0", "T1", "T2"):
            mass_ps[i] = given[name] = 1e-20 * (1 + int(name[1]))
        elif name == "T3":
            radius_ps[i] = given[name] = 5e-10
    _write(
        ic_dir / "pl_states.arrows",
        states.append_column("mass_ps", pa.array(mass_ps)).append_column("radius_ps", pa.array(radius_ps)),
    )
    _patch(
        simdir / "param.yaml",
        {"LIPAD_RADIUS_PS_INIT": "3e-10", "LIPAD_GMEMBRYO": "4e-7", "LIPAD_NSTAT_RATIO": "4", "LIPAD_FRAGMENTATION": "F"},
    )
    return simdir, given


def test_planetesimal_sizes_and_keys(lipad_sim):
    """Sizes from the initial conditions are kept, missing ones use LIPAD_RADIUS_PS_INIT, and restarts keep the keys."""
    simdir, given = lipad_sim
    run = _run(simdir, "param.yaml")
    assert run.returncode == 0, run.stdout + run.stderr

    out = simdir / "data.swiftest"
    states = _read(out / "pl_states.arrows")
    # The planetesimal size follows the standard columns, then the migration state of sub-embryos (migration is on by
    # default): its count, acceleration, and history of LIPAD_MIGRATION_NAVG rates
    cols = states.column_names
    k = cols.index("mass_ps")
    assert cols[k : k + 4] == ["mass_ps", "radius_ps", "migr_count", "migr_accel"]
    assert cols[k + 4 :] == [f"migr_dadt_{n}" for n in range(1, 16)]
    bodies = _read(out / "bodies.arrows")
    names = dict(zip(bodies["id"].to_pylist(), bodies["name"].to_pylist(), strict=True))
    first = states.slice(0, _read(out / "frames.arrows")["npl"][0].as_py())
    rows = {
        names[i]: (m, r)
        for i, m, r in zip(first["id"].to_pylist(), first["mass_ps"].to_pylist(), first["radius_ps"].to_pylist(), strict=True)
    }
    for name in ("T0", "T1", "T2"):
        assert rows[name][0] == given[name]
    assert rows["T3"][1] == pytest.approx(given["T3"], rel=1e-14)
    assert rows["T4"][1] == pytest.approx(3e-10, rel=1e-14)
    assert rows["T5"][1] == pytest.approx(3e-10, rel=1e-14)
    # Embryos are one body: their planetesimal is the body itself
    gmass = dict(zip(first["id"].to_pylist(), first["mass"].to_pylist(), strict=True))
    for pid, name in names.items():
        if name in ("E1", "E2"):
            assert rows[name][0] == gmass[pid]

    restart = (simdir / "data.swiftest" / "param.resolved.in").read_text().split()
    for key in ("LIPAD_RADIUS_PS_INIT", "LIPAD_GMEMBRYO", "LIPAD_NSTAT_RATIO", "LIPAD_FRAGMENTATION"):
        assert key in restart


def test_restart_is_bitwise(lipad_sim, tmp_path):
    """A restart reads mass_ps and radius_ps back, so the split run matches the continuous one bit for bit."""
    full, _ = lipad_sim
    part = tmp_path / "part"
    shutil.copytree(full, part)
    assert _run(full, "param.yaml").returncode == 0
    _patch(part / "param.yaml", {"TSTOP": "1.0"})
    assert _run(part, "param.yaml").returncode == 0
    _patch(part / "param.yaml", {"TSTOP": "2.0", "RESTART": "T"})
    run = _run(part, "param.yaml")
    assert run.returncode == 0, run.stdout + run.stderr

    assert _read(part / "data.swiftest" / "pl_states.arrows").equals(_read(full / "data.swiftest" / "pl_states.arrows"))
    full_te = _read(full / "data.swiftest" / "conservation.arrows")["TE"]
    assert _read(part / "data.swiftest" / "conservation.arrows")["TE"].equals(full_te)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"LIPAD_GMEMBRY0": "1e-7"}, "Unknown LIPAD parameter: LIPAD_GMEMBRY0"),
        ({"LIPAD_QSTAR_Q0": "1.0"}, "must be given in pairs"),
        ({"LIPAD_NSTAT_RATIO": "0"}, "must be at least 1"),
        ({"LIPAD_FRAGMENTATION": "maybe"}, "Invalid value for LIPAD parameter LIPAD_FRAGMENTATION"),
    ],
)
def test_bad_keys_stop_the_run(lipad_sim, updates, message):
    """A misspelled key or an invalid value stops the run instead of being silently ignored."""
    simdir, _ = lipad_sim
    _patch(simdir / "param.yaml", updates)
    run = _run(simdir, "param.yaml")
    assert run.returncode != 0
    assert message in " ".join((run.stdout + run.stderr).split())


def test_status_report_counts_classes(lipad_sim):
    """The status table in swiftest.log has a column for each LIPAD class, which together hold every massive body."""
    simdir, _ = lipad_sim
    result = _run(simdir, "param.yaml")
    assert result.returncode == 0, result.stdout + result.stderr

    header, rows = None, []
    for line in (simdir / "swiftest.log").read_text().splitlines():
        fields = line.split()
        if line.lstrip().startswith("time ("):
            header = ["time"] + fields[2:]
        elif header is not None and len(fields) == len(header) and fields[1].endswith("%"):
            rows.append(dict(zip(header, fields, strict=True)))
    assert header[2:9] == ["pl", "plm", "tp", "embryos", "sub-embryos", "tracers", "dust"]
    assert len(rows) == 5
    for row in rows:
        classes = sum(int(row[name]) for name in ("embryos", "sub-embryos", "tracers", "dust"))
        assert classes == int(row["pl"])
    assert (int(rows[0]["embryos"]), int(rows[0]["tracers"])) == (2, NTRACER)
