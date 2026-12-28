"""
Copyright 2026 - The Minton Group at Purdue University.

This file is part of Swiftest.
Swiftest is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

The Python interface of the LIPAD extension: Simulation(extensions=["lipad"]), sim.lipad, and the planetesimal size
of each body in add_body and in the output.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("pyarrow")

import swiftest  # noqa: E402
from swiftest import io  # noqa: E402
from swiftest.lipad import LIPAD_SETTINGS  # noqa: E402

GMTINY = 1e-9 * 4 * np.pi**2  # G * 1e-9 solar masses, in AU^3 / y^2


def _sim(simdir: Path, **kwargs) -> swiftest.Simulation:
    sim = swiftest.Simulation(
        simdir=simdir,
        integrator="symba",
        extensions=["lipad"],
        tstop=0.5,
        dt=0.01,
        istep_out=10,
        gmtiny=GMTINY,
        verbose=False,
        **kwargs,
    )
    sim.clean()
    sim.add_solar_system_body("Sun")
    sim.add_body(name="E1", a=1.0, mass=3e-6, radius=4e-5)
    return sim


def test_lipad_set_parameter_writes_keys(tmp_path):
    """sim.lipad.set_parameter and mass_embryo land in the parameter file, typed. A file name keeps its case."""
    sim = _sim(tmp_path / "sim")
    sim.lipad.set_parameter(nstat_ratio="4")
    sim.lipad.set_parameter(gas_density0=1e-9, fragmentation=False, dust="discard", mass_embryo=1e-7, gen_file="Gen.in")
    assert sim.param["LIPAD_NSTAT_RATIO"] == 4
    assert sim.param["LIPAD_GMEMBRYO"] == pytest.approx(sim.GU * 1e-7)
    assert sim.param["LIPAD_DUST"] == "DISCARD"
    sim.save()
    # The settings are listed under the extension, without their prefix, as in Simulation(extensions={"lipad": {...}})
    block = yaml.safe_load((sim.simdir / "param.yaml").read_text())["extensions"]["lipad"]
    assert block["fragmentation"] is False
    assert float(block["gas_density0"]) == pytest.approx(1e-9)
    assert block["gen_file"] == "Gen.in"

    # Read back as an existing run: the integrator and every LIPAD value come back with their types
    again = swiftest.Simulation(simdir=sim.simdir, read_param=True, verbose=False)
    assert again.integrator == "symba"
    assert list(again.extensions) == ["lipad"]
    assert again.lipad.get_parameter() == sim.lipad.get_parameter()


def test_lipad_set_parameter_rejects_bad_values(tmp_path):
    sim = _sim(tmp_path / "sim")
    with pytest.raises(ValueError, match="LIPAD_DUST"):
        sim.lipad.set_parameter(dust="keep")
    with pytest.raises(ValueError, match="mass_embryo or gmembryo"):
        sim.lipad.set_parameter(mass_embryo=1e-7, gmembryo=1e-6)


def test_every_setting_has_a_key():
    """The table of settings covers each key the Fortran reader accepts, and nothing else."""
    src = Path(__file__).parents[1] / "src" / "lipad" / "lipad_util.f90"
    if not src.is_file():
        pytest.skip("The Fortran source is not in this copy of the tests")
    fortran_keys = set()
    for line in src.read_text().splitlines():
        line = line.strip()
        if line.startswith('case("LIPAD_'):
            fortran_keys.add(line.split('"')[1])
    assert {key for key, _, _ in LIPAD_SETTINGS.values()} == fortran_keys


def test_planetesimal_sizes_round_trip(tmp_path):
    """radius_ps given to add_body reaches the integrator, and mass_ps and radius_ps come back in the output."""
    sim = _sim(tmp_path / "sim")
    sim.lipad.set_parameter(nstat_ratio=3, mass_embryo=1e-7)
    sim.add_body(
        name=["T1", "T2"],
        a=[1.2, 1.4],
        e=[0.01, 0.02],
        mass=[2e-10, 2e-10],
        radius=[1e-7, 1e-7],
        radius_ps=[1e-10, np.nan],
    )
    sim.run()

    out = swiftest.Simulation(simdir=sim.simdir, read_data=True, verbose=False)
    assert out.integrator == "symba"
    assert "lipad" in out.extensions
    data = out.to_xarray("data")
    rps = data["radius_ps"].sel(name="T1").values
    assert np.allclose(rps, 1e-10, rtol=1e-14)
    # A tracer given no size stands for one planetesimal, so its planetesimal mass is the tracer's mass
    assert np.allclose(data["mass_ps"].sel(name="T2").values, 2e-10, rtol=1e-12)
    # An embryo is its own planetesimal
    assert np.allclose(data["mass_ps"].sel(name="E1").values, 3e-6, rtol=1e-12)
    # T1's planetesimal mass follows from its radius at the default density, 3000 kg/m^3
    density = 3000.0 * out.DU2M**3 / out.MU2KG
    assert data["mass_ps"].sel(name="T1").values[0] == pytest.approx(4 / 3 * np.pi * 1e-30 * density, rel=1e-12)


def test_lipad_in_yaml_extensions_block(tmp_path):
    """LIPAD is an entry of the param.yaml extensions block, beside Ringmoons, and round-trips through write_param."""
    text = (
        "time: {tstop: 1.0, dt: 0.01}\n"
        "extensions:\n"
        "  lipad:\n"
        "    rmin_disk: 0.8\n"
        "    nstat_ratio: 4\n"
        "  ringmoons: {conversions: true}\n"
    )
    (tmp_path / "param.yaml").write_text(text)
    param = io.read_yaml_param(tmp_path / "param.yaml", {}, verbose=False)
    assert param["LIPAD"] is True
    assert param["LIPAD_RMIN_DISK"] == "0.8"  # typed by the extension when a Simulation reads the file
    assert param["RINGMOONS"] is True
    (tmp_path / "param.yaml").write_text("extensions:\n  lipad: {}\n  ringmoons: false\n")
    param = io.read_yaml_param(tmp_path / "param.yaml", {}, verbose=False)
    assert param["LIPAD"] is True
    assert param["RINGMOONS"] is False

    sim = swiftest.Simulation(simdir=tmp_path / "sim", integrator="symba", extensions={"lipad": {"rmin_disk": 0.8}}, verbose=False)
    sim.write_param(verbose=False)
    written = yaml.safe_load((tmp_path / "sim" / "param.yaml").read_text())
    assert written["extensions"] == {"lipad": {"rmin_disk": 0.8}}
