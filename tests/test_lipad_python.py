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
from swiftest.lipad import LipadExtension  # noqa: E402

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
    with pytest.raises(ValueError, match="dust must be one of"):
        sim.lipad.set_parameter(dust="keep")
    with pytest.raises(ValueError, match="mass_embryo or gmembryo"):
        sim.lipad.set_parameter(mass_embryo=1e-7, gmembryo=1e-6)


def test_lipad_settings_take_quantities(tmp_path):
    """Settings with units take astropy Quantities, converted to the simulation's units (AU, y, solar masses here)."""
    u = pytest.importorskip("astropy.units")
    from astropy import constants

    sim = _sim(tmp_path / "sim")
    out = sim.lipad.set_parameter(
        gas_density0=1e-9 * u.g / u.cm**3,
        rmax_disk=9.0e12 * u.m,
        radius_dust=30 * u.um,
        gas_tdecay=1 * u.Myr,
        qstar_b=0.5 * u.erg * u.cm**3 / u.g**2,
        mass_embryo=0.01 * u.M_earth,
        nbin_s=30,
    )
    expected = {
        "LIPAD_GAS_DENSITY0": (1e-9 * u.g / u.cm**3).to_value(u.Msun / u.au**3),
        "LIPAD_RMAX_DISK": (9.0e12 * u.m).to_value(u.au),
        "LIPAD_RADIUS_DUST": (30 * u.um).to_value(u.au),
        "LIPAD_GAS_TDECAY": 1e6,
        "LIPAD_QSTAR_B": (0.5 * u.erg * u.cm**3 / u.g**2).to_value(u.au**5 / u.Msun / u.yr**2),
        "LIPAD_GMEMBRYO": (constants.G * 0.01 * u.M_earth).to_value(u.au**3 / u.yr**2),
    }
    for key, value in expected.items():
        assert out[key] == pytest.approx(value, rel=1e-12), key
    assert out["LIPAD_NBIN_S"] == 30
    with pytest.raises(ValueError):
        sim.lipad.set_parameter(rmax_disk=1 * u.s)  # wrong dimension
    # A plain mass_embryo is in the simulation's mass unit
    assert sim.lipad.set_parameter(mass_embryo=1e-7)["LIPAD_GMEMBRYO"] == pytest.approx(sim.GU * 1e-7)


def test_lipad_values_follow_the_units(tmp_path):
    """The planetesimal sizes of add_body take Quantities, and rescale_units converts them and the settings."""
    u = pytest.importorskip("astropy.units")
    sim = _sim(tmp_path / "sim")
    sim.lipad.set_parameter(rmax_disk=60 * u.au, density_ps=2 * u.g / u.cm**3)
    sim.add_body(name="T", a=1.5, mass=1e-12, radius=1e-9, mass_ps=1e18 * u.kg, radius_ps=10 * u.km)
    tracer = sim.init_cond.isel(time=0).sel(name="T")
    assert tracer.mass_ps.item() == pytest.approx((1e18 * u.kg).to_value(u.Msun), rel=1e-12)
    assert tracer.radius_ps.item() == pytest.approx((10 * u.km).to_value(u.au), rel=1e-12)
    sim.rescale_units(MU="kg", DU="m", TU="s")
    tracer = sim.init_cond.isel(time=0).sel(name="T")
    assert tracer.mass_ps.item() == pytest.approx(1e18, rel=1e-12)
    assert tracer.radius_ps.item() == pytest.approx(1e4, rel=1e-12)
    assert sim.param["LIPAD_RMAX_DISK"] == pytest.approx((60 * u.au).to_value(u.m), rel=1e-12)
    assert sim.param["LIPAD_DENSITY_PS"] == pytest.approx(2000.0, rel=1e-12)


def test_lipad_reads_fortran_exponents(tmp_path):
    """A LIPAD value written as 1.5D-3 in the parameter file is read as a number."""
    sim = _sim(tmp_path / "sim")
    sim.lipad.set_parameter(radius_dust=2e-12)
    sim.save()
    param_file = sim.simdir / "param.yaml"
    text = param_file.read_text()
    lines = [line for line in text.splitlines() if line.strip().startswith("radius_dust:")]
    assert len(lines) == 1, text
    param_file.write_text(text.replace(lines[0], lines[0].split(":")[0] + ": 1.5D-12"))
    again = swiftest.Simulation(simdir=sim.simdir, read_param=True, verbose=False)
    assert again.param["LIPAD_RADIUS_DUST"] == pytest.approx(1.5e-12)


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
    assert {p.key for p in LipadExtension.settings().values()} == fortran_keys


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
