"""
Copyright 2026 - David Minton.

This file is part of Swiftest.
Swiftest is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

Extensions enabled by name (#216): Simulation(extensions=...), add_extension and remove_extension, sim.<name> for an
enabled extension, and LIPAD and Ringmoons stacked on one SyMBA run.
"""

from pathlib import Path

import numpy as np
import pytest

import swiftest
from swiftest.extensions import Extension

MARS_UNITS = {"MU2KG": 6.4171e23, "DU2M": 3.3895e6, "TU": "yr"}
SPIN = 360.0 * 365.25 / 1.025957  # Mars's rotation rate, degrees / yr


def _ring_settings(sim: swiftest.Simulation) -> dict:
    """A grid of 32 bins out to 4 Mars radii, of 25 cm particles."""
    return {"nbins": 32, "r_outer": 4.0, "particle_radius": 0.25 * sim.M2DU, "particle_density": 1500.0 * sim.KG2MU / sim.M2DU**3}


def test_registered():
    assert {"lipad", "ringmoons"} <= set(Extension.available())


def test_list_and_dict_forms(tmp_path):
    """A list enables extensions by name; a dict also sets their parameters."""
    sim = swiftest.Simulation(simdir=tmp_path / "a", integrator="symba", extensions=["lipad", "ringmoons"], verbose=False)
    assert list(sim.extensions) == ["lipad", "ringmoons"]
    assert sim.param["LIPAD"] is True
    assert sim.param["RINGMOONS"] is True
    sim.lipad.set_parameter(rmin_disk=0.8, verbose=False)
    assert sim.lipad.get_parameter("rmin_disk") == {"LIPAD_RMIN_DISK": 0.8}

    sim2 = swiftest.Simulation(
        simdir=tmp_path / "b",
        integrator="symba",
        extensions={"lipad": {"rmin_disk": 0.8, "verbose": False}, "ringmoons": {"conversions": True, "verbose": False}},
        verbose=False,
    )
    assert sim2.lipad.get_parameter("rmin_disk") == {"LIPAD_RMIN_DISK": 0.8}
    assert sim2.ringmoons.get_parameter("conversions") == {"RINGMOONS_CONVERSIONS": True}


def test_add_and_remove(tmp_path):
    sim = swiftest.Simulation(simdir=tmp_path / "sim", integrator="symba", verbose=False)
    assert sim.extensions == {}
    with pytest.raises(AttributeError, match="add_extension"):
        sim.lipad  # noqa: B018 (the attribute access is the test)
    sim.add_extension("lipad", nstat_ratio=4, verbose=False)
    assert sim.param["LIPAD_NSTAT_RATIO"] == 4
    sim.remove_extension("lipad")
    assert "LIPAD" not in sim.param
    assert "LIPAD_NSTAT_RATIO" not in sim.param
    with pytest.raises(KeyError, match="Available extensions"):
        sim.add_extension("nonesuch")
    with pytest.raises(TypeError, match="Unknown LIPAD parameter"):
        sim.add_extension("lipad", rmin_disc=0.8)


def test_integrator_must_be_compatible(tmp_path):
    with pytest.raises(ValueError, match="lipad extension needs"):
        swiftest.Simulation(simdir=tmp_path / "a", integrator="whm", extensions=["lipad"], verbose=False)
    sim = swiftest.Simulation(simdir=tmp_path / "b", integrator="symba", extensions=["lipad"], verbose=False)
    with pytest.raises(ValueError, match="lipad extension needs"):
        sim.integrator = "whm"


def test_lipad_and_ringmoons_stack_on_symba(tmp_path: Path):
    """Both add-ons ride on one SyMBA run: both write their streams, the run reads back with both enabled and their
    settings, and the numerical energy error stays at round-off over a short run.
    """
    sim = swiftest.Simulation(
        simdir=tmp_path / "sim",
        integrator="symba",
        extensions=["lipad", "ringmoons"],
        **MARS_UNITS,
        tstop=0.01,
        dt=1e-4,
        tstep_out=0.0025,
        tide_model="CONSTANT_Q",
        verbose=False,
    )
    sim.clean()
    sim.lipad.set_parameter(rmin_disk=5.0, rmax_disk=20.0, verbose=False)
    sim.ringmoons.set_parameter(conversions=True, verbose=False, **_ring_settings(sim))
    sim.add_body(name="Mars", mass=1.0, radius=1.0, rh=[0, 0, 0], vh=[0, 0, 0], rot=[0, 0, SPIN], Ip=[0.366] * 3, k2=0.164, Q=99.5)
    sim.add_ring(mass_distribution={"type": "powerlaw", "sigma0": 1e-12 * sim.KG2MU / sim.M2DU**2, "alpha": 0.0, "edge": 4.0})
    sim.add_body(name="Moon", a=6.0, e=0.0, inc=0.0, mass=1e-8, radius=3e-3, rot=[0, 0, 0], Ip=[0.4] * 3)
    sim.add_body(
        name=["T1", "T2"],
        a=[7.0, 8.0],
        e=[0.01, 0.02],
        mass=[1e-13, 1e-13],
        radius=[1e-5, 1e-5],
        rot=[[0, 0, 0]] * 2,
        Ip=[[0.4] * 3] * 2,
    )
    gm = sim.init_cond["Gmass"].values.ravel()[0]
    sim.set_parameter(minimum_fragment_gmass=1e-8 * gm, gmtiny=1e-12 * gm, seed=1, verbose=False)
    sim.run()

    streams = {p.name for p in (sim.simdir / "data.swiftest").glob("*.arrows")}
    assert {"lipad_state.arrows", "ring_states.arrows", "seed_states.arrows"} <= streams

    out = swiftest.Simulation(simdir=sim.simdir, read_param=True, read_data=True, verbose=False)
    assert out.integrator == "symba"
    assert list(out.extensions) == ["lipad", "ringmoons"]
    assert out.lipad.get_parameter("rmin_disk") == {"LIPAD_RMIN_DISK": 5.0}
    assert out.ringmoons.get_parameter("nbins", "conversions") == {"RINGMOONS_NBINS": 32, "RINGMOONS_CONVERSIONS": True}
    dE = out.to_xarray("data")["dE_numerical"].values
    assert np.all(np.abs(dE[np.isfinite(dE)]) < 1e-12)
