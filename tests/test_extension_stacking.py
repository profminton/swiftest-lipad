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
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest

import swiftest
from swiftest.extensions import Extension

MARS_UNITS = {"MU2KG": 6.4171e23, "DU2M": 3.3895e6, "TU": "yr"}
SPIN = 360.0 * 365.25 / 1.025957  # Mars's rotation rate, degrees / yr


def _ring_settings(sim: swiftest.Simulation) -> dict:
    """A grid of 32 bins out to 4 Mars radii, of 25 cm particles."""
    return {"nbins": 32, "r_outer": 4.0, "particle_radius": 0.25 * sim.M2DU, "particle_density": 1500.0 * sim.KG2MU / sim.M2DU**3}


def _stacked_sim(simdir: Path, tstop: float = 0.01) -> swiftest.Simulation:
    """Mars with a light ring, under SyMBA with LIPAD and Ringmoons (with conversions) stacked, in Mars units."""
    sim = swiftest.Simulation(
        simdir=simdir,
        integrator="symba",
        extensions=["lipad", "ringmoons"],
        **MARS_UNITS,
        tstop=tstop,
        dt=1e-4,
        tstep_out=tstop / 4,
        tide_model="CONSTANT_Q",
        verbose=False,
    )
    sim.clean()
    sim.lipad.set_parameter(rmin_disk=5.0, rmax_disk=20.0, verbose=False)
    sim.ringmoons.set_parameter(conversions=True, verbose=False, **_ring_settings(sim))
    sim.add_body(name="Mars", mass=1.0, radius=1.0, rh=[0, 0, 0], vh=[0, 0, 0], rot=[0, 0, SPIN], Ip=[0.366] * 3, k2=0.164, Q=99.5)
    sim.add_ring(mass_distribution={"type": "powerlaw", "sigma0": 1e-12 * sim.KG2MU / sim.M2DU**2, "alpha": 0.0, "edge": 4.0})
    return sim


def _run(sim: swiftest.Simulation) -> None:
    gm = sim.init_cond["Gmass"].values.ravel()[0]
    sim.set_parameter(minimum_fragment_gmass=1e-8 * gm, gmtiny=1e-12 * gm, seed=1, verbose=False)
    sim.run()


def _final_bodies(sim: swiftest.Simulation) -> set[str]:
    """The names of the central and massive bodies in the last output frame. Seeds have a mass but no position."""
    final = sim.to_xarray("data").isel(time=-1)
    body = np.isfinite(final.rh.sel(space="x").values) | (final.particle_type.values == swiftest.CB_TYPE_NAME)
    return {str(n) for n, m, b in zip(final.name.values, final.mass.values, body, strict=True) if b and np.isfinite(m)}


def _final_seeds(simdir: Path, min_mass: float) -> pa.RecordBatch:
    """The seeds of the last output frame heavier than min_mass (a nearly massless ring spawns seeds of ~1e-22)."""
    out = simdir / "data.swiftest"
    with pa.OSFile(str(out / "frames.arrows"), "rb") as src:
        frames = pa_ipc.open_stream(src).read_all()
    with pa.OSFile(str(out / "seed_states.arrows"), "rb") as src:
        seeds = pa_ipc.open_stream(src).read_all()
    offset = frames["seed_offset"][-1].as_py()
    nseed = frames["nseed"][-1].as_py()
    batch = seeds.slice(offset, nseed).combine_chunks().to_batches()[0] if nseed > 0 else seeds.slice(0, 0)
    return batch.filter(pa.compute.greater(batch["mass"], min_mass))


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
    settings, LIPAD's tracers outside the ring stay bodies, and the numerical energy error stays at round-off over a
    short run.
    """
    sim = _stacked_sim(tmp_path / "sim")
    sim.add_body(name="Moon", a=6.0, e=0.0, inc=0.0, mass=1e-8, radius=3e-3, rot=[0, 0, 0], Ip=[0.4] * 3)
    sim.add_body(
        name=["T1", "T2"],
        a=[7.0, 8.0],
        e=[0.01, 0.02],
        mass=[1e-13, 1e-13],
        radius=[1e-5, 1e-5],
        radius_ps=[10.0 * sim.M2DU] * 2,
        rot=[[0, 0, 0]] * 2,
        Ip=[[0.4] * 3] * 2,
    )
    _run(sim)

    # The tracers are swarms of 10 m planetesimals outside the ring, so Ringmoons leaves them alone though they are far
    # lighter than a fragment
    assert _final_bodies(sim) == {"Mars", "Moon", "T1", "T2"}
    assert _final_seeds(sim.simdir, min_mass=1e-15).num_rows == 0

    streams = {p.name for p in (sim.simdir / "data.swiftest").glob("*.arrows")}
    assert {"lipad_state.arrows", "ring_states.arrows", "seed_states.arrows"} <= streams

    out = swiftest.Simulation(simdir=sim.simdir, read_param=True, read_data=True, verbose=False)
    assert out.integrator == "symba"
    assert list(out.extensions) == ["lipad", "ringmoons"]
    assert out.lipad.get_parameter("rmin_disk") == {"LIPAD_RMIN_DISK": 5.0}
    assert out.ringmoons.get_parameter("nbins", "conversions") == {"RINGMOONS_NBINS": 32, "RINGMOONS_CONVERSIONS": True}
    dE = out.to_xarray("data")["dE_numerical"].values
    assert np.all(np.abs(dE[np.isfinite(dE)]) < 1e-12)


def test_tracers_enter_the_ring_by_planetesimal_size(tmp_path: Path):
    """
    A LIPAD tracer is a swarm of planetesimals of radius radius_ps, so Ringmoons takes it in by their size rather than
    by its total mass: inside the rigid Roche limit (about 1.74 Mars radii for 1500 kg/m^3 ring particles) it becomes
    ring material, between the limit and the ring's outer edge (4 Mars radii) it becomes ring material if its
    planetesimals are no larger than the ring's 25 cm particles, and otherwise one seed with the tracer's mass.
    """
    sim = _stacked_sim(tmp_path / "sim", tstop=0.002)
    m = 1e-13
    sim.add_body(
        name=["Inside", "Fine", "Coarse", "Outside"],
        a=[1.3, 2.5, 3.0, 7.0],
        e=[0.0] * 4,
        mass=[m] * 4,
        radius=[1e-5] * 4,
        radius_ps=[100.0 * sim.M2DU, 0.1 * sim.M2DU, 100.0 * sim.M2DU, 100.0 * sim.M2DU],
        rot=[[0, 0, 0]] * 4,
        Ip=[[0.4] * 3] * 4,
    )
    _run(sim)

    assert _final_bodies(sim) == {"Mars", "Outside"}
    seeds = _final_seeds(sim.simdir, min_mass=1e-15)
    assert seeds.num_rows == 1
    np.testing.assert_allclose(seeds["mass"].to_numpy(), [m], rtol=1e-12)
    assert abs(seeds["a"].to_numpy()[0] - 3.0) < 0.01


def test_bodies_ringmoons_makes_are_single_planetesimals(tmp_path: Path):
    """
    Seeds that the ring spawns turn into bodies, here lighter than GMTINY. LIPAD takes each of them as a tracer of one
    planetesimal of its own size, as it does a tracer given no size, rather than as dust of no size. Such a tracer is one
    coherent body, not a swarm, so Ringmoons keeps it a body rather than turning it back into a seed.
    """
    sim = _stacked_sim(tmp_path / "sim", tstop=40 * 1e-4)
    sim.ring["sigma"] = sim.ring.sigma * 0.0 + 1.05e5 * 2 / 115.7181 * sim.KG2MU / sim.M2DU**2
    gm = sim.init_cond["Gmass"].values.ravel()[0]
    sim.set_parameter(minimum_fragment_gmass=1e-14 * gm, gmtiny=1e-3 * gm, seed=12345, verbose=False)
    sim.run()

    data = sim.to_xarray("data")
    names = sorted(n for n in _final_bodies(sim) if n.startswith("Seed"))
    assert names
    made = data.sel(name=names).transpose("time", "name", ...)
    present = np.isfinite(made.rh.sel(space="x").values)
    # Each stays a body from the first frame it appears in
    for k in range(len(names)):
        first = np.argmax(present[:, k])
        assert np.all(present[first:, k])
    gmass = made.Gmass.values[present]
    assert np.all(gmass < 1e-3 * gm)
    np.testing.assert_allclose(made.mass_ps.values[present], made.mass.values[present], rtol=1e-12)
    np.testing.assert_allclose(made.radius_ps.values[present], made.radius.values[present], rtol=1e-12)
