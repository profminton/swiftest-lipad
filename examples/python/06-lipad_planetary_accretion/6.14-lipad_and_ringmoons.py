r"""
A Debris Disk Around a Ringed Mars: LIPAD and Ringmoons Together
================================================================

Extensions stack: one SyMBA run can carry both LIPAD and Ringmoons. Here a disk of debris, such as a giant impact might
leave around Mars, orbits a planet that already has a ring. LIPAD follows the debris as tracers, each standing for many
planetesimals of one size; Ringmoons follows the ring and the small moons, or *seeds*, that grow from it. Where the two
meet they hand material to each other:

* A tracer whose orbit lies inside the outer edge of the ring's grid is handed to Ringmoons by the size of its
  planetesimals. Planetesimals no larger than the ring particles, or any inside the rigid Roche limit, where only
  aggregates held together by their strength survive, become ring material. Larger ones gather into one seed with the
  tracer's mass.
* Seeds heavy enough to be followed as bodies, those handed over as well as those the ring spawns at its outer edge,
  become bodies again, which LIPAD takes as single, coherent planetesimals of their own size rather than as swarms, so
  Ringmoons leaves them bodies. A seed inside a body's feeding zone runs into it, through the run's collision model.

The known answer this example checks is conservation. Each hand-off moves mass, energy and angular momentum between
reservoirs that the run tracks in different ways: bodies in SyMBA, the ring as a surface density, seeds by their
semimajor axes and masses. The mass of Mars, the bodies, the ring and the seeds together must not change, and the energy
and angular momentum that the run does not account for, after the changes it books (the ring's viscous dissipation,
material that falls on Mars, collisions, and the hand-offs themselves), must stay at the level of the integration's own
error.
"""

import tempfile

import astropy.units as u
import awkward as ak
import matplotlib.pyplot as plt
import numpy as np

import swiftest

# %%
# Mars, its Ring and the Debris
# -----------------------------
# Mars's mass and radius are the units of mass and distance, and the unit of time is the day. The ring of 25 cm
# particles of density 1500 kg/m³ has a surface density of 1800 kg/m² out to the fluid Roche limit, about 3.4 Mars
# radii, and its grid reaches out to 4 Mars radii, the edge inside which Ringmoons takes in debris.
mars = swiftest.get_solar_system_body("Mars")
mars_mass = u.def_unit("M_Mars", mars["mass"] * u.kg)
mars_radius = u.def_unit("R_Mars", mars["radius"] * u.m)
workdir = tempfile.TemporaryDirectory()
sim = swiftest.Simulation(
    simdir=workdir.name, extensions=["lipad", "ringmoons"], MU=mars_mass, DU=mars_radius, TU="d", verbose=False
)
sim.add_solar_system_body("Mars", align_to_central_body_rotation=True)

grid_edge = 4.0
particle_radius = 0.25 * u.m
sim.ringmoons.set_parameter(
    conversions=True,  # seeds and bodies turn into each other
    nbins=32,
    r_outer=grid_edge,
    particle_radius=particle_radius,
    particle_density=1500.0 * u.kg / u.m**3,
)
sim.add_ring(mass_distribution={"type": "powerlaw", "sigma0": 1800 * u.kg / u.m**2, "alpha": 0.0})
sim.lipad.set_parameter(rmin_disk=1.0, rmax_disk=20.0)

# %%
# The debris disk is 100 tracers on nearly circular orbits between 1.3 and 8 Mars radii, each of one billionth of a Mars
# mass, about 6% of the mass of Phobos. Their planetesimals range from 3 cm to 300 m in radius, so some are finer than
# the ring particles and some are coarser.
rng = np.random.default_rng(7)
ntracer = 100
names = [f"Debris{k:03d}" for k in range(ntracer)]
a = rng.uniform(1.3, 8.0, ntracer)
radius_ps = 10 ** rng.uniform(np.log10(0.03), np.log10(300.0), ntracer) * u.m
m_tracer = 1e-9
sim.add_body(
    name=names,
    a=a,
    e=rng.uniform(0.0, 0.02, ntracer),
    inc=rng.uniform(0.0, 1.0, ntracer),  # degrees
    capom=rng.uniform(0.0, 360.0, ntracer),
    omega=rng.uniform(0.0, 360.0, ntracer),
    capm=rng.uniform(0.0, 360.0, ntracer),
    mass=np.full(ntracer, m_tracer),
    radius=np.full(ntracer, 1e-5),
    radius_ps=radius_ps,
    rot=np.zeros((ntracer, 3)),
    Ip=np.full((ntracer, 3), 0.4),
)

# Tracers are lighter than gmtiny. Seeds heavier than minimum_fragment_gmass become bodies, so even the light moons that
# the ring spawns at its edge do.
gm_mars = sim.init_cond["Gmass"].sel(name="Mars").item()
sim.set_parameter(gmtiny=1e-8 * gm_mars, minimum_fragment_gmass=1e-14 * gm_mars, seed=12345)

# %%
# Ten Days
# --------
# The run takes ten-minute steps for ten days, about forty orbits at the ring's edge, and a few seconds.
sim.run(tstop=10.0, dt=10 * u.min, tstep_out=0.25)

# %%
# Where the debris went
# ---------------------
# Each piece of debris that is still a body at the end is either a LIPAD tracer outside the ring or, inside it, a
# moonlet that its planetesimals gathered into and that has swept up other material since. The rest became ring material
# or ran into a moonlet.
data = sim.to_xarray("data").transpose("time", "name", ...)
final = data.isel(time=-1)
alive = np.isfinite(final.rh.sel(name=names, space="x").values)
inside = a < grid_edge
rho_mars = 1.0 / (4.0 / 3.0 * np.pi)
rho_p = sim.ringmoons.get_parameter("particle_density")["RINGMOONS_PARTICLE_DENSITY"]
rigid_roche = 1.44 * (rho_mars / rho_p) ** (1 / 3)
fine = (radius_ps <= particle_radius) | (a < rigid_roche)
print(f"Rigid Roche limit {rigid_roche:.2f} Mars radii")
print(f"Debris outside the ring: {np.sum(~inside)}, all still LIPAD tracers: {np.all(alive[~inside])}")
n_fine, n_coarse = np.sum(inside & fine), np.sum(inside & ~fine)
print(f"Debris inside the ring: {n_fine} fine or inside the rigid Roche limit, {n_coarse} coarse")
spawned = np.isfinite(final.rh.sel(space="x").values) & ~np.isin(final.name.values, [*names, "Mars"])
print(f"Moonlets inside the ring: {np.sum(alive & inside)} from the debris, {np.sum(spawned)} spawned by the ring")

# %%
# Every piece of fine debris is gone. Coarse debris is gone too where it ran into a moonlet that grew from its
# neighbors.
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
r_ps = radius_ps.to_value(u.m)
groups = {
    "LIPAD tracer": (~inside, "o", "0.5"),
    "moonlet": (inside & alive, "*", "#257de0"),
    "ring material": (inside & fine & ~alive, "v", "#c1440e"),
    "ran into a moonlet": (inside & ~fine & ~alive, "x", "#2a9d3c"),
}
for label, (pick, marker, color) in groups.items():
    ax.scatter(a[pick], r_ps[pick], marker=marker, color=color, s=40 if marker == "*" else 18, label=label)
ax.axvline(rigid_roche, color="0.4", ls="--", lw=1)
ax.axvline(grid_edge, color="0.4", ls=":", lw=1)
ax.axhline(particle_radius.to_value(u.m), xmax=(grid_edge - 1.0) / 7.5, color="0.4", ls="-.", lw=1)
ax.text(rigid_roche, 400, " rigid Roche limit", fontsize=8, color="0.3")
ax.text(grid_edge, 400, " edge of the ring grid", fontsize=8, color="0.3")
ax.text(1.05, 0.3, "ring particles", fontsize=8, color="0.3")
ax.set(xscale="linear", yscale="log", xlim=(1.0, 8.5), ylim=(0.02, 1000))
ax.set(xlabel="Initial semimajor axis (Mars radii)", ylabel="Planetesimal radius (m)")
ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)

# %%
# The Budgets Close
# -----------------
# The mass each reservoir gained or lost is in units of one tracer's mass. Bodies' masses are taken from the G times
# mass that the run integrates. The moonlets inside the ring sweep up ring material: nearly all that the ring loses
# ends up in them, and a little falls on Mars.
mass = data.Gmass.values / sim.GU
present = np.isfinite(data.rh.sel(space="x").values)
ring_mass = swiftest.visualize.ring_mass(sim)
seed_mass = ak.to_numpy(ak.sum(sim.frames.seed.mass, axis=1))
held = {
    "Mars": mass[:, list(data.name.values).index("Mars")],
    "bodies": np.sum(np.where(present & (data.particle_type.values != swiftest.CB_TYPE_NAME), mass, 0.0), axis=1),
    "ring": ring_mass,
    "seeds": seed_mass,
}
change = {k: (v - v[0]) / m_tracer for k, v in held.items()}
total = sum(change.values())
for k, v in change.items():
    print(f"{k:>6}: {v[-1]:+10.3f} tracer masses")
print(f" total: {total[-1]:+10.2e} tracer masses")

# %%
# The energy the run does not account for, relative to its total, is the integration error, about :math:`10^{-12}`
# over these ten days, and the angular momentum it does not account for is at round-off.
errors = sim.conservation_errors()
print(f"Largest unaccounted energy {np.max(np.abs(errors.energy_numerical.values)):.1e} of the total")
print(f"Largest unaccounted angular momentum {np.max(np.abs(errors.angular_momentum.values)):.1e} of the total")

time = data.time.values
fig, (ax_mass, ax_err) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, layout="constrained")
colors = {"Mars": "#c1440e", "bodies": "#257de0", "ring": "#e3a21a", "seeds": "#2a9d3c"}
for k, v in change.items():
    ax_mass.plot(time, v, color=colors[k], lw=2, label=k)
ax_mass.plot(time, total, color="k", lw=1, ls="--", label="total")
ax_mass.axhline(0.0, color="0.7", lw=0.5, zorder=0)
ax_mass.set(ylabel="Change in mass (tracer masses)")
ax_mass.legend(frameon=False, ncol=5, fontsize=8)
tiny = np.finfo(float).tiny
ax_err.semilogy(errors.time, np.abs(errors.energy_numerical) + tiny, color="#7b3fa0", lw=2, label="energy")
ax_err.semilogy(errors.time, np.abs(errors.angular_momentum) + tiny, color="#257de0", lw=2, label="angular momentum")
ax_err.set(xlabel="Time (days)", ylabel="Unaccounted change / total", ylim=(1e-18, 1e-10))
ax_err.legend(frameon=False, fontsize=8)
for ax in (ax_mass, ax_err):
    ax.spines[["top", "right"]].set_visible(False)

plt.show()
workdir.cleanup()
