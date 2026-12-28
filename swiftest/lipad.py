"""
Copyright 2026 - The Minton Group at Purdue University.

This file is part of Swiftest.
Swiftest is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

The LIPAD extension to SyMBA, a reimplementation of LIPAD, the Lagrangian Integrator for Planetary Accretion and
Dynamics of Levison, Duncan & Thommes (2012, AJ 144, 119). Importing this module (``swiftest`` does) registers it::

    sim = swiftest.Simulation(integrator="symba", extensions=["lipad"])
    sim.lipad.set_parameter(gas_density0=1e-9, mass_embryo=1e-7)

Each setting is one ``LIPAD_*`` key of the parameter file. :meth:`LipadExtension.settings` gives, for each keyword
argument of :meth:`LipadExtension.set_parameter`, its key, type and units. Values are astropy Quantities, or plain numbers in the
simulation's units::

    import astropy.units as u

    sim.lipad.set_parameter(gas_density0=1e-9 * u.g / u.cm**3, mass_embryo=0.01 * u.M_earth, rmax_disk=60 * u.au)
"""

from __future__ import annotations

import re
from typing import Any

from . import units
from ._params import Parameter
from .extensions import Extension, setting

#: The settings of the LIPAD extension: one ``LIPAD_*`` key of the parameter file each, named in
#: :meth:`LipadExtension.set_parameter` by the key without its prefix, in lower case, with its type and units.
_SETTINGS: tuple[Parameter, ...] = (
    setting(
        "gmembryo",
        "float",
        "G*mass at or above which a body is a full embryo (default 100 GMTINY)",
        units="DU**3 / TU**2",
    ),
    setting(
        "density_ps",
        "float",
        "Bulk density of the planetesimals of tracers (default 3000 kg/m^3)",
        units="MU / DU**3",
    ),
    setting(
        "radius_ps_init",
        "float",
        "Planetesimal radius of tracers given no size of their own (default: one planetesimal per tracer)",
        units="DU",
    ),
    setting(
        "radius_frag_min",
        "float",
        "Smallest fragment radius; smaller planetesimals are dust (default 1 m)",
        units="DU",
    ),
    setting("radius_dust", "float", "Planetesimal radius of dust tracers (default 30 micron)", units="DU"),
    setting("nstat_ratio", "int", "N-body steps per statistical step (default 3)"),
    setting("nbin_r", "int", "Radial bins of the disk field (default 1000)"),
    setting("nbin_s", "int", "Size bins of the disk field (default 30)"),
    setting("rmin_disk", "float", "Inner edge of the disk field (default 0.5 AU)", units="DU"),
    setting("rmax_disk", "float", "Outer edge of the disk field (default 60 AU)", units="DU"),
    setting("isolation_ch", "float", "Isolation spacing, in mutual Hill radii"),
    setting(
        "dynfric_ntracer_min",
        "int",
        "Fewest tracers a size bin needs in an annulus to exert dynamical friction on sub-embryos (default 3)",
    ),
    setting(
        "isolation_nbin",
        "int",
        "Odd number of annuli, centered on each, over which the isolation criterion counts planetesimals (default 5)",
    ),
    setting(
        "qstar_q0",
        "float",
        "Strength coefficient of Q*_D (specific energy); give with qstar_alpha",
        units="DU**2 / TU**2",
    ),
    setting("qstar_alpha", "float", "Strength exponent of Q*_D; give with qstar_q0"),
    setting(
        "qstar_b",
        "float",
        "Gravity coefficient of Q*_D (specific energy per density); give with qstar_beta",
        units="DU**5 / (MU * TU**2)",
    ),
    setting("qstar_beta", "float", "Gravity exponent of Q*_D; give with qstar_b"),
    setting("qstar_radius_ref", "float", "Reference radius of the Q*_D power laws (default 1 cm)", units="DU"),
    setting("collisional_damping", "bool", "Collisional damping between tracers (default on)"),
    setting("viscous_stirring", "bool", "Viscous stirring of tracers (default on)"),
    setting("dynamical_friction", "bool", "Dynamical friction from tracers (default on)"),
    setting("fragmentation", "bool", "Fragmentation and accretion in tracer collisions (default on)"),
    setting(
        "rng_key",
        "str",
        "Two integers separated by a comma, the key of the random number generator; set from SEED when a run "
        "starts and kept in restart files",
    ),
    setting(
        "frag_tail",
        "bool",
        "Erosion by the unresolved fragments below the smallest size bin (LIPAD's lctail; default on)",
    ),
    setting(
        "type1",
        "bool",
        "Type I migration and damping of eccentricity and inclination by the gas disk (default off)",
    ),
    setting("type1_ca", "float", "Efficiency of Type I migration relative to Tanaka et al. (2002) (default 1)"),
    setting("type1_ce", "float", "Efficiency of Type I damping relative to Tanaka & Ward (2004) (default 1)"),
    setting(
        "type1_edge_width",
        "float",
        "Width of the band inside gas_rin where Type I migration is outward (default 0)",
        units="DU",
    ),
    setting("type1_ca_edge", "float", "Efficiency of the outward Type I migration in that band (default 0)"),
    setting(
        "type1_gmmin",
        "float",
        "Type I acts on bodies with G*mass above this; tracers count one planetesimal",
        units="DU**3 / TU**2",
    ),
    setting("type1_gmmax", "float", "Type I acts on bodies with G*mass at most this", units="DU**3 / TU**2"),
    setting(
        "type1_rhill_off",
        "float",
        "Type I is off within this many Hill radii of an embryo or sub-embryo (default 0)",
    ),
    setting("gaps", "bool", "Let embryos and sub-embryos open gaps in the gas disk (default off)"),
    setting("gaps_alpha", "float", "Viscosity parameter alpha used by the gap-opening criterion; required with gaps"),
    setting(
        "gaps_repulsive",
        "bool",
        "Reverse the gas pressure gradient just outside each gap, trapping drifting solids (default off)",
    ),
    setting(
        "gaps_edamp",
        "bool",
        "Keep Type I damping, but not migration, in a gap; if off there is no Type I in a gap (default on)",
    ),
    setting(
        "self_gravity",
        "bool",
        "Radial self-gravity of the tracer disk on tracers and sub-embryos, by the particle-mesh method (default off)",
    ),
    setting(
        "self_gravity_nphi",
        "int",
        "Cells around a ring in the particle-mesh Green's function; 0 makes them as wide as the annuli are in ln r (default 0)",
    ),
    setting(
        "gas_density0",
        "float",
        "Midplane gas density at gas_r_ref; zero for no gas disk (default 0)",
        units="MU / DU**3",
    ),
    setting("gas_density_index", "float", "Midplane density power-law index (default 2.75)"),
    setting("gas_scale_height0", "float", "Gas scale height at gas_r_ref (default 0.047 AU)", units="DU"),
    setting("gas_flare", "float", "Flaring index of the scale height (default 1.25)"),
    setting("gas_r_ref", "float", "Reference radius of the gas power laws (default 1 AU)", units="DU"),
    setting("gas_rin", "float", "Inner edge of the gas disk (default 0)", units="DU"),
    setting("gas_rout", "float", "Outer edge of the gas disk (default unbounded)", units="DU"),
    setting("gas_tdecay", "float", "e-folding time of the gas density; zero for none", units="TU"),
    setting(
        "gas_t_shutoff",
        "float",
        "Start of a linear ramp of the gas density to zero; give with gas_dt_shutoff",
        units="TU",
    ),
    setting(
        "gas_dt_shutoff",
        "float",
        "Duration of the ramp of the gas density to zero; give with gas_t_shutoff",
        units="TU",
    ),
    setting("gas_gamma", "float", "Adiabatic index of the gas (default 1.4)"),
    setting("gas_drag", "bool", "Aerodynamic drag when there is a gas disk (default on)"),
    setting(
        "drag_ts_split",
        "float",
        "Stopping time, in statistical steps, above which drag acts in the statistical step (default 10)",
    ),
    setting(
        "drag_ts_terminal",
        "float",
        "Stopping time, in N-body steps, below which bodies move at their terminal velocity (default 0.03)",
    ),
    setting(
        "short_tstop",
        "bool",
        "Treat size bins whose planetesimals have short stopping times as moving with the gas, at their drift "
        "velocity, in the collision and friction operators (LIPAD's ltstop; default off; needs a gas disk)",
    ),
    setting(
        "taus_cut",
        "float",
        "Largest mean Stokes number Omega t_s of a size bin that moves with the gas (LIPAD's tauscut; default 1)",
    ),
    setting(
        "bondi",
        "bool",
        "Let embryos and sub-embryos capture pebbles at the gas-assisted (Bondi) radius when it exceeds the "
        "geometric one (LIPAD's lbondi; default off; turns short_tstop on)",
    ),
    setting(
        "turbulence",
        "bool",
        "Turbulent velocity kicks on tracers with a stopping time in the gas (LIPAD's lturb; default off; turns "
        "short_tstop on, and needs turb_shear or turb_alpha)",
    ),
    setting(
        "turb_shear",
        "bool",
        "Turbulence from the shear of a settled particle layer (LIPAD's lturbs; default off)",
    ),
    setting(
        "turb_density_ratio",
        "float",
        "Midplane solid-to-gas density ratio the shear turbulence maintains (LIPAD's rdenturb; no default)",
    ),
    setting(
        "turb_taus_max",
        "float",
        "Largest mean Stokes number of the size bins that drive the shear turbulence (LIPAD's tausumax; default 1)",
    ),
    setting(
        "turb_cut",
        "bool",
        "No shear turbulence where the midplane solid-to-gas ratio already reaches turb_density_ratio (LIPAD's ltcut; default off)",
    ),
    setting(
        "turb_stog_max",
        "float",
        "No shear turbulence where the solid-to-gas surface density ratio exceeds this (LIPAD's stogmax; default no limit)",
    ),
    setting(
        "turb_factor",
        "float",
        "Scale factor of the shear turbulence (LIPAD's turbfac; default 1; 1/sqrt(6) reproduces LIPAD, whose "
        "layers settle about sqrt(6) thinner than its target)",
    ),
    setting(
        "turb_alpha",
        "float",
        "Alpha of the turbulent diffusion coefficient alpha c_s H (LIPAD's alphat; default 0, none)",
    ),
    setting(
        "bondi_radius_min",
        "float",
        "With bondi, smallest planetesimal radius of a tracer that captures smaller planetesimals at the Bondi "
        "radius (LIPAD's rbondmin; default off)",
        units="DU",
    ),
    setting(
        "radius_collide_min",
        "float",
        "Planetesimals smaller than this neither damp nor fragment in collisions but grow by sweeping up smaller "
        "ones, and their size bins do not stir (LIPAD's rcmin; default 0)",
        units="DU",
    ),
    setting(
        "pebble_growth",
        "bool",
        "Planetesimals below radius_collide_min grow by sweeping up smaller ones (LIPAD's lpgrow; default on)",
    ),
    setting(
        "pebble_friction",
        "bool",
        "Size bins below radius_collide_min exert dynamical friction on larger tracers (LIPAD's ldyfrict; default on)",
    ),
    setting(
        "dust",
        "choice",
        '"DYNAMIC" to follow dust tracers, or "DISCARD" to remove them as LIPAD does',
        choices=("DYNAMIC", "DISCARD"),
    ),
    setting(
        "collision_kernel",
        "choice",
        '"PHYSICAL" (default), or "PRODUCT" for the test kernel A_ij = gamma (m_i/m0)(m_j/m0) of Wetherill (1990)',
        choices=("PHYSICAL", "PRODUCT"),
    ),
    setting("kernel_gamma", "float", "Rate coefficient gamma of the PRODUCT kernel, per unit time", units="1 / TU"),
    setting("kernel_mass0", "float", "Mass unit m0 of the PRODUCT kernel", units="MU"),
    setting("migration", "bool", "Planetesimal-driven migration of sub-embryos (LIPAD's lmigr; default on)"),
    setting(
        "migration_dt",
        "float",
        "Time between evaluations of the sub-embryo migration rates (LIPAD's dtmigr; default 25 y)",
        units="TU",
    ),
    setting(
        "migration_nhill",
        "float",
        "Encounter size, in Hill radii of the sub-embryo, for its migration (LIPAD's ArnldK; default 7)",
    ),
    setting(
        "migration_navg",
        "int",
        "Number of evaluations the migration rate is averaged over, at most 50 (LIPAD's nde; default 15)",
    ),
    setting(
        "dust_accretion",
        "bool",
        "Pebbles below radius_collide_min sweep up dust from a reservoir seeded by the tracers of gen_file still "
        "to come, and tracers that double their mass are split (LIPAD's lpgrowd; default off)",
    ),
    setting("dust_scale_ratio", "float", "Scale height of the dust over that of the gas (LIPAD's hdtog; default 1)"),
    setting(
        "dust_split_sigma_a",
        "float",
        "Relative spread of the semimajor axes of the copies a tracer is split into (LIPAD's fsigmxfer; default 0)",
    ),
    setting(
        "mass_transfer",
        "bool",
        "Tracers whose planetesimals grow by sweeping up planetesimals at least two size bins smaller turn "
        "tracers of those bins into copies of their size, so that the accreted mass leaves them (LIPAD's lmxfer; "
        "default False, True in LIPAD's production runs)",
    ),
    setting(
        "mass_transfer_sigma_a",
        "float",
        "If positive, a tracer turned by mass transfer also moves to the orbit of the tracer it copies, with its "
        "semimajor axis spread by this fraction (rms) (LIPAD's fsigmxfer; default 0)",
    ),
    setting(
        "mass_transfer_widen",
        "int",
        "Annuli by which the search for tracers to turn by mass transfer is widened on each side when the growing"
        " tracer's orbit holds none (LIPAD's imxferda; default 0)",
    ),
    setting(
        "gen_file",
        "str",
        "File, relative to the simulation directory, of tracers to add during the run: one line per tracer with "
        "its time, planetesimal radius, and heliocentric position and velocity, in system units (LIPAD's lgen; "
        "default none)",
    ),
    setting(
        "gen_mass",
        "float",
        "Mass of a generated tracer (default that of the last tracer of the initial conditions); kept in restart files",
        units="MU",
    ),
    setting("gen_next", "int", "Index of the next entry of gen_file; set by the code and kept in restart files"),
    setting(
        "migration_tnext",
        "float",
        "Time of the next evaluation of the migration rates; set when a run starts and kept in restart files",
        units="TU",
    ),
    setting(
        "embryo_fragmentation",
        "bool",
        "Let collisions of embryos and sub-embryos, with each other and with tracers, bounce or fragment instead "
        "of always merging (LIPAD's lemfrag; default off; needs collision_model='merge')",
    ),
    setting(
        "emfrag_gmmax",
        "float",
        "G*mass above which a body always merges in a collision (LIPAD's mmaxfrac; default G * 1e-3 solar masses)",
        units="DU**3 / TU**2",
    ),
    setting(
        "emfrag_rhill",
        "float",
        "A bound colliding pair closer than this fraction of the mutual Hill radius always merges (LIPAD's rhfrac; default 0.1)",
    ),
    setting(
        "emfrag_restitution_n",
        "float",
        "Coefficient of restitution of a bounce along the line of centers (LIPAD's coefrest(1); default 1)",
    ),
    setting(
        "emfrag_restitution_t",
        "float",
        "Coefficient of restitution of a bounce across the line of centers (LIPAD's coefrest(2); default 1)",
    ),
    setting(
        "emfrag_generate",
        "bool",
        "Turn the mass ejected in a collision into new tracers; if off, the impactor carries it away (LIPAD's "
        "lemgenfrag; default on)",
    ),
    setting(
        "emfrag_vfrag",
        "float",
        "Dispersion of the velocities of generated tracers, in units of the circular speed (LIPAD's fvfrag; default 0)",
    ),
)

# A number in a parameter file written in Fortran's double-precision exponent notation (1.5D-3)
_FORTRAN_EXPONENT = re.compile(r"^\s*[-+]?(\d+\.?\d*|\.\d+)[dD][-+]?\d+\s*$")


@Extension.register("lipad")
class LipadExtension(Extension):
    """
    LIPAD on SyMBA: tracers that stand for swarms of planetesimals, sub-embryos, and the statistical step (LIPAD = T).
    Enable it with ``Simulation(integrator="symba", extensions=["lipad"])`` or ``sim.add_extension("lipad")``, and set
    it with ``sim.lipad.set_parameter(...)``.
    """

    integrators = ("symba",)
    parameters = _SETTINGS
    pl_state_columns = {"mass_ps": "MU", "radius_ps": "DU"}
    output_streams = ("lipad_state.arrows",)

    def set_parameter(self, *, mass_embryo: Any = None, verbose: bool | None = None, **kwargs: Any) -> dict[str, Any]:
        """
        Sets the parameters of the LIPAD extension, as ``sim.lipad.set_parameter(...)``. Returns a dictionary of the
        parameters that were set.

        SyMBA-LIPAD reimplements LIPAD, the Lagrangian Integrator for Planetary Accretion and Dynamics of Levison, Duncan &
        Thommes (2012, AJ 144, 119). Bodies below ``GMTINY`` are tracers, each standing for many planetesimals of one size,
        and bodies at or above ``gmembryo`` are full embryos. Each argument sets one ``LIPAD_*`` key of the parameter file;
        arguments left out keep their current value, and keys never set take LIPAD's defaults. Values are in the
        simulation's units, or astropy Quantities. The same settings can be given when the extension is enabled, as in
        ``sim.add_extension("lipad", gas_density0=1e-9)`` or ``Simulation(extensions={"lipad": {"gas_density0": 1e-9}})``.

        Parameters
        ----------
        mass_embryo : float or astropy.units.Quantity, optional
            Mass at or above which a body is a full embryo. Sets ``gmembryo`` to ``G * mass_embryo``; give one or the
            other. (``gmembryo`` itself also takes a mass Quantity.)
        **kwargs : Any
            Any of the settings of :meth:`settings`:

            - ``gmembryo``: G*mass at or above which a body is a full embryo (default 100 GMTINY)
            - ``density_ps``: bulk density of planetesimals (default 3000 kg/m^3)
            - ``radius_ps_init``: planetesimal radius of tracers given none of their own
            - ``radius_frag_min``, ``radius_dust``: smallest fragment radius (default 1 m) and dust radius (30 micron)
            - ``nstat_ratio``: N-body steps per statistical step (default 3)
            - ``nbin_r``, ``nbin_s``, ``rmin_disk``, ``rmax_disk``: bins and edges of the disk field
            - ``isolation_ch``: isolation spacing in mutual Hill radii
            - ``qstar_q0``, ``qstar_alpha``, ``qstar_b``, ``qstar_beta``, ``qstar_radius_ref``: the Q*_D power laws
            - ``collisional_damping``, ``viscous_stirring``, ``dynamical_friction``, ``fragmentation``: process switches
            - ``gas_density0`` (zero for no gas), ``gas_density_index``, ``gas_scale_height0``, ``gas_flare``,
              ``gas_r_ref``, ``gas_rin``, ``gas_rout``, ``gas_tdecay``, ``gas_t_shutoff``, ``gas_dt_shutoff``,
              ``gas_gamma``, ``gas_drag``: the gas disk
            - ``type1`` (default off), ``type1_ca``, ``type1_ce``, ``type1_edge_width``, ``type1_ca_edge``,
              ``type1_gmmin``, ``type1_gmmax``, ``type1_rhill_off``: Type I migration and damping by the gas disk
            - ``gaps`` (default off), ``gaps_alpha``, ``gaps_repulsive``, ``gaps_edamp``: gaps opened in the gas disk by
              embryos and sub-embryos; with gaps on, ``type1_gmmax`` cannot be set, since the gaps decide which bodies
              are too big for Type I
            - ``self_gravity`` (default off), ``self_gravity_nphi``: radial self-gravity of the tracer disk by the
              particle-mesh method on the annuli of the disk field
            - ``drag_ts_split``, ``drag_ts_terminal``: stopping-time thresholds of the three drag regimes
            - ``dust``: ``"DYNAMIC"`` to follow dust tracers, ``"DISCARD"`` to remove them as LIPAD does
            - ``migration``, ``migration_dt``, ``migration_nhill``, ``migration_navg``: planetesimal-driven migration of
              sub-embryos (default on, evaluated every 25 y from encounters of 7 Hill radii, averaged over 15)
            - ``embryo_fragmentation`` (default off), ``emfrag_gmmax``, ``emfrag_rhill``, ``emfrag_restitution_n``,
              ``emfrag_restitution_t``, ``emfrag_generate``, ``emfrag_vfrag``: LIPAD's collision model for embryos and
              sub-embryos, which can bounce, erode, or be disrupted, with the ejecta turned into new tracers; it replaces
              the collision model, which must be ``"merge"``

            and ``verbose``, to print what was set. Any other argument raises TypeError.

        Returns
        -------
        lipad_dict : dict
            The ``LIPAD_*`` entries of the parameter dictionary that were set
        """
        if mass_embryo is not None:
            if kwargs.get("gmembryo") is not None:
                raise ValueError("Give mass_embryo or gmembryo, not both")
            kwargs["gmembryo"] = mass_embryo if units.is_quantity(mass_embryo) else self.sim.GU * mass_embryo
        return super().set_parameter(verbose=verbose, **kwargs)

    def load_parameters(self) -> None:
        """Give the LIPAD_* values read from a parameter file their types, reading Fortran's 1.5D-3 as 1.5e-3."""
        for p in self.parameters:
            value = self.sim.param.get(p.key)
            if p.type == "float" and isinstance(value, str) and _FORTRAN_EXPONENT.match(value):
                self.sim.param[p.key] = value.replace("d", "e").replace("D", "e")
        super().load_parameters()
