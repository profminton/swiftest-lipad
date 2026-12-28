The LIPAD extension's settings are declared with their units through the unified unit system, so
``sim.lipad.set_parameter`` takes astropy Quantities (``gas_density0=1e-9 * u.g / u.cm**3``, ``rmax_disk=60 * u.au``,
``mass_embryo=0.01 * u.M_earth``), ``rescale_units`` converts them, and the planetesimal masses and radii of the
tracers (``mass_ps`` and ``radius_ps`` in ``add_body`` and the output) carry units too. The settings are listed by
``sim.lipad.settings()``; the old ``swiftest.lipad.LIPAD_SETTINGS`` table and ``coerce_lipad_value`` are gone, and an
invalid choice now names the argument (``dust``) rather than its key.
