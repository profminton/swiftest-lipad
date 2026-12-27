LIPAD is no longer an integrator but an extension on SyMBA (:issue:`216`): ``Simulation(integrator="symba",
extensions=["lipad"])`` (or ``sim.add_extension("lipad")``) switches it on with ``LIPAD = T`` in the parameter file, and
``sim.lipad.set_parameter(...)`` and ``sim.lipad.get_parameter(...)`` replace ``set_lipad``, ``get_lipad`` and the
``lipad_*`` keyword arguments. LIPAD stacks with Ringmoons on SyMBA, with LIPAD's half steps around those of Ringmoons.
