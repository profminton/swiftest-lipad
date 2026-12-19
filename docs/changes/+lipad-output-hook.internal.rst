LIPAD saves its evolving run state (the generator key, the next generation-file entry, the dust reservoir and the
other evolving ``LIPAD_*`` keys) with every output frame in ``lipad_state.arrows`` (``frame_id``, ``time``, ``key``,
``value``), written through the upstream add-on output hooks (``src/lipad/lipad_io.f90``). It took the place of
``param.restart.in``, which upstream no longer writes, so a restart from any frame picks up that frame's state. A run
made before this keeps its state in its ``param.restart.in``: restart it with that file as the parameter file.
