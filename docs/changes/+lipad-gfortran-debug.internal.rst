LIPAD no longer stops a gfortran debug build (``-fcheck=all``) when it saves its restart keys: the strings it appends
to the parameter arrays are padded through a fixed-length variable first, as in the core parameter readers.
