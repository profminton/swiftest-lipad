A LIPAD run restarted from a dump now reproduces the uninterrupted run bit for bit on CPUs with AVX-512. On restart
LIPAD recomputed each tracer's planetesimal radius from its planetesimal mass. The vectorized form of that expression
used during the run can differ from the scalar form in the last bit, so the restarted run drifted from the original.
LIPAD now keeps the saved radius whenever it agrees with the mass.
