In a LIPAD run with Ringmoons, a body that Ringmoons makes from a seed below ``GMTINY`` became a dust tracer of no
size. LIPAD now takes it, like any body below ``GMTINY`` that comes with no planetesimal size, as a tracer of one
planetesimal of its own size, and classifies new bodies at the end of every step rather than at the next statistical
step, so no output frame holds a body without a class. A tracer of a single planetesimal is one coherent body rather
than a swarm, so Ringmoons keeps it a body instead of turning it back into a seed.
