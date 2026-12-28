LIPAD's parallel loops now choose their team size the way the core kernels do: each estimates its work from the number
of bodies, using per-body costs measured on the gallery examples, and runs serially when a full team would cost more
than it saves. Before, every LIPAD loop used all ``OMP_NUM_THREADS`` threads however small it was. Results do not depend
on the number of threads.
