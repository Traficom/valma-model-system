# Design: the Numba routing engine

**Status.** Numba is the only routing engine. The generalised-cost and
AequilibraE phases of the original plan (2026-10-08) were not built (see
[Not built](#not-built)).

## Why Numba replaced SciPy

On a country network, most of the time went to the code around SciPy's
Dijkstra, not to the search itself:

1. **Every source cost O(n_nodes), whatever the cutoff.** SciPy returns a
   dense `(sources, n_nodes)` block. A 15-minute search touches a few thousand
   nodes, but still allocated and scanned rows of a few million.
2. **Loading demand onto paths was a Python loop per hop.**
3. **Parallel runs needed processes**, because SciPy holds the GIL. That meant
   temporary files, memory mapping and pickled results.

Purpose-written kernels remove all three. Each search costs only the area it
explores. Demand is loaded in one pass up the shortest-path tree. The kernels
release the GIL, so threads share one copy of everything.

Numba has wheels for CPython 3.10 and later on Windows, Linux (glibc) and
Apple Silicon. Wherever SciPy installs, Numba does too, apart from niche cases
(musl Linux, free-threaded CPython, the newest CPython for a few months).
SciPy stays in the package for sparse demand (`csr_matrix`), KD-tree snapping
and connected components, but not for routing.

## How it is built

[routing.py](../../routing.py) holds the kernels and their driver.
[matrix.py](../../matrix.py) and [assignment.py](../../assignment.py) keep
everything about the model: demand expansion, two-tier stitching, self-pair
exclusion, the intrazonal fallback and unplaced-demand bookkeeping.

### The search

There is one search primitive, `_search`, compiled with
`@njit(nogil=True, cache=True)`:

- **Binary heap with lazy deletion.** Duplicates are pushed rather than
  decreasing keys, and stale entries are skipped when popped.
- **Touched-list reset.** `dist` is set to infinity once per thread. Each
  search resets only the nodes it touched.
- **Settle order** is recorded, for the loading pass.
- **Early exit** at the cutoff, or once every marked target is settled. A
  serial number marks the targets, so no O(n_nodes) clearing is needed.
- `pred_edge[v]` holds the edge that reached `v`. With `return_distance`, the
  route length is accumulated along the same tree.

### Operations built on it

| function | what it does |
|---|---|
| `point_matrix` | source × target times (and metres) |
| `zone_sums` | weighted zone-row sums for access points, one task per range of zones so writes never race. `_zone_rows_settled` reads a bounded search through its settled nodes and a node → access-point index |
| `aon` | all-or-nothing loading: each target's demand goes onto the tree, then flows are pushed up the tree once, farthest node first. The cost is O(settled), whatever the number of destinations |
| `aon_select` | `aon` plus select-link: the flows whose path uses chosen links |
| `Searcher` | one-off searches for the viewer's routes and counter flows |

### Parallelism and memory

`_run` submits tasks in a bounded window to a thread pool. Each task calls a
GIL-free kernel with its thread's workspace. Progress logging and Ctrl-C keep
working. `prange` was not used, because it needs a threading layer to be set
up and balances uneven searches less well.

`workspace_bytes` gives the memory per thread: about 32 B per node for a
search, plus 8 B per node and 8 B per edge for an assignment. The graph and
the demand are shared and read-only. `task_size` picks how many sources a task
takes. `--chunk-size` overrides it.

### Graph format

Graphs are saved with `FORMAT_VERSION = 3` ([network.py](../../network.py)).

- Nodes are in **Hilbert-curve order** (`_HILBERT_BITS = 16`, about 20 m a
  cell across Finland). This makes searches 1.15–1.4× faster.
- Of several edges between the same two nodes, only the fastest is kept.
- `edge_tail` is derived when a graph is loaded.
- Cached graphs are saved uncompressed, because decompressing a country graph
  costs seconds on every run. `valma build` files are compressed.

A file of another version is refused with a `NetworkFormatError` that says how
to rebuild it. Cached graphs carry the version in their cache key, so they are
rebuilt automatically.

### Compilation

With `cache=True`, only the first run on a machine compiles the kernels, which
takes 5–15 s. Kernels are typed on concrete dtypes, and inputs are normalised
in Python so that compiled variants do not multiply.

## Testing

- `tests/bike_and_walk/reference/` holds the SciPy implementation, frozen.
  `test_routing_reference.py` checks that matrices and volumes match it on
  random graphs with tie-free weights.
- `test_routing.py` checks the routing against NetworkX.
- `scripts/bench_routing.py` compares both engines on a real network, for wall
  time and peak memory.

## Results

On the Finland bike network: 3.38 M nodes, 8.15 M directed edges, and 9 273
zones with 8 access points each. The demand was synthetic gravity demand, run
with 14 workers on a 16-core desktop with 32 GB. Every result agreed with
SciPy's: no reachability mismatches, no cell more than 0.01 s apart, and no
link volume more than 1e-6 apart.

| scenario | SciPy | Numba | speed-up | peak memory |
|---|---|---|---|---|
| 400 origins → all zones, no cutoff | 38.3 s | 27.4 s | 1.4× | 8.2 → 2.7 GB |
| 9 273 × 9 273 matrix, 60 min | 21.6 s | 8.3 s | 2.6× | 8.4 → 2.8 GB |
| zone matrix, 15 min near / 60 min far | 155.0 s | 15.8 s | 9.8× | 9.3 → 5.4 GB |
| all-or-nothing, 1.5 M zone pairs, 60 min | 65.3 s | 7.9 s | 8.2× | 10.2 → 2.9 GB |
| zone all-or-nothing, 579 k zone pairs (5 km) | 304.0 s | 12.4 s | 24.6× | 11.1 → 3.7 GB |

An unbounded search across the whole country gains least, because there is
nothing to skip.

## flougraph: evaluated, not adopted

flougraph is FLOU's own C++ routing library. It supports cost cutoffs, early
exit in loading, unassigned-demand reports, path skims, and grouped and sparse
matrices. On the same network it is 1.2–1.4× faster than the Numba kernels:

- 60-minute matrix: 6.9 s;
- zone near tier: 3.7 s;
- assignment: 5.8 s.

It needs a compiler and cannot ship with this package, so it could only be an
optional plugin.

**Decision: Numba only.** A gain of 1.2–1.4× does not pay for a second
engine, a plugin interface, and a private package that every feature would
have to be tested against. Two needs would justify an adapter:

- **exact turn costs**, which flougraph supports and the kernels do not;
- **many runs with changing costs**, such as calibration. Flougraph's
  customizable contraction hierarchies are built for that.

Either should be benchmarked at country scale first.

## Not built

The 2026-10-08 plan went further. None of the following exists in the code.

**Generalised cost (phases 3–4).** The plan was to separate the time people
take from how they perceive the route:

- Routing would minimise a `cost_s` column per direction, in equivalent
  seconds, with a `cost_factor_override` column for hand edits.
- The perceived factors (the Tarkkala et al. disutilities, grade, signals,
  car traffic) would move out of speed into a `costs.py` profile.
- The kernels would carry skim attributes along the least-cost path, so the
  matrix would report physical time along that path.
- Cutoffs would apply to cost.

Today those factors are still part of `travel_time_s`, so the reported times
include them. Before this can be built, three questions need answers:

- whether any factor may make a link cheaper than its travel time;
- whether turn penalties are in scope;
- who sets the factor values.

**AequilibraE (phases 5–7).** The plan was an optional adapter for
path-size-logit route choice, and later equilibrium assignment. It would build
an in-memory AequilibraE graph from the routable network, with centroid
connectors to each zone's access points. Four things stood in the way:

- AequilibraE needs Python 3.11 or newer and pandas 3;
- it has no macOS wheels;
- its dense matrices limit point-level zones to a region;
- its API was to be confirmed in a spike that never ran.
