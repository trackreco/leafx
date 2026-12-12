# leafx

leafx generates, from MkFitCore's sources as they are, a copy of mkFit's leaf code for a port to use,
for example a GPU port. The copy covers:

- Matriplex;
- the track propagation;
- the Kalman update;
- the mini propagators;
- vdt.

In the copy:

- every function that works on Matriplexes, and every struct with Matriplex members, is a template on
  the lane count `N`;
- every function carries a host/device annotation, `MKFIT_HOST_DEVICE`;
- everything lives in a target namespace, `mkfit::portable`.

MkFitCore uses N = NN = 8 lanes per Matriplex on the CPU. A GPU port uses the same code with N = 1, one
track per thread. MkFitCore keeps its own code and build. The port owns the configuration and the
generated copy, and regenerates the copy when MkFitCore changes.

```
# a host copy (what test/run-test.sh compiles against MkFitCore)
python3 leafx.py configs/mkfitcore-host.toml   -o OUT --source-root CMSSW/src
# a device copy: also Matriplex and vdt, every function host/device
LEAFX_VDT_ROOT=DIR_WITH_vdt python3 leafx.py configs/mkfitcore-device.toml -o OUT --source-root CMSSW/src
# exit 1 if OUT is stale against the sources
python3 leafx.py CONFIG -o OUT --source-root CMSSW/src --check
# cross-check the parse with libclang
python3 leafx.py CONFIG -o OUT --source-root CMSSW/src --verify -I VDT_INCLUDE
```

Requirements:
- Python 3.11 or newer (for `tomllib`), and nothing else;
- `clang-format`, to format the output;
- `python3-clang` (libclang), only for `--verify`.

The source tree can also be given as `$LEAFX_SOURCE_ROOT`.

The same two configurations work on MkFitCore of cms-sw master (the base of SegmentLinking/cmssw#290)
and on trackreco/cmssw `mkfinder-v2p2-perf` (see Tests).

## What it writes

| file | what |
|---|---|
| `leafx_types.h` | the annotation macros; the prelude includes; the Matriplex dimension constants and types as alias templates, read from `Matrix.h`: `template <int N> using MPlexLV = Matriplex::Matriplex<float, LL, 1, N>;` |
| one header per source file | the transformed functions and classes |
| `leafx_kernels/*.ah` | copies of the generated matrix kernels the functions include, made safe for any N |
| `Matriplex/`, `vdt/` (device configuration) | copies of the whole headers, every function annotated, in `mkfit::portable::Matriplex` and `mkfit::portable::vdt` |
| `leafx_all.h` | all of the above, in dependency order |
| `leafx_report.txt` | errors; the external names the copy uses; every decision that was not mechanical |

Every generated file starts with a stamp naming its source files and their git blobs.

## The rules

**Functions**

| rule | example |
|---|---|
| `template <int N>` on functions whose signature has a Matriplex | `void f(const MPlexLV& p)` -> `template <int N> MKFIT_HOST_DEVICE void f(const MPlexLV<N>& p)` |
| functions that need N but cannot deduce it from their arguments are templated anyway, and calls from generated code pass `<N>` | `MultFull<N>(...)` |
| other functions are annotated and made `inline` | `float getS(float ...)` -> `MKFIT_HOST_DEVICE inline float getS(...)` |
| `NN` -> `N`; `const idx_t N = NN;` is removed | `for (int n = 0; n < NN; ++n)` -> `n < N` |
| aliases on Matriplexes become alias templates | `using MPF = MPlexQF;` -> `template <int N> using MPF = MPlexQF<N>;` |
| arrays with a runtime size get size `N`, reported | `float r0[nmax - nmin];` -> `float r0[N];` |
| a pointer parameter to a Matriplex is not deduced, so a `nullptr` argument works | `const MPlexQI* p = nullptr` -> `const leafx_nd<MPlexQI<N>>* p = nullptr` |
| namespace-scope Matriplexes (dummy outputs) become a local variable in each function that uses them, so no global is shared between threads | `dummy_chi2` |
| `throw X;` -> `LEAFX_THROW(X);` | the throw on the host, `__trap()` in CUDA device code, `abort()` in HIP device code |

**Files and namespaces**

| rule | example |
|---|---|
| a file-scope `#include` can be spliced in, before parsing | `splice = ["KalmanUtilsMPlex.icc"]` |
| the anonymous namespace and file-scope functions become `detail_<file>` | |
| calls into `detail_<file>` and into the generated API are fully qualified | qualifying also switches argument-dependent lookup off. With N = NN, that lookup through `mkfit::PropagationFlags` would otherwise find MkFitCore's own non-template function and prefer it. |
| source namespaces map under the target | `namespace_map = { "mkfit" = "", "mkfit::mini_propagators" = "mini_propagators" }` |
| `mkfit::X` -> `X`; `using namespace mkfit;` is dropped | so that a declaration in the target namespace can shadow `X` |
| `#if` blocks on configured macros are resolved; debug calls are removed | `#ifdef DEBUG`, `#ifdef UNUSED`; `dprint(...)` |
| enums and namespace-scope `constexpr` scalars are kept as they are; class forward declarations follow their class; other namespace-scope declarations are dropped, and reported | |

**Classes**

| rule | example |
|---|---|
| a class with a data member of a Matriplex type becomes a template on N, and its name a type that takes `<N>` everywhere | `struct StatePlex { MPF x, y, z; ... }` -> `template <int N> struct StatePlex { MPF<N> x, y, z; ... }` |
| in a class that is not templated, a member function that takes a Matriplex becomes a member template | `State(const MPlexLV& par, int ti)` |
| out-of-class definitions get the template header and the qualification | `int InitialStatePlex::propagate_to_r(...)` -> `template <int N> ... InitialStatePlex<N>::propagate_to_r(...)` |
| members of a templated base, used unqualified in a derived class, get `this->`: a dependent base is not searched by unqualified lookup | `px *= pt;` -> `this->px *= pt;` |
| member functions are annotated, except those defaulted or deleted | |

**Matrix kernels.** The `.ah` kernels choose an AVX path by `#ifdef MPLEX_INTRINSICS`, which cannot
depend on N. That path steps a whole vector of lanes at a time, so at N = 1 it would write 8 floats into
a one-lane Matriplex. In the copy the intrinsics branch is under `if constexpr (N % width == 0)`:
N = NN takes the same intrinsics as MkFitCore, and N = 1 takes the plain loop. MatriplexSym's 3×3 and
6×6 multiplies have the same switch, and get the same treatment in the library copy.

**Library mode** (`[[library]]`, for Matriplex and vdt in the device configuration):
- the whole header is copied, and every function, free and member, is annotated;
- its namespaces move under the target, and its include guard is renamed, so the copy and the original
  can both be included;
- namespace-scope constant tables get `MKFIT_DEVICE_CONST`, which is `__device__` in the device
  compilation pass.

## The device prelude: what a device build provides

The copy refers to MkFitCore's names unqualified, from inside `mkfit::portable`:
`Config::`, `Const::`, `vdt::`, `TrackerInfo`, `PropagationFlags`, `hipo()` and so on.
- On the host these resolve to MkFitCore's own.
- A device build declares its own versions in `mkfit::portable`, and they take precedence.

`leafx_report.txt` lists every such name, with its use count. The device configuration includes
`leafx-device-prelude.h`, written by the consumer. `test/gpu/leafx-device-prelude.h` is a working
example of about 100 lines:
- it includes the generated Matriplex and vdt, and defines `MPLEX_VDT` as MkFitCore's `Matrix.h` does;
- it takes the `constexpr` `Config::` and `Const::` from MkFitCore's `Config.h`;
- it fixes `Config::usePtMultScat`, which MkFitCore sets at run time; the GPU test checks the value
  against the host run;
- it provides host/device `bFieldFromZR`, `hipo`, `isFinite`, `getPhi`, `getTheta` and `sincos4`;
- it provides `TrackerInfo` (the material map on a flat array, `material_checked()` as in MkFitCore),
  `PropagationFlags`, `SVector3` and `ModuleInfo` (the module plane for the mini propagators), and
  `cpe_func` as a function pointer instead of a `std::function`.

## Markup in the sources (optional)

Comments, so that no compiler ever sees them:

| markup | effect |
|---|---|
| `//@leafx skip` before a function or member | it is left out of the copy |
| `//@leafx begin-skip` ... `//@leafx end-skip` | the lines in between are left out |
| `//@leafx size(EXPR)` on an array declaration | the array gets size `EXPR` |

Each piece of markup has a configuration equivalent:
- `skip = [...]` per file, which takes `name` or `Class::member`;
- `host_only = [...]`: kept, but not annotated;
- `undefine`, `strip_calls`.

MkFitCore needs no markup at all. `test/markup/` shows every rule and every piece of markup on a small,
self-contained sample.

## Tests

### Host: `test/run-test.sh`

It takes these from the environment:
- `CMSSW_SRC`;
- `MKFIT_BUILD`: a standalone mkFit build of that tree;
- `ROOTSYS`;
- `MODE`;
- `DUMP`: writes inputs and outputs for the GPU test.

`test/test_leaf.cc` runs 17 functions on 7,574 random tracks each (1000 batches of 8, every 7th batch
partial), with the parametrised field and the phase-2 material map (D121):
- `propagateHelixToRMPlex`, `ToZMPlex`, `ToPlaneMPlex`, `propagateLineToRMPlex`;
- `kalmanUpdate`, `kalmanComputeChi2`, their endcap versions, `kalmanUpdatePlane`,
  `kalmanPropagateAndComputeChi2Plane`, `kalmanOperationPlaneLocal` (with its optional outputs);
- v2p2's propagation to the module plane and Kalman update, composed as `KalmanOpArgs::do_kalman_stuff()`
  composes it, with the plane solved and with the crossing given: from the plane steps on trees that have them
  (trackreco/cmssw#190 and later), else from `propagateHelixToPlaneMPlex` and `kalmanOperationPlaneLocal`;
- `mini_propagators`: `propagate_to_r`, `propagate_to_z`, a two-point `Hermite3D`, and the per-hit
  `InitialState::propagate_to_plane`.

It compares every output float bitwise: MkFitCore at NN = 8 against the copy at N = 8, and against the
copy at N = 1, lane by lane.

| MODE | reference | result (2026-10-13, trackreco/cmssw `mkfinder-v2p2-perf`, gcc 15, `-mavx`) |
|---|---|---|
| `strict`: the build's flags with `-Ofast` replaced by `-O2 -fno-fast-math -ffp-contract=off -mno-fma` | MkFitCore's sources, compiled into the test | **0 differing floats**, in all 32 comparisons (16 functions × N = 8 and N = 1) |
| `ofast`: the build's own flags | `libMkFitCore.so` | rounding-sized differences (below) |

**The transformation is exact.** Under `-Ofast` the compiler optimises the same arithmetic differently in
different code contexts: vectorised against scalar math functions, and reassociation.
- In the propagation, the worst covariance difference is 4e-3 of sqrt(C_ii C_jj), at N = 1 in the
  iterative propagation to R.
- In the plane Kalman updates, the same source compiled for 8 lanes and for 1, both under `-Ofast`, already
  differs by up to 16 of sqrt(C_ii C_jj) on 44 of 7,574 tracks. The update (I − KH)C subtracts large
  numbers to get small ones, and that amplifies last-bit differences on the ill-conditioned updates among
  these random inputs. The test does not restrict the angle between track and plane, and the worst
  cases are tracks that cross the plane at a grazing angle.

**The same test on trackreco/cmssw #189 rebased on #190** (2026-10-26; `review/port-perf-190` at `0c2641c5f52`, on
#190's `e6a98435710`; standalone builds with `-mavx`, the reference at `-O3 -ffp-contract=off`; 15,145 tracks,
`NBATCH` 2000). #190 adds the plane steps (`PlaneSteps.h`, namespace `mkfit::plane`), which the configurations
take as an optional source.
- `strict`: **0 differing floats** in all 32 comparisons.
- `ofast`: the propagation, the non-plane Kalman functions and the mini propagators differ exactly as on
  `mkfinder-v2p2-perf` run the same day. The plane Kalman updates differ more at N = 8 (copy against
  `libMkFitCore.so`): `kalmanPropagateAndUpdateAndChi2Plane` on 14,446 tracks, 12 above 1e-2 of sqrt(C_ii C_jj)
  (on `mkfinder-v2p2-perf`: 802 tracks, none). `-Ofast` compiles #190's composed steps differently in the two
  contexts; the arithmetic of the copy is exact (`strict`).
- GPU, `--fmad=false`: bitwise identical in the same 9 of 16 functions as above; nvcc's host compilation is
  bitwise identical to gcc's in all 16. `kalmanPropagateAndUpdateAndChi2Plane`: 40 tracks above 1e-2.
- The per-hit `InitialState::propagate_to_plane` was reported as failed for every track. The cause was the test,
  fixed 2026-10-30 (below).

Logs: `mkfit-results/gpu-portable/2026-10-26/leafx-189-on-190/`.

**The same test on trackreco/cmssw `curv-v2p2`** (2026-12-11; `4bd6e691612`, on cms-sw#52637; gcc 16.2.1,
`-march=x86-64-v3`; 15,145 tracks, `NBATCH` 2000). There MkFitCore keeps the track covariance in curvilinear
coordinates: the plane propagation, the plane Kalman operations and v2p2's step take and give a 5x5 `MPlex5S`,
the R and Z propagation and the CCS updates keep `MPlexLS`, and `kalmanUpdatePlane` is gone. `run-test.sh`
recognises such a tree from `PlaneSteps.h` and builds the test with `LEAFX_TEST_CURV`: the plane functions then take
a curvilinear covariance (the random CCS one taken into curvilinear coordinates) and their 5x5 output is compared
too. The tree has no standalone build of its own: `CORE_SRC=1` compiles the MkFitCore sources the test needs from it.
- `strict`: **0 differing floats** in all 32 comparisons (16 functions × N = 8 and N = 1).
- Three changes to leafx.py were needed, none of which changes the copies of #197 and #52637 (host and device,
  generated before and after: identical): an anonymous namespace inside `namespace mkfit` (the curvilinear line's
  material template and sparse similarities) goes to the detail namespace as a file-scope one does; a namespace-scope
  constant of the detail namespace is qualified where it is used as a value (a template argument); and a call with an
  explicit template list to a function that gets the lane parameter in front of its own, `f<X>(...)`, becomes
  `f<N, X>(...)`.
- The device copy generates (0 errors); it was not compiled with nvcc, and the GPU test's dump has no curvilinear
  covariance (`dump=` refuses such a tree). `ofast` was not run.

Logs: `mkfit-results/gpu-portable/2026-12-11/curv/leafx-*.log`.

**The device copy compiled with nvcc, on `v2p2-bench-trace`** (2026-12-12; trackreco/cmssw `ab6e33a5187`, #208's head
plus a duplicate-cleaner fix outside MkFitCore; CUDA 13.3 in cmssw-el9, RTX 4070). Compiling marrow's GPU prototype
(`proto-search/`) against the device copy found three cases the generator did not handle, fixed in `99ddee7`: a type
templated on the lane count qualified by a function-local namespace alias (`mp::InitialStatePlex`), namespace-scope
constexpr tables given as template arguments (`kNZCurvProp` and two more: host variables in the copy), and member
functions after one that starts with `__attribute__((flatten))` (left without `MKFIT_HOST_DEVICE`, so device code
calling `copyIn` compiled to empty kernels with only a warning). After the fixes:
- `strict`: **0 differing floats** in all 32 comparisons, as on `4bd6e691612`.
- The copies of #197 differ by one include line; #52637's device copy gains the annotations it lacked for the same
  attribute, nothing else.
- The prototype's GPU test matches its host run, which matches the trace (marrow `3d5ac13`).

Logs: `mkfit-results/gpu-portable/2026-12-12/gpu-search-208/`.

**The same test on trackreco/cmssw #194** (2026-10-30; branch `mkfinder-v2p2-final-1` at `7c9310afce7`, on #190's
`e6a98435710`; black on Fedora 44, gcc 16.2.1, glibc 2.43; `MKFIT_BUILD` a gcc 16 standalone build whose leaf
sources equal #194's; 15,145 tracks, `NBATCH` 2000). Against #189 rebased on #190 the generated copies differ in one
place: #194 removes the standalone material diagnostics `Config::matScale`, `matElossVarScale` and
`matScaleFwdPix` from `PropagationMPlexCommon.cc`. `--check` passes for both configurations.
- `strict`: **0 differing floats** in all 32 comparisons.
- `ofast` and `ofast-src`: as on 2026-10-26 within the change of compiler (gcc 15.2 to 16.2).
  `kalmanPropagateAndUpdateAndChi2Plane` above 1e-2 of sqrt(C_ii C_jj): 13 tracks at N = 8 (12 before), 77 at
  N = 1 (72 before).
- GPU, `--fmad=false`: bitwise identical in the same 9 of 16 functions; with nvcc's default FMA, in none.
  nvcc's host compilation (gcc 13.4, glibc 2.34) is bitwise identical to gcc 16's in 15 of 16 functions. The
  per-hit plane propagation differs on 543 tracks, by up to 4e-4 in a parameter. The function's state comes from
  `std::cos` and `std::sin`, and the host's glibc changed from 2.41 to 2.43; this is the likely cause, not
  shown.
- `test_leaf.cc` and `test_gpu.cu` negated the return value of the scalar `InitialState::propagate_to_plane`. The
  scalar mini propagators return their fail flag, so true is a failure (`MkFinder.cc` reads it as `prop_fail`).
  The per-hit plane propagation now fails for 0 tracks. The fix changes no compared float (measured on the GPU
  test with the old line put back).
- The tests no longer read the three removed `Config` diagnostics. The dump keeps their slots, written as 1,
  which is what they were in every tree that had them, since the tests never set them.

Logs: `mkfit-results/gpu-portable/2026-10-30/leafx-194/`.

**The same test on trackreco/cmssw #197** (2026-11-14; `mkfinder-v2p2-final-2` at `4471af49f78`; gcc 16.2.1;
`MKFIT_BUILD` a standalone build of mkFit-external `650ae87`, which builds for `-march=x86-64-v3`; 15,145 tracks,
`NBATCH` 2000). #197 removes `kalmanPropagateAndUpdateAndChi2Plane`, which v2p2 does not call. In its place the
test runs v2p2's Kalman step, on every tree.
- `strict`: **0 differing floats** in all 34 comparisons (17 functions), on #197 and on `mkfinder-v2p2-perf`
  (`-mavx`).
- Strict mode did not exclude FMA before. At x86-64-v3, with gcc contracting `a*b+c`, the four plane Kalman
  updates differed at N = 8. With the contraction off, 8 of 16 functions differed at N = 1: Matriplex's kernels
  use FMA instructions at N = 8 and none at N = 1. Strict mode now passes `-ffp-contract=off -mno-fma`.
- GPU, `--fmad=false` (CUDA 13.3 with gcc 14.3.1 in `cmssw-el9`): nvcc's host compilation is bitwise identical
  to gcc 16's in all 17 functions.

Logs: `mkfit-results/gpu-portable/2026-11-14/leafx-v2p2/`, `port-check/`.

### GPU: `test/gpu/run-gpu-test.sh`

It generates the device copy, compiles `test_gpu.cu` with nvcc, and runs every function at N = 1, one
track per thread. It compares with the host copy's outputs from the dump.

Result: RTX 4070 (sm_89), CUDA 13.3, gcc 13 host compiler, inside `cmssw-el9`; `--fmad=false`:

| | result |
|---|---|
| nvcc's host compilation (gcc 13, glibc 2.34) vs gcc 15's (glibc 2.41) | **bitwise identical** in 15 of 16 functions; the per-hit plane propagation differs on 274 of 7,574 tracks, by up to 2e-5 relative in a parameter (not investigated; it calls the standard library's math functions, and the two glibc versions differ) |
| GPU vs host: plane and line propagation, `kalmanUpdate`, `kalmanComputeChi2`, their endcap versions, the three Plex mini propagators | **bitwise identical** (9 of 16) |
| GPU vs host: propagation to R and Z, the plane Kalman updates, the per-hit plane propagation | rounding level: the device's `std::sin`, `std::cos` and `std::atan2` are other implementations than glibc's |
| GPU vs host: `kalmanPropagateAndUpdateAndChi2Plane` | 24 tracks above 1e-2 of sqrt(C_ii C_jj); fewer than the CPU shows between 8 lanes and 1 under `-Ofast` (44) |

With nvcc's default `--fmad=true` every function differs at rounding level.

### The release tree: `test/release/instantiate.cc`

It instantiates the main entry points with the release signatures. The copy generated from cms-sw
master's MkFitCore by the same two configurations compiles with gcc at N = 1 and N = 8, and with nvcc
in a CUDA kernel at N = 1, with no host-function-from-device warnings.

The functional tests above are written for the `mkfinder-v2p2-perf` signatures.

## Not done yet, and caveats

- **Random inputs, not reconstructed tracks.** Some of them are ill-conditioned updates.
- **Plain CUDA kernels.** An Alpaka kernel calls the same functions; this was not built here.
- **HIP** is not tested; the rules are written for it.
- **No performance measurement.** The kernel times the GPU test prints are not a benchmark.
- **Heuristics to keep an eye on:**
  - the automatic sizing of runtime-sized arrays to `N`;
  - the call qualification, which recognises a call by `name(` or `name<`;
  - the class templating, which is decided by data members;
  - `this->`, which is added to base members unless they are a parameter of the function (a local
    variable with the same name as a base member would be rewritten wrongly);
  - the dependency report, which counts a name as external only where it is used as a call.
- **`--verify`** needs the include paths of everything the sources include; with ROOT's SMatrix missing
  (MiniPropagators via TrackState.h) libclang takes minutes.

## License

Apache License 2.0, as the rest of trackreco.
