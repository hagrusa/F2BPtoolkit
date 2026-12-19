# F2BPtoolkit

A Python/C++ toolkit for simulating the **Full Two-Body Problem (F2BP)** — the coupled rotational and translational dynamics of two extended, rigid bodies. The primary application is binary asteroid systems.

The physics follow the [Hou et al. (2016)](#references) formulation of the F2BP and are adapted from [GUBAS](https://github.com/meyeralexj/gubas) (General Use Binary Asteroid Simulator). The C++ core is exposed to Python via pybind11.

> **Note:** This package is experimental. Significant portions of the code remain untested (effectively all of it). Use at your own risk. Please let me know if you find mistakes.

If you use this package, please cite the references listed [below](#references).

---

## Features

- **Shape models** — uniform-density sphere, tri-axial ellipsoid, or arbitrary polyhedron (vertex/facet files)
- **Mutual gravitational potential** expanded to arbitrary order via inertia integrals
- **Four integrators**
  - `RK4` — classical 4th-order Runge-Kutta (fixed step)
  - `LGVI` — Lie Group Variational Integrator (symplectic, SO(3)-preserving)
  - `RK87` — adaptive Dormand-Prince 7(8) (variable step)
  - `ABM` — Adams-Bashforth-Moulton 4th-order predictor-corrector (fixed step)
- **Perturbations** (RK4/RK87/ABM only)
  - `FlybyPerturbation` — point-mass third body on a Keplerian orbit
  - `HeliocentricPerturbation` — differential solar gravity along a heliocentric orbit
  - `SolarGravityPerturbation` — Hill's problem approximation for solar gravity
  - `TidalTorquePerturbation` — Murray-Dermott tidal dissipation
- **Test particles** — fly massless particles through a stored binary, with the bodies' polyhedral
  gravity, the Sun's tide and radiation pressure, and impact/escape tracking (see
  [Test particles](#test-particles))
- **Faster binary integration** — the mutual potential is evaluated from precomputed tables, about
  75× faster than before
- **SPICE integration** via `spiceypy` for loading ephemeris initial conditions
- **Analysis tools** — energy/angular momentum conservation, eccentricity, mutual inclination, orbital period estimate
- **Visualization** — matplotlib-based orbit, spin, attitude, and conservation plots

---

## Installation

### Requirements

- Python ≥ 3.9
- [CMake](https://cmake.org/) ≥ 3.15
- [Armadillo](http://arma.sourceforge.net/) C++ linear algebra library
- A C++14 compiler (AppleClang, GCC, MSVC)

**macOS (Homebrew):**
```bash
brew install armadillo cmake
```

**Linux (apt):**
```bash
sudo apt install libarmadillo-dev cmake
```

### Install

```bash
git clone https://github.com/your-username/F2BPtoolkit.git
cd F2BPtoolkit
pip install -e .
```

The build system (scikit-build-core + pybind11) compiles the C++ extension automatically during `pip install`.

---

## Quick start

```python
import f2bptoolkit as f2bp

sim = f2bp.Simulation()
sim.gravity_order = 2   # include J2/C22 terms

# Primary body
primary = f2bp.Body("Didymos")
primary.shape   = f2bp.EllipsoidShape(a=400, b=395, c=340)   # meters
primary.density = 2170.0                                     # kg/m^3
sim.add(primary)

# Secondary body
secondary = f2bp.Body("Dimorphos")
secondary.shape   = f2bp.EllipsoidShape(a=85, b=73, c=63)
secondary.density = 2400.0
sim.add(secondary)

# Initial state (SI units throughout)
sim.set_state(
    position        = [1195.0, 0.0, 0.0],   # m, in primary body frame (A)
    velocity        = [0.0, 0.1735, 0.0],    # m/s, in primary frame
    omega_primary   = [0.0, 0.0, 7.26e-4],  # rad/s, in primary frame
    omega_secondary = [0.0, 0.0, 7.26e-4],   # rad/s, in primary body frame 
)

# Run for 10 days with LGVI, recording every 10 steps
results = sim.integrate(
    t_final    = 10*24*3600,
    integrator = f2bp.LGVI(dt=60.0),
    nOut       = 10,
)

# Built-in plots (ugly)
sim.plot.summary()
sim.plot.orbit()
sim.plot.spin_rates()
sim.plot.energy_conservation()
```

---

## API reference

### `Simulation`

```python
sim = f2bp.Simulation(G=6.674e-11)
sim.gravity_order = 2        # 0, 2, 4, … (default 2)

sim.add(body)                # add primary then secondary
sim.set_state(...)
sim.add_perturbation(...)    # optional

results = sim.integrate(t_final, integrator=f2bp.RK4(dt=1.0), nOut=30)

sim.results    # SimulationResults object
sim.plot       # PlotInterface
sim.analysis   # AnalysisInterface
sim.animate    # AnimationInterface (after integrate())
```

---

### `Body`

```python
body = f2bp.Body("name")
body.shape         = f2bp.EllipsoidShape(a, b, c)   # meters
body.density       = 2170.0                          # kg/m³
body.inertia_order = 2                               # expansion order
```

**Shape models:**

| Class | Parameters |
|---|---|
| `SphereShape(radius)` | radius in meters |
| `EllipsoidShape(a, b, c)` | tri-axial semi-axes in meters |
| `PolyhedronShape(vertex_file, facet_file)` | CSV files (see below) |

**Polyhedron file format:**

*vertex_file* — columns: `[id, x_m, y_m, z_m]`

*facet_file* — columns: `[v1_idx, v2_idx, v3_idx, ...]` (0-indexed vertex indices per tetrahedron)

---

### `set_state`

All quantities in SI (meters, m/s, rad/s). Positions and velocities are in the **primary body frame (A)**. Attitude matrices default to identity (body frames aligned with the inertial frame at t=0).

```python
sim.set_state(
    position        = [rx, ry, rz],   # m, secondary w.r.t. primary in A frame
    velocity        = [vx, vy, vz],   # m/s, in A frame
    omega_primary   = [wx, wy, wz],   # rad/s, in A frame
    omega_secondary = [wx, wy, wz],   # rad/s, in primary body frame (A)
    A_to_N = np.eye(3),               # A→N rotation matrix (optional)
    B_to_A = np.eye(3),               # B→A rotation matrix (optional)
)
```

---

### Integrators

| Class | Type | Notes |
|---|---|---|
| `RK4(dt=1.0)` | fixed-step | general purpose; supports all perturbations |
| `LGVI(dt=1.0)` | fixed-step, symplectic | no perturbations; best long-term energy behavior |
| `RK87(tol=1e-10)` | adaptive | automatic step-size control |
| `ABM(dt=1.0)` | fixed-step | faster than RK4 at equivalent step size |

> `LGVI` does not support perturbations. Use `RK4` or `ABM` when perturbations are active.

---

### Perturbations (untested!)

```python
# Planetary flyby (hyperbolic trajectory)
sim.add_perturbation(f2bp.FlybyPerturbation(
    mass            = 5.972e24,   # kg
    semi_major_axis = -1e9,       # m (negative for hyperbolic)
    eccentricity    = 1.5,
    inclination     = 0.0,        # rad
    raan            = 0.0,
    arg_periapsis   = 0.0,
    tau             = 0.0,        # time of periapsis (s)
))

# Heliocentric orbit (differential solar gravity)
sim.add_perturbation(f2bp.HeliocentricPerturbation(
    semi_major_axis = 1.5 * 1.496e11,   # 1.5 AU in meters
    eccentricity    = 0.0,
))

# Tidal dissipation
sim.add_perturbation(f2bp.TidalTorquePerturbation(
    love_number_primary    = 1e-3,
    love_number_secondary  = 1e-3,
    ref_radius_primary     = 400.0,   # m
    ref_radius_secondary   = 85.0,
    lag_angle_primary      = 1e-4,   # rad
    lag_angle_secondary    = 1e-4,
))
```

---

### `SimulationResults`

All output quantities are in SI units.

```python
results.times              # (N,)     seconds
results.position           # (N, 3)   m, in primary body frame
results.velocity           # (N, 3)   m/s
results.omega_primary      # (N, 3)   rad/s, in primary body frame
results.omega_secondary    # (N, 3)   rad/s, in primary body frame (A)
results.A_to_N             # (N,3,3)  rotation matrices A→N
results.B_to_A             # (N,3,3)  rotation matrices B→A
results.separation         # (N,)     m, scalar |r|

# Derived quantities (computed automatically from masses)
results.kinetic_energy_orbital             # (N,) J
results.kinetic_energy_rotation_primary    # (N,) J
results.kinetic_energy_rotation_secondary  # (N,) J
results.angular_momentum                   # (N,3) kg·m²/s
results.angular_momentum_magnitude         # (N,)  kg·m²/s

# Perturber states (populated when a perturbation is active)
results.flyby_position     # (N, 3) m
results.solar_position     # (N, 3) m
```

---

### Analysis interface (work in progress)

```python
a = sim.analysis

t, dE  = a.energy_conservation()           # (times, dE/E0)
t, dH  = a.angular_momentum_conservation() # (times, d|H|/|H0|)
e_vec  = a.eccentricity_vector()           # (N, 3) Laplace-Runge-Lenz vector
e      = a.eccentricity()                  # (N,)   instantaneous eccentricity
theta  = a.mutual_inclination()            # (N,)   rad, spin-orbit angle
T_est  = a.orbital_period_estimate()       # float, seconds
wp, ws = a.spin_rates()                    # (N,), (N,) rad/s
```

---

### Visualization interface (work in progress)

```python
p = sim.plot

p.summary()                       # 4-panel dashboard
p.orbit(plane="xy")               # projected 2D orbit
p.orbit_3d()                      # 3D orbit
p.separation()                    # |r| vs time
p.spin_rates()                    # |ω| for both bodies vs time
p.spin_components(body="primary")
p.energy_conservation()
p.angular_momentum_conservation()
p.attitude_evolution(body="primary")
```

All methods return `(fig, ax)` for further customization:

```python
fig, ax = p.orbit()
ax.set_title("My orbit")
fig.savefig("orbit.png", dpi=150)
```

---

### SPICE utilities (untested!)

```python
import f2bptoolkit.spice_utils as su

pos, vel = su.state_from_spice(
    kernel_files   = ["didymos.bsp", "naif0012.tls"],
    primary_name   = "DIDYMOS",
    secondary_name = "DIMORPHOS",
    epoch          = "2022-10-01T00:00:00",
)

N_to_A = su.rotation_matrix_from_spice(
    body_name  = "DIDYMOS",
    epoch      = "2022-10-01T00:00:00",
    body_frame = "DIDYMOS_FIXED",
)

omega = su.angular_velocity_from_spice(
    body_name  = "DIDYMOS",
    epoch      = "2022-10-01T00:00:00",
    body_frame = "DIDYMOS_FIXED",
)

sim.set_state(
    position        = N_to_A @ pos,
    velocity        = N_to_A @ vel,
    omega_primary   = omega,
    omega_secondary = [0.0, 0.0, 7.26e-4],
    A_to_N          = N_to_A.T,
)
```

---

## Test particles

Once you have integrated a binary, you can fly massless test particles (boulders, ejecta, dust)
through it. The binary's trajectory and attitudes are stored and interpolated, and each particle
is integrated in that field. The Python side lives in `f2bptoolkit.particles` and the C++ in
`src/particles.*`.

Units here are km, km/s, s and km³/s². Positions are measured in an inertial frame centred on
the binary's barycentre, and the attitude matrices `R` take body-fixed vectors into that frame.

### What the particles feel

- **Gravity of both bodies**, computed from their polyhedral shape models (Werner & Scheeres 1997)
  at each body's current position and orientation. Use the same meshes you gave the binary, so
  that the particles and the mutual potential see the same bodies.
- **The Sun's tide**, i.e. the difference between the Sun's pull on the particle and on the
  barycentre: `GM_sun [(r_sun - r)/|r_sun - r|³ - r_sun/|r_sun|³]`. The Sun's position comes from a
  table, either sampled from SPICE (`SunEphemeris.from_spice`) or fixed (`SunEphemeris.fixed`).
- **Solar radiation pressure**, treating each particle as a cannonball:
  `C_r A/m · 4.5398e-6 N/m² · (1 au/d)²`, pointing away from the Sun. It switches off when either
  body blocks the line to the Sun's centre (a point Sun, so there's no penumbra).

Each of these can be turned on or off with `particles.force_config(...)`.

### Integration

Each particle gets its own adaptive Prince–Dormand RK8(7) integrator, and particles run in
parallel with OpenMP. You can integrate forwards or backwards in time. Every accepted step is
saved, and a step is only accepted if a cubic Hermite interpolant through it agrees with a
higher-order one to within `herm_tol` (2 mm by default). That means you can interpolate the
saved samples to well under a centimetre.

### What happens to a particle

After each step the particle's path is checked against both shape models, in small pieces of
`sub_dt` seconds (20 s by default), so impacts landing between steps aren't missed. A particle
ends up as one of:

- `impact_primary` or `impact_secondary`, with the time of impact and the body-fixed impact site;
- `escape`, once it gets further than `r_escape` from the barycentre (50 km by default);
- `failed`, if it started inside one of the bodies.

`integrate_span` runs a particle backwards as well as forwards, which tells you where it came
from: `launch_primary` / `launch_secondary` (with time and site), or `inbound` if it arrived from
beyond `r_escape`.

### Example

```python
import numpy as np, f2bptoolkit as f2bp
from f2bptoolkit import particles as tp, mesh, _core

# integrate the binary on an exact 60-s output grid, then tabulate it
res = sim.integrate(t_final=T, integrator=f2bp.RK87(tol=1e-12, out_dt=60.0))
binary = tp.BinaryTrajectory.from_results(res, et0=et_ref)    # can be saved with .save('system.npz')

# shape models in km, in each body's principal-axes frame
V, F = mesh.read_obj("primary_principal.obj")
PA = _core.Polyhedron(V, F, GM_primary_km3_s2)                # and PB for the secondary

sun = tp.SunEphemeris.from_spice(binary.et[0], binary.et[-1], center="MY_BARYCENTER")  # kernels already loaded
field = tp.ParticleField(binary, PA, PB, sun)
out = field.integrate_span(et0, state0, et_start, et_end, cr_am=cram,
                           cfg=tp.integ_config(rtol=1e-12, r_escape=50.0))
# out holds the samples (offsets, et, pos, vel), and each particle's origin and fate
```

### Near and far gravity

Evaluating a detailed polyhedron is expensive, and far from a body you don't need it. So by
default (`gravity="hybrid"`) each body uses its exact polyhedron out to a switch radius, and a
spherical-harmonic expansion of the same polyhedron beyond it, with a smooth blend in between.

- The switch radius is `k` times the body's bounding radius (`k=2.0` by default).
- The blend covers a shell `blend` times that radius wide (`blend=0.04` by default).
- The expansion's degree is the lowest one that matches the polyhedron to within `tol`
  (1e-8 by default, relative acceleration) on the switch sphere, and so, by the maximum principle,
  outside it.

`k` and `blend` can be given once for both bodies or separately for each, e.g.
`ParticleField(binary, PA, PB, sun, k={0: 3.0, 1: 2.0})`. A bigger `k` keeps the exact polyhedron
further out, which is slower. `field.gravity_report` tells you what was fitted for each body, and
you can pass fits you made earlier with `exterior=`.

The coefficients are computed exactly from the polyhedron's volume integrals (`SphHarm.from_mesh`: the
divergence theorem and a Gauss rule on every facet, no sampling), in normalised, scaled form, so
degrees of several hundred are stable and `k` can go close to 1. The error outside the sphere falls
like `(rmax / r)^degree`, but the body's facets add a hump near degree `pi * R / facet size`, so
close to the bounding sphere the degree needed is much higher than for a smooth body:

| degree needed, 15k-facet body | r = 1.05 rmax | 1.1 | 1.2 | 1.5 |
|---|---|---|---|---|
| 1e-6, bumpy body with an equatorial bulge | 45 | 36 | 28 | 20 |
| 1e-8, same | 177 | 60 | 39 | 30 |
| 1e-6 / 1e-8, same with a sharp equatorial ridge (about) | 140 / 200 | 80 / 120 | 40 / 60 | 20 / 40 |

(Maximum over all directions, the equator included, where the body reaches `rmax`. At 1.02 rmax even
degree 250 gives only 1e-6 on the bulge body.) The fit costs about `facets * degree^3`: 15k facets, one
thread: 3 s at degree 40, 45 s at 177; 59k: 18 s at 44; 233k: 73 s at 44. An evaluation costs about
`degree^2 / 2` terms: 4 us at degree 45, 22 us at 100, 73 us at 177, against 0.2 / 0.8 / 3.8 ms for a
15k / 59k / 233k-facet polyhedron.

What a flight gains is bounded by the share of its field evaluations that lie outside the switch sphere.
For particles hopping around a 0.4 km body spun at 0.995 of its critical rate (RK8(7), `safe_step`,
`fast_field`) that share is 10 % at k = 2, 15 % at 1.5, 22 % at 1.2, 28 % at 1.1 and 33 % at 1.05
(crude tolerances; 10-40 % in the fine ones), so the whole flight is 1.1x, 1.2x, 1.3x and 1.4-1.5x faster at
those k, at 15k, 59k and 233k facets alike, with trajectories that differ from the exact ones by less than 1 mm
(far below the integrator's own error), the same steps and rejections. The blend shell costs both
evaluations: `blend=0.01` is worth ~4 % over the default 0.04, but 0.002 makes the step control reject more.
Bodies whose flights stay near the surface (most hop and land) gain little: use the exact polyhedron or the
gravity table there. `k` near 1.1 with `tol=1e-6` is a good choice for the 6-15 h test-particle flights;
the polyhedron stays exact inside.

If you want the exact polyhedron everywhere, use `gravity="exact"`.

### Separate collision mesh

Gravity is the expensive part and a coarse mesh is usually good enough for it, but a particle
that lands on the wrong surface is wrong in a way the gravity isn't. So each body can have a
separate, finer collision mesh:

```python
PA_coarse = _core.Polyhedron(V_5k, F_5k, GM_primary_km3_s2)            # gravity
CA_fine = _core.CollisionMesh(V_500k, F_500k)                          # impacts only
field = tp.ParticleField(binary, PA_coarse, PB, sun, collision={0: CA_fine})
```

Gravity comes from the polyhedra (or, with `gravity="sh"`, from a spherical-harmonic field, see below). Impacts and launches (their times and body-fixed sites),
the "starts inside a body" check and the eclipses use the collision mesh, which defaults to the
gravity mesh. `collision` takes `{0: mesh, 1: mesh}`, each a `CollisionMesh` or a `Polyhedron` (or
`None`), in the same body frame as the gravity mesh. A `CollisionMesh` has no gravity tables, so
millions of facets are fine: building one takes about 1 s and 75 MB of index per 3 million facets,
against about 4 s and 1 GB for a `Polyhedron`.

Intersections go through a uniform 3-D grid over the bounding box (about four cells per facet),
walked cell by cell along each segment, so a segment skimming just above the surface tests a few
facets instead of all of them (about 2 µs against 50 ms at 3 million facets), and the answers are
exactly those of testing every facet (`segment_hit_brute`, `ray_hit_brute`, `inside_brute`, kept
for checking). Any closed mesh works, including non-convex ones with overhangs. `inside(points)`
is the parity of the surface crossings of a ray, not the gravity's solid angle.

The two meshes disagree by about their resolution, so a particle can be inside one and outside
the other. Inside the collision mesh at the start, it `failed`. Outside the collision mesh but
inside the gravity mesh, it flies on in the polyhedron's interior field (smooth, finite, and
continuous with the outside one), and impacts when it reaches the collision surface. `accel`'s
solid-angle sums refer to the gravity mesh.

### Precomputed gravity table

The polyhedron costs time proportional to its facet count (about 4 ms at 50k facets). A body's gravity is
static in its own frame, so away from the surface it can be tabulated once on a uniform Cartesian grid and
interpolated in constant time (a fraction of a microsecond). Meant for a fast, crude first fit that is then
refined with the exact polyhedron:

```python
tab = tp.tabulate(PA_fine, spacing=0.005, half=(1.1, 1.1, 0.55))   # km; box half-widths x, y, z in the body frame
print(tab.report["errors"], tab.report["build_s"], tab.nbytes / 1e6)  # measured error by altitude band, cost
tab.save("primary_gravity.npz")                                  # mesh hash, GM, spacing, version inside
tab = tp.GravityTable.load("primary_gravity.npz", PA_fine)       # refuses a table of another mesh / GM
field = tp.ParticleField(binary, PA_coarse, PB, sun, table={0: tab}, table_mesh_check=False,
                         collision={0: CA_fine})
field.accel(et, r, exact=True)                                   # the polyhedron only, to check
```

The grid holds the potential U and its gradient at every node outside the body (one polyhedron evaluation
each, OpenMP) and each cell is the tricubic Hermite polynomial of that data, so U is C1 and the acceleration
is its exact gradient: conservative (the Jacobi constant of the interpolated system is conserved) and
continuous across cells, though its derivative jumps at cell faces. The mixed derivatives the cell needs are
finite differences of the tabulated gradients (one-sided next to the body); without them (`mixed=False`) the
interpolation is only first-order accurate.

Every cell with a node inside the body (plus `margin` more layers of cells, default 0) is unused, as is
everything outside the box (any face; the box need not be a cube: a flat box, wide in x and y and a little
beyond the poles in z, saves most of the memory for material around a spinning body). There the force model
does what it does without a table: the body's polyhedron, or the `gravity="hybrid"` expansion if that is on.
So a particle skimming the surface is flown on the polyhedron and the table pays off above it; the table's
error at the hand-over is `report["errors"]["handover"]`. A body with a table has no solid-angle sum, so its
inside/impact tests use its collision mesh (its own polyhedron's facets unless `collision` gives another).

The table may be built from a fine polyhedron while the force model's polyhedron for that body, the
fallback in the surface cells and outside the box, is a coarse, cheap one: pass `table_mesh_check=False`
(only the GM must match; otherwise the mesh hash must). The two fields then differ at the hand-over by
the difference of the meshes.

Memory is 64 B per node in RAM (32 B in the file) for the whole box; build time is about nodes outside the
body x facets x 30 ns / threads. The table is good to about 1e-4 at the hand-over and 1e-6 farther out, so
the integrator does not need its default tolerances with it, nor does the exact polyhedron for a crude fit.
The absolute tolerances (`atol_pos`, `atol_vel`) bind first, then `herm_tol` (the dense-output accuracy of the
saved samples): `integ_config(rtol=1e-8, atol_pos=1e-6, atol_vel=1e-9, herm_tol=1e-3)` took about a tenth of the
steps and evaluations of the defaults at no loss of accuracy against the exact polyhedron (without `herm_tol`,
about a fifth); `rtol` alone, or looser than this, buys little or costs accuracy. `herm_tol=1e-3` means the
saved samples interpolate only to about a metre.

### Pure spherical-harmonic gravity (`gravity="sh"`)

A body's field can be a low-degree spherical-harmonic expansion evaluated at every radius, with no
polyhedron and no Brillouin switch: an effective field whose coefficients you supply (or fit), not an
approximation of a mesh. Impacts and launches still use a separate `CollisionMesh`.

```python
sh = tp.sh_field(2, R_km, GM, C={(2, 0): c20, (2, 2): c22}, S={(2, 2): s22})   # fully normalised; degree 1 = 0
field = tp.ParticleField(binary, None, PB, sun, gravity="sh", sh={0: sh}, collision={0: CA})
field.set_sh(0, Cn=new_C, Sn=new_S, GM=new_GM)       # between flights: nothing is rebuilt
```

`sh_field(0, R, GM)` is a point mass; C_00 must be 1 (`set_sh` raises otherwise). The field is singular at the body's centre: a particle that reaches the origin gets a non-finite acceleration and ends FAILED; a body without a `collision` mesh cannot be hit. A body not in `sh` keeps
its exact polyhedron. Evaluation uses stack buffers (no allocation per call): two short recursions, about
(N+2)^2/2 terms each.

### Speed options

Where the time goes: with a polyhedron (or a gravity table next to the surface) essentially all of it is in the
polyhedron's field, and in that the `log` of every edge and the `atan2` of every facet (13 field evaluations per step of
the default RK8(7), a few more for rejected steps). Collision checks, pose interpolation and the Python call are well below
1% of a call that flies a few particles. Three options reduce the cost; all are off by default and the defaults are not
bit-identical to earlier versions: default hybrid runs differ slightly from them (same physics, small numerical differences).

- `ParticleField(..., fast_field=True)` (or `polyhedron.fast = True`): the same sums, evaluated in
  structure-of-arrays blocks that the compiler vectorises, with an inlined `log` / `atan2` good to about 1 ulp. 1.2-1.3x
  faster per evaluation on Apple arm64; equal to the original loops to ~1e-14 relative near the body (both carry the same
  cancellation error far from it, checked against a 40-digit evaluation), so trajectories agree to the integration tolerance.
- `integ_config(safe_step=True)`: the step-size controller also predicts the limit of the `herm_tol` test from the Hermite
  error it just measured, and does not enlarge the step right after a rejection. The default controller grows the step by the
  error estimate alone, is stopped by `herm_tol`, shrinks, grows again..., so about half of the attempts at the fine setting
  are rejected (and ~15 rejections are spent on the last second before an impact). With `safe_step` about a fifth are:
  roughly 1.7x fewer evaluations at the fine setting, 1.1-1.2x at the crude one, with the same accuracy.
- `integ_config(method=1)`: Dormand-Prince RK5(4) (6 evaluations per step instead of 12) instead of RK8(7). Measured on 6 h flights from the surface of a 0.4 km body: at equal accuracy after 6 h it needs as many or slightly more
  evaluations than RK8(7) (and about twice the impact-time error); it is more accurate after 1-2 h because its shorter steps make the
  cubic Hermite output finer. RK8(7) stays the default.

`n_reject_herm` in the result counts the rejections made by the `herm_tol` test.

### Faster binary integration

The mutual potential is now evaluated from precomputed tables of its terms, which takes about
0.2 ms per evaluation at 4th order (it was about 15 ms). A binary integrated with RK87 at tol 1e-12
on a 60-s output grid runs at about 0.5 s per simulated day. `RK87(out_dt=...)` makes the
integrator land exactly on an output grid.

### Other useful pieces

- `field.integrate(et0, state0, et1, cr_am)` integrates in one direction only.
- `field.accel(et, r, cr_am)` gives the acceleration at arbitrary points.
- `Polyhedron.field(points)` returns the potential, acceleration and solid angle, and
  `Polyhedron.segment_hit` / `Polyhedron.ray_hit` / `Polyhedron.inside` intersect lines and
  points with the mesh (the same on a `CollisionMesh`).
- `particles.save_particle_chunk` writes a batch of results to one `.npz`.
- `mesh.decimate` and `mesh.to_principal` help prepare shape models. Meshes need to be closed,
  with outward-facing, consistently ordered facets, and `Polyhedron` checks this.

### Tests

`tests/test_particles.py` checks, among other things, that:

- the gravity is the gradient of the potential, with the right Laplacian inside and outside;
- the far field matches a point mass, and a sphere's interior field is right;
- particles around a uniformly rotating body conserve the Jacobi constant (to < 1e-10);
- interpolated samples agree with a much denser integration to < 1 cm;
- impact times and sites, escapes, and impacts falling between steps are found correctly;
- the grid-indexed intersections and inside test agree exactly with testing every facet, on
  convex, bumpy and strongly non-convex (C-shaped) meshes, and a separate collision mesh equal to
  the gravity mesh changes nothing, while a finer one moves the impacts onto its surface;
- the exterior expansion computed from the polyhedron's volume integrals is exact (mass, normalisation, agreement with the sampled fit, stable at degree 100, error falling with the degree), `exterior_auto` reaches its tolerance down to k = 1.15, and a flight with the hybrid field switched on at that k ends within 1 cm of the exact one;
- the solar tide, SRP and eclipses match their formulas;
- integrating backwards retraces the forward path, and launches mirror impacts;
- the tabulated binary is consistent (barycentre at rest, velocities and angular velocities
  consistent with the positions and attitudes).

---

## Running tests

```bash
pip install -e ".[dev]"
pytest tests/
```

Pure-Python API tests run without the compiled extension. Integration tests (marked `@pytest.mark.integration`) are skipped automatically if the C++ extension is not built.

---

## State vector convention

The 30-element state vector stored internally is `[r(3), v(3), ω_c(3), ω_s(3), C_c(9), C(9)]`:

| Slice | Symbol | Description | Units |
|---|---|---|---|
| 0:3   | **r**   | Relative position (secondary w.r.t. primary), in A frame | km (internal) / m (API) |
| 3:6   | **v**   | Relative velocity, in A frame | km/s / m/s |
| 6:9   | **ω_c** | Primary angular velocity, in A frame | rad/s |
| 9:12  | **ω_s** | Secondary angular velocity, in A frame | rad/s |
| 12:21 | **C_c** | Rotation matrix N→A, row-major (`results.A_to_N = C_c.T`) | — |
| 21:30 | **C**   | Rotation matrix A→B, row-major (`results.B_to_A = C.T`) | — |

The C++ layer works in **km, kg, s**. The Python API converts all inputs from SI and all outputs back to SI before returning them. The internal matrices `C_c` (N→A) and `C` (A→B) are exposed as their transposes — `A_to_N` and `B_to_A` — so that the transform direction matches the attribute name: `v_N = A_to_N @ v_A`, `v_A = B_to_A @ v_B`.

---

## References

- Hou, X., Scheeres, D.J., & Xin, X. (2016). Mutual potential between two rigid bodies with arbitrary shapes and mass distributions. *Celestial Mechanics and Dynamical Astronomy*, 124(1), 67–82. https://doi.org/10.1007/s10569-015-9646-0
- Davis, A.B. & Scheeres, D.J. (2020). Doubly synchronous binary asteroid mass parameter observability. *Icarus*, 341, 113439. https://doi.org/10.1016/j.icarus.2019.113439

And if you use the tidal torque, flyby, or solar tide perturbations:
- Meyer, A.J. & Scheeres, D.J. (2021). The effect of planetary flybys on singly synchronous binary asteroids. *Icarus*, 367, 114554. https://doi.org/10.1016/j.icarus.2021.114554 
- Meyer, A.J., Scheeres, D.J., Agrusa, H.F., Noiset, G., McMahon, J., Karatekin, O., Hirabayashi, M., & Nakano, R. (2023). Energy dissipation in synchronous binary asteroids. *Icarus*, 391, 115323. https://doi.org/10.1016/j.icarus.2022.115323 

---

## License

MIT
