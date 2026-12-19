"""Massless test particles in a stored F2BP binary trajectory.

The binary is integrated first (``Simulation.integrate``) and tabulated on a time grid
(:class:`BinaryTrajectory`); particles are then integrated in that tabulated field with
the C++ core (:func:`integrate_particles`).  Forces on a particle:

* exact constant-density polyhedron gravity (Werner & Scheeres 1997) of the primary and
  of the secondary, each at its interpolated position and attitude;
* the Sun's tidal (third-body) acceleration relative to the binary's barycentre,
  ``GM_sun [ (r_sun - r)/|r_sun - r|^3 - r_sun/|r_sun|^3 ]``, with ``r_sun`` the Sun
  relative to the barycentre from a tabulated ephemeris (:class:`SunEphemeris`);
* solar radiation pressure, cannonball: ``C_r A/m * P_1au * (1 au/d)^2`` away from the Sun
  (``P_1au`` = 1361 W m^-2 / c), switched off when the ray from the particle to the
  Sun's centre hits either body (a point Sun: umbra only, no penumbra).

Gravity comes from the polyhedra (or, near a body, from its precomputed
:class:`GravityTable`, see :func:`tabulate`: a constant-time interpolation of the same field); impacts, launch sites, the starts-inside check and
the eclipses use each body's collision mesh, which is its gravity mesh unless a (typically
finer) one is given with ``ParticleField(..., collision=...)``.
With ``gravity="sh"`` a body's gravity is instead a pure spherical-harmonic field (see :func:`sh_field`), singular at
the body's centre: a particle that reaches the origin ends FAILED.

Fates: the trajectory between accepted steps is swept against both collision meshes in their
body frames (sub-chords of the cubic Hermite interpolant, ``sub_dt`` long), so impacts
are found with the impact time and body-fixed site; ``escape`` when the distance from the
barycentre exceeds ``r_escape``.  Every accepted step is a sample; a step is only
accepted when the cubic Hermite interpolant (positions + velocities) differs from the
quintic one (+ accelerations) by less than ``herm_tol`` at mid-step, which keeps the
samples interpolable to well below 1 cm.

Units: km, km/s, s, km^3/s^2.  Inertial frame N with origin at the barycentre (e.g. J2000
axes).  Attitude matrices R map body-fixed vectors to N.
"""

import json
import hashlib
import time
import numpy as np

from . import _core

FATES = {0: "alive", 1: "impact_primary", 2: "impact_secondary", 3: "escape", 4: "failed"}
# the backward end of a span (time-reversed fates): reached the span's start alive; launched from a
# body's surface (the backward analogue of an impact); came in from beyond r_escape; failed
ORIGINS = {0: "start", 1: "launch_primary", 2: "launch_secondary", 3: "inbound", 4: "failed"}

GM_SUN = 1.32712440041e11   # km^3/s^2 (DE440)


# ── rotations ─────────────────────────────────────────────────────────────────

def quat_from_R(R):
    """Quaternions (scalar first) of rotation matrices R (n,3,3); R = R(q)."""
    R = np.asarray(R, dtype=float).reshape(-1, 3, 3)
    q = np.empty((len(R), 4))
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    for i, M in enumerate(R):
        t = tr[i]
        if t > 0:
            s = 2.0 * np.sqrt(1.0 + t)
            q[i] = [0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s]
        elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
            s = 2.0 * np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2])
            q[i] = [(M[2, 1] - M[1, 2]) / s, 0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s]
        elif M[1, 1] > M[2, 2]:
            s = 2.0 * np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2])
            q[i] = [(M[0, 2] - M[2, 0]) / s, (M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s]
        else:
            s = 2.0 * np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1])
            q[i] = [(M[1, 0] - M[0, 1]) / s, (M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s]
    q /= np.linalg.norm(q, axis=1)[:, None]
    # sign continuity
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def R_from_quat(q):
    q = np.asarray(q, dtype=float).reshape(-1, 4)
    q = q / np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def orthonormalize(R):
    """Nearest rotation matrices (polar decomposition) of R (n,3,3)."""
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


# ── exterior expansion of a polyhedron ────────────────────────────────────────

def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def _check_exterior(poly, sh, radii, ntest=2000, seed=0):
    """Relative potential and acceleration errors of ``sh`` against the polyhedron on spheres of the given
    radii (random orientations of a Fibonacci sphere, plus the equatorial circle, where a body's
    extremes usually are)."""
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    eq = np.c_[np.cos(th), np.sin(th), 0 * th]
    rep = {}
    for r in radii:
        Q = r * np.vstack([fibonacci_sphere(ntest) @ _random_rotation(rng), eq])
        Ue, Ae, _ = poly.field(Q)
        Us, As = sh.field(Q)
        e = np.linalg.norm(As - Ae, axis=1) / np.linalg.norm(Ae, axis=1)
        rep[f"r={r:g}"] = {"U_rel_max": float(np.abs(Us / Ue - 1).max()), "acc_rel_max": float(e.max()),
                           "acc_rel_median": float(np.median(e))}
    return rep


def fit_exterior(poly, r_fit, degree, npts=None, check_radii=None, method="mesh", order=0, threads=0):
    """Exterior spherical-harmonic expansion (``_core.SphHarm``, reference radius ``r_fit``) of a polyhedron's
    potential, valid outside its bounding sphere.  ``method="mesh"`` (default): the normalised Stokes
    coefficients of the uniform-density polyhedron from its volume integrals (divergence theorem and Gauss
    quadrature on every facet): exact up to the truncation at ``degree``, cost ~ facets * degree^3, no
    sampling and no ill-conditioning, so degrees of several hundred are fine; ``r_fit`` then only scales the
    coefficients (any radius above ``rmax``; ``order``: Gauss points per facet direction, 0 = automatic).
    ``method="lsq"``: least squares to the exact potential on ``npts`` (default 3 (N+1)^2) points of the sphere
    of radius ``r_fit`` (cost ~ points * facets; ill-conditioned beyond degree ~60).  Outside ``r_fit`` the
    truncation error is bounded by its value on that sphere (it is harmonic and vanishes at infinity).
    Returns ``(expansion, report)`` with the relative potential and acceleration errors at ``r_fit`` and
    ``check_radii`` (against the polyhedron)."""
    if r_fit <= poly.rmax:
        raise ValueError(f"r_fit {r_fit} must exceed the body's bounding radius {poly.rmax}")
    N = int(degree)
    if method == "mesh":
        sh = _core.SphHarm.from_mesh(np.ascontiguousarray(poly.vertices), np.ascontiguousarray(poly.facets),
                                     N, float(r_fit), poly.GM, int(order), int(threads))
        npts = 0
    elif method == "lsq":
        nc = (N + 1) * (N + 2) // 2
        npts = npts or 3 * (N + 1) ** 2
        P = r_fit * fibonacci_sphere(npts)
        U, A, _ = poly.field(P)
        B = _core.SphHarm.basis(N, r_fit, P)                 # [V..., W...]
        m_of = np.concatenate([[m for n in range(N + 1) for m in range(n + 1)]] * 2)
        keep = np.ones(2 * nc, bool)
        keep[nc:][m_of[nc:] == 0] = False                    # W_n0 == 0
        Bk = B[:, keep]
        sc = np.linalg.norm(Bk, axis=0)
        y = U * r_fit / poly.GM
        x, *_ = np.linalg.lstsq(Bk / sc, y, rcond=None)
        coef = np.zeros(2 * nc)
        coef[keep] = x / sc
        sh = _core.SphHarm(N, r_fit, poly.GM, coef[:nc].copy(), coef[nc:].copy(), True)
    else:
        raise ValueError("method must be 'mesh' or 'lsq'")
    rep = {"degree": N, "method": method, "r_fit_km": r_fit, "rmax_km": poly.rmax, "n_fit_points": npts}
    rep.update(_check_exterior(poly, sh, [r_fit] + list(check_radii or []), ntest=1000))
    return sh, rep


def truncate(sh, degree):
    """The expansion ``sh`` cut at a lower degree (the coefficients are indexed n(n+1)/2 + m)."""
    n = int(degree)
    if n > sh.degree:
        raise ValueError("cannot raise the degree")
    nc = (n + 1) * (n + 2) // 2
    return _core.SphHarm(n, sh.R, sh.GM, sh.Cn[:nc].copy(), sh.Sn[:nc].copy(), True)


def exterior_auto(poly, k=2.0, tol=1e-8, degrees=(10, 400), blend=0.04):
    """The exterior expansion of ``poly`` used by default for test particles: the volume-integral expansion
    (:func:`fit_exterior`) of the lowest degree whose acceleration error on the sphere r_in = k * rmax
    (independent test points, the equator included) is <= ``tol`` relative to the polyhedron (outside the sphere
    the error is smaller); blended with the polyhedron over [r_in, r_out = (1 + blend) r_in].
    ``degrees`` = (first degree tried, highest allowed).  The coefficients are computed at a degree, tested at it
    and at every lower degree (truncating: cheap), and if none meets ``tol`` the degree is raised by the
    geometric extrapolation of the error's decay, so the cost is about that of the final fit (~facets * degree^3;
    seconds at degree 100 with 15k facets, 1 thread).  The error falls like (rmax / r_in)^degree, i.e. degree
    ~ ln(1 / tol) / ln(k) at best.  Returns ``(sh, r_in, r_out, report)``; ``met_tol`` False means even the highest
    degree misses ``tol`` (the best is returned)."""
    r_in = k * poly.rmax
    N, Nmax = int(degrees[0]), int(degrees[-1])
    rng = np.random.default_rng(0)
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    Q = r_in * np.vstack([fibonacci_sphere(1500) @ _random_rotation(rng), np.c_[np.cos(th), np.sin(th), 0 * th]])
    Ae = poly.field(Q)[1]
    ae = np.linalg.norm(Ae, axis=1)
    err = lambda sh: float((np.linalg.norm(sh.field(Q)[1] - Ae, axis=1) / ae).max())
    V, F = np.ascontiguousarray(poly.vertices), np.ascontiguousarray(poly.facets)
    best = None
    while True:
        sh = _core.SphHarm.from_mesh(V, F, N, float(r_in), poly.GM)
        eN = err(sh)
        if eN <= tol:
            lo, hi = 2, N                       # the lowest degree meeting tol, by bisection (errors fall with the degree)
            while hi - lo > max(1, N // 50):
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if err(truncate(sh, mid)) <= tol else (mid, hi)
            best = (sh if hi == N else truncate(sh, hi), err(sh if hi == N else truncate(sh, hi)), hi)
            break
        best = (sh, eN, N)
        if N >= Nmax:
            break
        # raise the degree: extrapolate the error's geometric decay over the upper half (plateaus happen: grow by 1.5 then)
        h = N // 2
        slope = np.log(max(eN, 1e-300) / max(err(truncate(sh, h)), 1e-300)) / (N - h)
        Nn = N + 1.1 * np.log(tol / eN) / slope + 3 if slope < -1e-3 else 1.5 * N
        N = int(min(Nmax, max(np.ceil(1.15 * N), min(np.ceil(Nn), 2 * N))))
    sh, e, N = best
    rep = {"degree": N, "method": "mesh", "r_fit_km": r_in, "rmax_km": poly.rmax}
    rep.update(_check_exterior(poly, sh, [r_in, r_in * (1 + blend), 2 * r_in, 5 * r_in, 20 * r_in], ntest=1000))
    rep.update(k=k, r_in_km=r_in, r_out_km=(1 + blend) * r_in, tol=tol, met_tol=bool(e <= tol))
    return sh, r_in, (1 + blend) * r_in, rep


def _random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


# ── binary trajectory ─────────────────────────────────────────────────────────

class BinaryTrajectory:
    """The binary tabulated in the barycentric inertial frame (km, km/s, rad/s).

    Attributes ``et`` (n,), ``primary_pos/vel``, ``secondary_pos/vel`` (n,3),
    ``primary_R``, ``secondary_R`` (n,3,3) body->N, ``primary_w``, ``secondary_w`` (n,3)
    body-frame angular velocities — the arrays ``save`` writes to one ``.npz``.
    """

    KEYS = ("et", "primary_pos", "primary_vel", "secondary_pos", "secondary_vel",
            "primary_R", "secondary_R", "primary_w", "secondary_w")

    def __init__(self, **arrays):
        for k in self.KEYS:
            setattr(self, k, np.asarray(arrays[k], dtype=float))
        self.meta = arrays.get("meta", {})

    @classmethod
    def from_results(cls, results, et0=0.0, meta=None):
        """From :class:`SimulationResults` (inertial frame N = the frame of ``A_to_N``).

        ``et0`` is the epoch of simulation time 0.  Uses the state convention of the C++
        core: velocity = inertial relative velocity in A coordinates; the secondary's
        angular velocity is stored in A coordinates (state[9:12]).
        """
        Mc, Ms = results._Mc, results._Ms
        nu = Ms / (Mc + Ms)
        AN = orthonormalize(results.A_to_N)
        BA = orthonormalize(results.B_to_A)
        r_A = results.position / 1000.0
        v_A = results.velocity / 1000.0
        r_N = np.einsum("nij,nj->ni", AN, r_A)
        v_N = np.einsum("nij,nj->ni", AN, v_A)
        wA = results.omega_primary
        wS_A = results.omega_secondary            # secondary spin in A coordinates
        wS_B = np.einsum("nji,nj->ni", BA, wS_A)
        out = cls(et=et0 + results.times,
                  primary_pos=-nu * r_N, primary_vel=-nu * v_N,
                  secondary_pos=(1 - nu) * r_N, secondary_vel=(1 - nu) * v_N,
                  primary_R=AN, secondary_R=AN @ BA, primary_w=wA, secondary_w=wS_B,
                  meta=meta or {})
        out.nu = nu
        return out

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        arrays = {k: d[k] for k in cls.KEYS}
        meta = json.loads(str(d["meta"])) if "meta" in d else {}
        return cls(meta=meta, **arrays)

    def save(self, path, meta=None):
        m = dict(self.meta)
        m.update(meta or {})
        np.savez(path, meta=json.dumps(m), **{k: getattr(self, k) for k in self.KEYS})

    def tables(self, t_ref=0.0):
        """C++ Hermite tables (primary, secondary) with time origin ``t_ref``."""
        t = self.et - t_ref
        A = _core.HermiteTable(t, self.primary_pos, self.primary_vel, quat_from_R(self.primary_R), self.primary_w)
        B = _core.HermiteTable(t, self.secondary_pos, self.secondary_vel, quat_from_R(self.secondary_R), self.secondary_w)
        return A, B

    def interpolate(self, et):
        """Positions and attitudes at ``et`` with the same rule the particles saw:
        returns (primary_pos, primary_R, secondary_pos, secondary_R)."""
        A, B = self.tables(self.et[0])
        t = np.atleast_1d(np.asarray(et, dtype=float)) - self.et[0]
        pa, _, Ra = A.eval(t)
        pb, _, Rb = B.eval(t)
        return pa, Ra, pb, Rb


# ── Sun ───────────────────────────────────────────────────────────────────────

class SunEphemeris:
    """The Sun relative to the binary's barycentre (km, km/s), tabulated."""

    def __init__(self, et, pos, vel):
        self.et = np.asarray(et, dtype=float)
        self.pos = np.asarray(pos, dtype=float)
        self.vel = np.asarray(vel, dtype=float)

    @classmethod
    def from_spice(cls, et0, et1, step=3600.0, center="DIDYMOS_BARYCENTER", frame="J2000",
                   fallback=None):
        """Sample SPICE (kernels already furnished) from et0 to et1 every ``step`` s.

        ``fallback=(primary, secondary, nu)``: if ``center`` has no ephemeris, use the
        barycentre ``(1-nu) primary + nu secondary`` of the two bodies' SPICE states
        (``self.source`` says which was used)."""
        import spiceypy as sp
        n = int(np.ceil((et1 - et0) / step)) + 1
        et = et0 + step * np.arange(n)
        try:
            st = np.array([sp.spkezr("SUN", t, frame, "NONE", center)[0] for t in et])
            src = f"SPICE SUN wrt {center}, {frame}, geometric"
        except Exception:
            if fallback is None:
                raise
            p, q, nu = fallback
            sa = np.array([sp.spkezr("SUN", t, frame, "NONE", p)[0] for t in et])
            sb = np.array([sp.spkezr("SUN", t, frame, "NONE", q)[0] for t in et])
            st = (1 - nu) * sa + nu * sb
            src = (f"SPICE SUN wrt the barycentre (1-nu) {p} + nu {q}, nu = {nu:.6g} ({center} has no "
                   f"ephemeris in the loaded kernels), {frame}, geometric")
        out = cls(et, st[:, :3], st[:, 3:])
        out.source = src
        return out

    @classmethod
    def fixed(cls, et0, et1, pos):
        """A Sun fixed in the inertial frame (tests)."""
        et = np.array([et0, et1], dtype=float)
        p = np.tile(np.asarray(pos, dtype=float), (2, 1))
        return cls(et, p, np.zeros_like(p))

    def table(self, t_ref=0.0):
        return _core.HermiteTable(self.et - t_ref, self.pos, self.vel)


# ── precomputed gravity table ─────────────────────────────────────────────────

TABLE_VERSION = 1
# altitude bands (km above the facets) of the accuracy report: 0.1-1 m, 1-5 m, 5-20 m, 20-100 m, > 100 m
BANDS_KM = (1e-4, 1e-3, 5e-3, 2e-2, 1e-1, np.inf)


def mesh_hash(poly):
    """Hash of a polyhedron's vertices, facets and GM (identifies the mesh a table was built from)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(poly.vertices, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(poly.facets, dtype=np.int32).tobytes())
    h.update(np.float64(poly.GM).tobytes())
    return h.hexdigest()[:32]


class GravityTable:
    """A polyhedron's gravity tabulated on a uniform Cartesian grid in its body frame (see :func:`tabulate`), for
    ``ParticleField(..., table={body: table})``.  ``core`` is the C++ table; ``meta`` the build parameters and
    ``report`` the build cost and the measured interpolation error."""

    def __init__(self, core, meta, report=None):
        self.core, self.meta, self.report = core, dict(meta), report or {}

    n_nodes = property(lambda s: s.core.n_nodes)
    nbytes = property(lambda s: s.core.nbytes)
    spacing = property(lambda s: s.core.spacing)
    half = property(lambda s: np.array(s.core.half))      # (hx, hy, hz) km

    def field(self, points):
        """(U, acceleration, ok) at body-frame points (n,3) km; NaN / False outside the box or in a cell not
        tabulated (deep inside the body).  The acceleration is the exact gradient of the interpolated U."""
        return self.core.field(np.ascontiguousarray(np.atleast_2d(points), dtype=float))

    def check(self, poly, mesh=True):
        """Raise ValueError unless this table was built from ``poly`` (same vertices, facets, GM); with
        ``mesh=False`` only the GM must match (a table of a fine mesh for a body whose polyhedron is coarser)."""
        if mesh and self.meta["mesh_hash"] != mesh_hash(poly):
            raise ValueError("this GravityTable was built from a different mesh / GM than the polyhedron given")
        if abs(self.core.GM - poly.GM) > 1e-12 * abs(poly.GM):
            raise ValueError(f"this GravityTable has GM {self.core.GM}, the polyhedron {poly.GM}")

    def save(self, path):
        """One .npz: the node data (U, ax, ay, az) and the metadata (mesh hash, GM, spacing, n, version)."""
        meta = dict(self.meta, version=TABLE_VERSION, n=list(self.core.n), spacing_km=self.core.spacing, GM=self.core.GM,
                    mixed=self.core.mixed, margin=self.core.margin)
        np.savez(path, meta=json.dumps(meta), report=json.dumps(self.report), data=self.core.data)

    @classmethod
    def load(cls, path, poly=None, mesh=True):
        """Load a saved table; with ``poly`` refuse (ValueError) one built from another mesh / GM (``mesh=False``:
        only GM)."""
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        if meta.get("version") != TABLE_VERSION:
            raise ValueError(f"unsupported GravityTable version {meta.get('version')} (this code reads {TABLE_VERSION})")
        core = _core.GravityTable(tuple(meta["n"]), meta["spacing_km"], meta["GM"], d["data"], meta["mixed"], meta["margin"])
        t = cls(core, meta, json.loads(str(d["report"])))
        if poly is not None:
            t.check(poly, mesh)
        return t


def _check_points(poly, n, lo, hi, half, rng):
    """n random points between altitude lo and hi (km, log-uniform) above random facets (along the facet normal),
    outside the body and inside the box (half-widths ``half`` (3,))."""
    V, F = poly.vertices, poly.facets
    T = V[F]
    cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = np.linalg.norm(cr, axis=1)
    out = np.empty((0, 3))
    for _ in range(50):
        m = 2 * n
        f = rng.choice(len(F), m, p=area / area.sum())
        u = rng.random((m, 2)); flip = u.sum(1) > 1; u[flip] = 1 - u[flip]
        q = T[f, 0] + u[:, :1] * (T[f, 1] - T[f, 0]) + u[:, 1:] * (T[f, 2] - T[f, 0])
        hi_ = np.minimum(hi, max(2 * lo, half.min() - poly.rmax))
        alt = lo * (hi_ / lo) ** rng.random(m)
        P = q + alt[:, None] * (cr[f] / area[f, None])
        P = P[(np.abs(P / half).max(1) < 0.999) & ~poly.inside(P)]
        out = np.concatenate([out, P])
        if len(out) >= n:
            break
    return out[:n]


def _rel_err(table, poly, P):
    _, A, ok = table.field(P)
    Ae = poly.field(P)[1]
    return (np.linalg.norm(A - Ae, axis=1) / np.linalg.norm(Ae, axis=1))[ok], int((~ok).sum())


def table_error(table, poly, n=300, bands=BANDS_KM, seed=0):
    """Interpolation error of ``table`` against the exact ``poly``: {band label: {n, max, median, p99, n_missing}} of
    the relative acceleration error |a_table - a_exact| / |a_exact| at n random points per altitude band (km above the
    facets; default 0.1-1, 1-5, 5-20, 20-100, >100 m) inside the box, and ``box_faces``: the same on the faces of
    the box (just inside), i.e. the size of the jump where the force model hands over to the exact polyhedron."""
    rng = np.random.default_rng(seed)
    rep = {}

    def stats(e, miss):
        return {"n": len(e), "n_missing": miss, "max": float(e.max()) if len(e) else np.nan,
                "median": float(np.median(e)) if len(e) else np.nan, "p99": float(np.quantile(e, 0.99)) if len(e) else np.nan}
    for lo, hi in zip(bands[:-1], bands[1:]):
        label = f"{lo * 1e3:g}-{hi * 1e3:g} m" if np.isfinite(hi) else f">{lo * 1e3:g} m"
        rep[label] = stats(*_rel_err(table, poly, _check_points(poly, n, lo, hi, table.half, rng)))
    P = rng.uniform(-1, 1, (n, 3)) * table.half
    ax = rng.integers(0, 3, n)
    P[np.arange(n), ax] = rng.choice([-1, 1], n) * table.half[ax] * (1 - 1e-9)
    rep["box_faces"] = stats(*_rel_err(table, poly, P[~poly.inside(P)]))
    # the hand-over to the polyhedron next to the surface: points answered by the table with a face neighbour cell not
    h = table.spacing
    P = _check_points(poly, 20 * n, 1e-4, 6 * h, table.half, rng)
    ok = table.field(P)[2]
    edge = np.zeros(len(P), bool)
    for k in range(3):
        for s in (-1, 1):
            Q = P.copy(); Q[:, k] += s * h
            edge |= ~table.field(Q)[2]
    P = P[ok & edge][:n]
    rep["handover"] = stats(*_rel_err(table, poly, P))
    return rep


def tabulate(poly, spacing, half=None, n_check=300, bands=BANDS_KM, seed=0, threads=0, mixed=True, margin=0):
    """Tabulate ``poly``'s gravity on a uniform Cartesian grid for constant-time evaluation (km, body frame);
    returns a :class:`GravityTable` whose ``report`` holds the build cost and the measured interpolation error.

    The potential U and its gradient are computed (one polyhedron evaluation) at every node of the dense grid of
    ``spacing`` over the box [-hx, hx] x [-hy, hy] x [-hz, hz] (``half``: a number for a cube or (hx, hy, hz); default
    2 rmax; e.g. a flat box (2.5 rmax, 2.5 rmax, 1.1 rmax) for material around the equator) and interpolated by tricubic Hermite
    polynomials; the acceleration is the exact gradient of the interpolant (conservative, continuous).  The
    mixed derivatives the Hermite cell needs are finite differences of the tabulated gradients (``mixed=False``:
    zero, first-order accurate).  Memory 64 B x the number of nodes (2 hx / spacing + 1) (2 hy / spacing + 1) (2 hz / spacing + 1);
    build time ~ nodes outside the body x facets (nodes inside are not evaluated).  Every cell with a node inside
    the body, and ``margin`` more layers of cells, is unused: there, and outside the box, ParticleField uses what
    it does without a table (its polyhedron).  The report's ``handover`` is the table's error in the usable cells
    next to unused ones (the acceleration jump there)."""
    half = np.broadcast_to(np.asarray(2.0 * poly.rmax if half is None else half, dtype=float), (3,)).copy()
    if not (half > 0).all():
        raise ValueError(f"half-widths must be positive, got {half}")
    t0 = time.time()
    core = _core.GravityTable.build(poly, float(spacing), tuple(half), int(threads), bool(mixed), int(margin))
    build_s = time.time() - t0
    import os
    nthr = int(threads) or int(os.environ.get("OMP_NUM_THREADS", 0)) or os.cpu_count()
    meta = {"mesh_hash": mesh_hash(poly), "n_facets": int(poly.n_facets)}
    t = GravityTable(core, meta)
    t.report = {"errors": table_error(t, poly, n_check, bands, seed) if n_check else {},
                "build_s": build_s, "threads": nthr, "n_facets": int(poly.n_facets), "n_nodes": int(core.n_nodes),
                "nbytes": int(core.nbytes), "n_evaluated": int(core.n_evaluated), "n_valid": int(core.n_valid), "margin": int(margin), "spacing_km": float(spacing), "half_km": list(core.half),
                "rmax_km": float(poly.rmax), "mixed": bool(mixed)}
    return t


# ── particles ─────────────────────────────────────────────────────────────────

def force_config(primary=True, secondary=True, sun_tide=True, srp=True, eclipse=True):
    c = _core.ForceConfig()
    c.primary, c.secondary, c.sun_tide, c.srp, c.eclipse = primary, secondary, sun_tide, srp, eclipse
    c.GM_sun = GM_SUN
    return c


def integ_config(**kw):
    """IntegConfig with defaults rtol 1e-12, atol 1e-10 km / 1e-13 km/s, hmax 1800 s,
    herm_tol 2e-6 km (2 mm), r_escape 50 km, sub_dt 20 s, method 0 (Prince-Dormand RK8(7); 1: Dormand-Prince RK5(4)),
    safe_step False (True: the step-size controller also predicts the herm_tol limit and does not grow the step right after
    a rejection: far fewer rejected steps, ~1.7x cheaper at the fine setting, same accuracy); any field can be overridden."""
    c = _core.IntegConfig()
    for k, v in kw.items():
        if not hasattr(c, k):
            raise AttributeError(f"IntegConfig has no field {k!r}")
        setattr(c, k, v)
    return c


def sh_field(degree, R, GM, C=None, S=None):
    """A pure spherical-harmonic field (``_core.SphHarm``) for ``ParticleField(gravity="sh", sh={0: ...})``:
    ``degree`` N, reference radius ``R`` (km), ``GM`` (km^3/s^2) and fully normalised coefficients ``C`` / ``S``,
    each a dict {(n, m): value} or an array of (N+1)(N+2)/2 entries (index n(n+1)/2+m).  C_00 = 1; anything not
    given is 0 (degree 1 = a centre-of-mass offset, 0 by default), so ``sh_field(0, R, GM)`` is a point mass.  The field is singular at the origin (a particle reaching it ends FAILED)."""
    nc = (degree + 1) * (degree + 2) // 2
    out = []
    for X, one in ((C, 1.0), (S, 0.0)):
        a = np.zeros(nc)
        if X is not None and not isinstance(X, dict):
            a = np.array(X, float)
            if a.shape != (nc,):
                raise ValueError(f"need {nc} coefficients for degree {degree}")
        for (n, m), v in (X.items() if isinstance(X, dict) else ()):
            if not (0 <= m <= n <= degree):
                raise ValueError(f"no coefficient ({n}, {m}) at degree {degree}")
            a[n * (n + 1) // 2 + m] = v
        if one:
            a[0] = 1.0
        out.append(a)
    return _core.SphHarm(degree, float(R), float(GM), out[0], out[1], True)


class ParticleField:
    """The force field of a tabulated binary (+ Sun) for test particles.

    Parameters
    ----------
    binary : BinaryTrajectory
    primary, secondary : _core.Polyhedron or None
        The bodies' meshes in their body frames (the frames of ``primary_R`` / ``secondary_R``).
    sun : SunEphemeris or None
    force : _core.ForceConfig (see :func:`force_config`)
    collision : {0: mesh, 1: mesh} or None
        Optional per-body collision meshes (``_core.CollisionMesh`` or ``_core.Polyhedron``; a
        missing key or None keeps that body's gravity mesh), in the same body frame as the gravity
        mesh.  Gravity stays on ``primary`` / ``secondary``; impacts, launches, the starts-inside
        check and eclipses use the collision mesh.  A particle can be inside one mesh and outside
        the other: inside the collision mesh at the start it FAILS, inside only the gravity mesh it
        flies on in the polyhedron's (finite, smooth) interior field until it meets the collision
        surface.  Use a coarse gravity mesh with a fine collision mesh (``_core.CollisionMesh``
        holds no gravity tables, so millions of facets are fine).
    table : {0: GravityTable, 1: GravityTable} or None
        Optional per-body precomputed gravity (:func:`tabulate`, built from that body's gravity mesh; checked):
        inside the table's box it replaces the polyhedron (constant time per evaluation) wherever the
        cell is usable (not in cells touching the surface); outside it the field is what it is without a table (exact, or the ``gravity="hybrid"``
        expansion).  A body with a table has no solid-angle sum, so its starts-inside check and
        impacts use its collision mesh (the gravity polyhedron's own facets unless ``collision`` gives one).
        The table must come from this body's polyhedron (mesh hash checked) unless ``table_mesh_check=False``, which
        only checks the GM: then the table can be built from a fine polyhedron while ``primary`` / ``secondary`` (the
        fallback in the cells cut by the surface and outside the box) is a coarse, cheap one.
    fast_field : bool
        True: evaluate the gravity polyhedra with the vectorised field (``Polyhedron.fast = True``; set on the
        ``primary`` / ``secondary`` objects given): the same sums with inlined log / atan2 (~1 ulp), 1.2-1.3x faster, equal to the
        original loops to ~1e-15 relative (both carry the same cancellation error far from the body).  Default False (the original loops).
    """

    def __init__(self, binary, primary, secondary, sun=None, force=None, gravity="hybrid", exterior=None,
                 k=2.0, tol=1e-8, blend=0.04, collision=None, table=None, table_mesh_check=True,
                 fast_field=False, sh=None):
        """``gravity``: "hybrid" (default) — each body's exact polyhedron inside the switch radius
        r_in = k * rmax of its centre (rmax: the body's bounding radius), an exterior
        spherical-harmonic expansion fitted to the same polyhedron (error <= tol on the switch
        sphere) outside r_out = (1 + blend) * r_in, C2-blended in between (see
        :func:`exterior_auto`); "exact" — the polyhedron everywhere.  ``k`` (> 1; default 2) and
        ``blend`` (> 0; default 0.04) are one value for both bodies or a dict {0: primary's, 1:
        secondary's}: a larger k moves the far field out (more exact-polyhedron evaluations, a
        lower degree fit); a smaller one is cheaper.  ``exterior``: precomputed {0 or 1: (SphHarm,
        r_in, r_out)} to skip the fits.  ``self.gravity_report`` describes the result (degree,
        r_in_km, r_out_km, errors per body)."""
        self.binary, self.primary, self.secondary, self.sun = binary, primary, secondary, sun
        if fast_field:
            for P in (primary, secondary):
                if P is not None:
                    P.fast = True
        self.force = force or force_config(sun_tide=sun is not None, srp=sun is not None)
        self.t_ref = float(binary.et[0])
        self._A, self._B = binary.tables(self.t_ref)
        self._S = sun.table(self.t_ref) if sun is not None else None
        self.sh = dict(sh or {})
        if gravity == "sh":
            if not self.sh or set(self.sh) - {0, 1}:
                raise ValueError("gravity='sh' needs sh={0 and / or 1: SphHarm}")
            for b in self.sh:
                if (primary, secondary)[b] is not None:
                    raise ValueError(f"body {b} has an SH field: pass None for its polyhedron")
        elif self.sh:
            raise ValueError("sh is for gravity='sh'")
        self.model = _core.ForceModel(primary, secondary, self._A, self._B, self._S, self.force)
        for b, H in self.sh.items():
            self.model.set_sh(b, H)
        self.collision = {}
        for b, M in dict(collision or {}).items():
            if b not in (0, 1):
                raise ValueError("collision keys must be 0 (primary) and 1 (secondary)")
            if M is None:
                continue
            if (primary, secondary)[b] is None and b not in self.sh:
                raise ValueError(f"collision mesh given for body {b}, which has no gravity mesh")
            self.model.set_collision(b, M)
            self.collision[b] = M
        self.table = {}
        for b, T in dict(table or {}).items():
            if b not in (0, 1):
                raise ValueError("table keys must be 0 (primary) and 1 (secondary)")
            if T is None:
                continue
            if (primary, secondary)[b] is None:
                raise ValueError(f"table given for body {b}, which has no gravity mesh")
            T.check((primary, secondary)[b], table_mesh_check)
            self.model.set_table(b, T.core)
            self.table[b] = T
        if gravity not in ("hybrid", "exact", "sh"):
            raise ValueError("gravity must be 'hybrid', 'exact' or 'sh'")
        self.gravity = gravity
        self.exterior, self.gravity_report = {}, {"mode": gravity}
        if gravity == "hybrid":
            given = dict(exterior or {})
            for b, P in ((0, primary), (1, secondary)):
                if P is None:
                    continue
                if b in given:
                    self.exterior[b] = given[b]
                    self.gravity_report[b] = {"given": True}
                else:
                    kb = k[b] if isinstance(k, dict) else k
                    bl = blend[b] if isinstance(blend, dict) else blend
                    if not kb > 1 or not bl > 0:
                        raise ValueError(f"body {b}: k must be > 1 and blend > 0 (got k={kb}, blend={bl})")
                    sh, r_in, r_out, rep = exterior_auto(P, k=float(kb), tol=tol, blend=float(bl))
                    self.exterior[b] = (sh, r_in, r_out)
                    self.gravity_report[b] = rep
            for b, (sh, r_in, r_out) in self.exterior.items():
                if r_in < sh.R * (1 - 1e-12):
                    raise ValueError("r_in must be >= the expansion's reference (fit) radius")
                self.model.set_exterior(int(b), sh, float(r_in), float(r_out))

    def set_sh(self, body, Cn=None, Sn=None, GM=None):
        """Change body's SH coefficients (normalised, (N+1)(N+2)/2 each, index n(n+1)/2+m; None keeps) and / or GM
        in place, between flights: cheap, nothing else is rebuilt.  C_00 must stay 1 (ValueError otherwise)."""
        H = self.sh[body]
        Cn = H.Cn if Cn is None else np.ascontiguousarray(Cn, float)
        if Cn.size and abs(Cn[0] - 1.0) > 1e-9:
            raise ValueError("C_00 must be 1")
        Sn = H.Sn if Sn is None else np.ascontiguousarray(Sn, float)
        H.set_coefficients(Cn, Sn, -1.0 if GM is None else float(GM))

    def accel(self, et, r, cr_am=0.0, exact=False):
        """Acceleration (km/s^2) at inertial points r (n,3); also the solid-angle sums (of the
        gravity meshes: 4 pi inside, 0 outside; 0 where a table is used) and the shadow flag (0 lit, 1
        primary's shadow, 2 secondary's; cast by the collision meshes).  ``exact``: ignore the gravity
        tables (the polyhedron's own field), for checking them."""
        r = np.atleast_2d(np.asarray(r, dtype=float))
        et = np.broadcast_to(np.asarray(et, dtype=float), (len(r),)) - self.t_ref
        cram = np.broadcast_to(np.asarray(cr_am, dtype=float), (len(r),))
        self.model.use_tables(not exact)
        try:
            return self.model.accel(np.ascontiguousarray(et), r, np.ascontiguousarray(cram))
        finally:
            self.model.use_tables(True)

    def integrate_span(self, et0, state0, et_start, et_end, cr_am, cfg=None):
        """Integrate each particle from its state at ``et0`` backward to ``et_start`` and forward
        to ``et_end`` (any et0 inside the span).  The samples of a particle are one increasing
        ``et`` series from ``origin_et`` to ``fate_et``.  Returns the dict of :meth:`integrate`
        plus ``origin`` (str, see ``ORIGINS``), ``origin_code``, ``origin_et``, ``origin_site``
        (the body-fixed launch site, NaN if none)."""
        n = len(np.atleast_1d(et0))
        b = lambda x: np.ascontiguousarray(np.broadcast_to(np.asarray(x, dtype=float), (n,)))
        y0 = np.asarray(state0, dtype=float).reshape(n, 6)
        d = _core.integrate_particles_span(self.model, b(et0) - self.t_ref, y0, b(et_start) - self.t_ref,
                                           b(et_end) - self.t_ref, b(cr_am), cfg or integ_config())
        return self._finish(dict(d), origins=True)

    def _finish(self, d, origins=False):
        d["et"] = d["et"] + self.t_ref
        d["fate_et"] = d["fate_et"] + self.t_ref
        d["pos"], d["vel"] = d["state"][:, :3], d["state"][:, 3:]
        del d["state"]
        d["fate_code"] = d["fate"]
        d["fate"] = np.array([FATES[int(c)] for c in d["fate_code"]])
        if origins:
            d["origin_et"] = d["origin_et"] + self.t_ref
            d["origin_code"] = d["origin"]
            d["origin"] = np.array([ORIGINS[int(c)] for c in d["origin_code"]])
            bad = d["origin_code"] != 1
            bad &= d["origin_code"] != 2
            d["origin_site"][bad] = np.nan
        else:
            for k in ("origin", "origin_et", "origin_site"):
                d.pop(k, None)
        return d

    def integrate(self, et0, state0, et1, cr_am, cfg=None):
        """Integrate particles from et0 to et1 (backward if et1 < et0); returns a dict with ``offsets, et, pos, vel, fate (str),
        fate_code, fate_et, fate_site, n_steps, n_reject, n_eval, wall_s``."""
        n = len(np.atleast_1d(et0))
        et0 = np.broadcast_to(np.asarray(et0, dtype=float), (n,)) - self.t_ref
        et1 = np.broadcast_to(np.asarray(et1, dtype=float), (n,)) - self.t_ref
        cram = np.broadcast_to(np.asarray(cr_am, dtype=float), (n,))
        y0 = np.asarray(state0, dtype=float).reshape(n, 6)
        d = _core.integrate_particles(self.model, np.ascontiguousarray(et0), y0, np.ascontiguousarray(et1),
                                      np.ascontiguousarray(cram), cfg or integ_config())
        return self._finish(dict(d))


def save_particle_chunk(path, ids, diameter_m, density_kg_m3, albedo, cr_am_m2_kg,
                        et0, state0, result, meta):
    """Write a chunk of integrated particles to one ``.npz``: their inputs, fates (and origins,
    backward), and samples (``et``, ``pos``, ``vel`` concatenated; ``offsets`` per particle)."""
    np.savez(path, meta=json.dumps(meta),
             id=np.asarray(ids, dtype=np.int64),
             diameter_m=np.asarray(diameter_m, float), density_kg_m3=np.asarray(density_kg_m3, float),
             albedo=np.asarray(albedo, float), cr_am_m2_kg=np.asarray(cr_am_m2_kg, float),
             et0=np.asarray(et0, float), state0=np.asarray(state0, float),
             fate=np.asarray(result["fate"]).astype("U16"), fate_et=result["fate_et"],
             fate_site=result["fate_site"], offsets=result["offsets"].astype(np.int64),
             et=result["et"], pos=result["pos"], vel=result["vel"],
             **({k: (np.asarray(result[k]).astype("U16") if k == "origin" else result[k])
                 for k in ("origin", "origin_et", "origin_site") if k in result}))
