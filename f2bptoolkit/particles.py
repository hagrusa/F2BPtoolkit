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

Gravity always comes from the polyhedra; impacts, launch sites, the starts-inside check and
the eclipses use each body's collision mesh, which is its gravity mesh unless a (typically
finer) one is given with ``ParticleField(..., collision=...)``.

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


def fit_exterior(poly, r_fit, degree, npts=None, check_radii=None):
    """Fit an exterior spherical-harmonic expansion (``_core.SphHarm``, reference radius
    ``r_fit``) to a polyhedron's exact potential on the sphere of radius ``r_fit`` (km, must
    enclose the body).  Outside that sphere the expansion's error is bounded by its error on
    it (the error is harmonic and vanishes at infinity); returns ``(expansion, report)`` with
    the relative potential and acceleration errors on the sphere and at ``check_radii``."""
    if r_fit <= poly.rmax:
        raise ValueError(f"r_fit {r_fit} must exceed the body's bounding radius {poly.rmax}")
    N = int(degree)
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
    sh = _core.SphHarm(N, r_fit, poly.GM, coef[:nc].copy(), coef[nc:].copy())
    rep = {"degree": N, "r_fit_km": r_fit, "rmax_km": poly.rmax, "n_fit_points": npts}
    rng = np.random.default_rng(0)
    for r in [r_fit] + list(check_radii or []):
        Q = r * fibonacci_sphere(2000) @ _random_rotation(rng)
        Ue, Ae, _ = poly.field(Q)
        Us, As = sh.field(Q)
        rep[f"r={r:g}"] = {"U_rel_max": float(np.abs(Us / Ue - 1).max()),
                           "acc_rel_max": float((np.linalg.norm(As - Ae, axis=1) / np.linalg.norm(Ae, axis=1)).max()),
                           "acc_rel_median": float(np.median(np.linalg.norm(As - Ae, axis=1) / np.linalg.norm(Ae, axis=1)))}
    return sh, rep


def exterior_auto(poly, k=2.0, tol=1e-8, degrees=(10, 15, 20, 25, 30, 35, 40, 50, 60), blend=0.04):
    """The exterior expansion of ``poly`` used by default for test particles: fitted on the sphere
    r_in = k * rmax, the lowest degree in ``degrees`` whose acceleration error on that sphere
    (independent test points) is <= ``tol`` relative to the polyhedron; blended with the
    polyhedron over [r_in, r_out = (1 + blend) r_in].  Returns ``(sh, r_in, r_out, report)``."""
    r_in = k * poly.rmax
    best = None
    for N in degrees:
        sh, rep = fit_exterior(poly, r_in, N, check_radii=[r_in * (1 + blend), 2 * r_in, 5 * r_in, 20 * r_in])
        best = (sh, rep)
        if rep[f"r={r_in:g}"]["acc_rel_max"] <= tol:
            break
    sh, rep = best
    rep.update(k=k, r_in_km=r_in, r_out_km=(1 + blend) * r_in, tol=tol,
               met_tol=bool(rep[f"r={r_in:g}"]["acc_rel_max"] <= tol))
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


# ── particles ─────────────────────────────────────────────────────────────────

def force_config(primary=True, secondary=True, sun_tide=True, srp=True, eclipse=True):
    c = _core.ForceConfig()
    c.primary, c.secondary, c.sun_tide, c.srp, c.eclipse = primary, secondary, sun_tide, srp, eclipse
    c.GM_sun = GM_SUN
    return c


def integ_config(**kw):
    """IntegConfig with defaults rtol 1e-12, atol 1e-10 km / 1e-13 km/s, hmax 1800 s,
    herm_tol 2e-6 km (2 mm), r_escape 50 km, sub_dt 20 s; any field can be overridden."""
    c = _core.IntegConfig()
    for k, v in kw.items():
        if not hasattr(c, k):
            raise AttributeError(f"IntegConfig has no field {k!r}")
        setattr(c, k, v)
    return c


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
    """

    def __init__(self, binary, primary, secondary, sun=None, force=None, gravity="hybrid", exterior=None,
                 k=2.0, tol=1e-8, blend=0.04, collision=None):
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
        self.force = force or force_config(sun_tide=sun is not None, srp=sun is not None)
        self.t_ref = float(binary.et[0])
        self._A, self._B = binary.tables(self.t_ref)
        self._S = sun.table(self.t_ref) if sun is not None else None
        self.model = _core.ForceModel(primary, secondary, self._A, self._B, self._S, self.force)
        self.collision = {}
        for b, M in dict(collision or {}).items():
            if b not in (0, 1):
                raise ValueError("collision keys must be 0 (primary) and 1 (secondary)")
            if M is None:
                continue
            if (primary, secondary)[b] is None:
                raise ValueError(f"collision mesh given for body {b}, which has no gravity mesh")
            self.model.set_collision(b, M)
            self.collision[b] = M
        if gravity not in ("hybrid", "exact"):
            raise ValueError("gravity must be 'hybrid' or 'exact'")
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

    def accel(self, et, r, cr_am=0.0):
        """Acceleration (km/s^2) at inertial points r (n,3); also the solid-angle sums (of the
        gravity meshes: 4 pi inside, 0 outside) and the shadow flag (0 lit, 1 primary's shadow, 2
        secondary's; cast by the collision meshes)."""
        r = np.atleast_2d(np.asarray(r, dtype=float))
        et = np.broadcast_to(np.asarray(et, dtype=float), (len(r),)) - self.t_ref
        cram = np.broadcast_to(np.asarray(cr_am, dtype=float), (len(r),))
        return self.model.accel(np.ascontiguousarray(et), r, np.ascontiguousarray(cram))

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
