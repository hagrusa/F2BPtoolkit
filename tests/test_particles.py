"""Tests of the test-particle feature: polyhedron gravity, mesh intersection, Hermite
tables, the particle force model and integrator, fates, and the binary tabulation."""

import numpy as np
import pytest

core = pytest.importorskip("f2bptoolkit._core")
if not hasattr(core, "Polyhedron"):
    pytest.skip("C++ extension built without test particles", allow_module_level=True)

from f2bptoolkit import particles as tp
from f2bptoolkit import mesh as fmesh

pytestmark = pytest.mark.integration


# ── meshes ────────────────────────────────────────────────────────────────────

def icosphere(subdiv=3, radius=1.0, axes=(1.0, 1.0, 1.0)):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
         (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(subdiv):
        cache, F2 = {}, []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = V[i] + V[j]
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    V = np.array(V) * radius * np.asarray(axes)
    return V, np.array(F)


def cube(side=1.0):
    h = side / 2
    V = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    # vertex index = 4*ix + 2*iy + iz
    F = np.array([[0, 1, 3], [0, 3, 2],        # x = -h  (normal -x)
                  [4, 6, 7], [4, 7, 5],        # x = +h
                  [0, 4, 5], [0, 5, 1],        # y = -h
                  [2, 3, 7], [2, 7, 6],        # y = +h
                  [0, 2, 6], [0, 6, 4],        # z = -h
                  [1, 5, 7], [1, 7, 3]])       # z = +h
    return V, F


# ── polyhedron gravity ────────────────────────────────────────────────────────

def test_mesh_checks_and_mass_properties():
    V, F = cube(2.0)
    assert fmesh.check_closed(F)[0]
    vol, com, I = fmesh.mass_properties(V, F)
    assert vol == pytest.approx(8.0)
    assert np.allclose(com, 0)
    assert np.allclose(I, np.eye(3) * 8 * (4 + 4) / 12)       # M (a^2+b^2)/12
    P = core.Polyhedron(V, F, 1.0)
    assert P.volume == pytest.approx(8.0) and P.n_edges == 18
    with pytest.raises(ValueError):
        core.Polyhedron(V, F[:, ::-1].copy(), 1.0)                  # inward normals
    with pytest.raises(ValueError):
        core.Polyhedron(V, F[:-1], 1.0)                             # open mesh
    Vb = V.copy(); Vb[:] += [0.3, -0.2, 0.1]
    sh, Q, w = fmesh.principal_frame(Vb, F)
    assert np.allclose(sh, [0.3, -0.2, 0.1])


def test_gravity_is_gradient_of_potential_and_laplacian():
    V, F = icosphere(2, 1.0, (1.0, 0.8, 0.6))
    P = core.Polyhedron(V, F, 2.0)
    rng = np.random.default_rng(1)
    pts = np.concatenate([rng.normal(size=(20, 3)) * 2.0, rng.normal(size=(10, 3)) * 0.2])
    U, A, W = P.field(pts)
    h = 1e-5
    for k in range(3):
        d = np.zeros(3); d[k] = h
        Up, _, _ = P.field(pts + d)
        Um, _, _ = P.field(pts - d)
        g = (Up - Um) / (2 * h)
        assert np.allclose(g, A[:, k], rtol=1e-6, atol=1e-9 * np.abs(A).max())
    inside = W > 2 * np.pi
    assert np.allclose(W[inside], 4 * np.pi) and np.allclose(W[~inside], 0, atol=1e-9)
    # Laplacian: -4 pi G sigma inside, 0 outside
    lap = np.zeros(len(pts))
    for k in range(3):
        d = np.zeros(3); d[k] = h
        lap += (P.field(pts + d)[1][:, k] - P.field(pts - d)[1][:, k]) / (2 * h)
    Gs = 2.0 / P.volume
    assert np.allclose(lap[inside], -4 * np.pi * Gs, rtol=1e-5)
    assert np.allclose(lap[~inside], 0, atol=1e-6 * Gs)


def test_point_mass_far_field_and_sphere_interior():
    V, F = icosphere(4, 1.0)
    P = core.Polyhedron(V, F, 1.0)
    rng = np.random.default_rng(2)
    u = rng.normal(size=(50, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    for r, tol in [(3.0, 1e-4), (10.0, 1e-6), (100.0, 1e-9)]:
        U, A, _ = P.field(r * u)
        assert np.allclose(np.linalg.norm(A, axis=1), 1 / r ** 2, rtol=tol)
        assert np.allclose(np.einsum("ij,ij->i", A, u), -1 / r ** 2, rtol=tol)
        assert np.allclose(U, 1 / r, rtol=tol)
    # interior of a (near) sphere: a = -(4 pi/3) G sigma r
    U, A, _ = P.field(0.3 * u)
    assert np.allclose(A, -(4 * np.pi / 3) / P.volume * 0.3 * u, rtol=2e-3, atol=1e-3 / P.volume)
    # a cube has no quadrupole: its far field is a point mass to (a/r)^4
    Vc, Fc = cube(1.0)
    C = core.Polyhedron(Vc, Fc, 1.0)
    U, A, _ = C.field(20.0 * u)
    assert np.allclose(np.linalg.norm(A, axis=1), 1 / 400.0, rtol=1e-5)


def test_segment_and_ray_hits():
    V, F = cube(2.0)
    P = core.Polyhedron(V, F, 1.0)
    p0 = np.array([[3.0, 0.2, 0.1], [3.0, 3.0, 0.0], [0.0, 0.0, 0.0], [-3, 0.99, -0.99]])
    p1 = np.array([[0.0, 0.2, 0.1], [3.0, -3.0, 0.0], [0.0, 0.0, 5.0], [3, 0.99, -0.99]])
    s, hit = P.segment_hit(p0, p1)
    assert s[0] == pytest.approx(2 / 3) and np.allclose(hit[0], [1, 0.2, 0.1])
    assert np.isnan(s[1])
    assert s[2] == pytest.approx(0.2) and np.allclose(hit[2], [0, 0, 1])   # from inside, exits
    assert s[3] == pytest.approx(1 / 3) and np.allclose(hit[3], [-1, 0.99, -0.99])
    rays = P.ray_hit(np.array([[3.0, 0, 0], [3.0, 0, 0], [3.0, 1.5, 0]]),
                     np.array([[-1.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]]))
    assert list(rays) == [True, False, False]


# ── tables ────────────────────────────────────────────────────────────────────

def test_hermite_table_orbit_and_rotation():
    n, w, a = 1e-4, 7.7e-4, 1.2
    t = np.arange(0, 86400.0 + 1, 60.0)
    pos = a * np.stack([np.cos(n * t), np.sin(n * t), 0 * t], 1)
    vel = a * n * np.stack([-np.sin(n * t), np.cos(n * t), 0 * t], 1)
    q = np.stack([np.cos(w * t / 2), 0 * t, 0 * t, np.sin(w * t / 2)], 1)
    W = np.tile([0, 0, w], (len(t), 1))
    T = core.HermiteTable(t, pos, vel, q, W)
    ts = np.linspace(10, 86000, 997)
    P, Vv, R = T.eval(ts)
    assert np.abs(P - a * np.stack([np.cos(n * ts), np.sin(n * ts), 0 * ts], 1)).max() < 1e-9
    ang = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    assert np.abs(np.angle(np.exp(1j * (ang - w * ts)))).max() < 1e-8
    # R(q) round trip
    Rs = tp.R_from_quat(tp.quat_from_R(R))
    assert np.allclose(Rs, R, atol=1e-12)


# ── particles in a single uniformly rotating body ─────────────────────────────

MODES = ["exact", "hybrid"]
_EXT = {}


def gravity_mode(fm, P, mode, body=0):
    """Apply the particles' default far-field expansion (mode 'hybrid') or keep the exact polyhedron."""
    if mode == "hybrid":
        key = id(P)
        if key not in _EXT:
            _EXT[key] = (P,) + tp.exterior_auto(P, tol=1e-8, degrees=(10, 15, 20, 25, 30, 35, 40))
        _, sh, r_in, r_out, rep = _EXT[key]
        fm.set_exterior(body, sh, r_in, r_out)
    return fm


def rotating_body(GM=3.5e-8, w=7.7e-4, axes=(0.45, 0.4, 0.3), span=3 * 86400.0, subdiv=3, mode="exact"):
    V, F = icosphere(subdiv, 1.0, axes)
    V = V - fmesh.mass_properties(V, F)[1]
    P = core.Polyhedron(V, F, GM)
    t = np.arange(0, span + 1, 60.0)
    q = np.stack([np.cos(w * t / 2), 0 * t, 0 * t, np.sin(w * t / 2)], 1)
    T = core.HermiteTable(t, np.zeros((len(t), 3)), np.zeros((len(t), 3)), q, np.tile([0, 0, w], (len(t), 1)))
    cfg = tp.force_config(secondary=False, sun_tide=False, srp=False)
    return P, T, gravity_mode(core.ForceModel(P, None, T, None, None, cfg), P, mode)


def jacobi(P, w, t, y):
    th = w * t
    c, s = np.cos(th), np.sin(th)
    rb = np.stack([c * y[:, 0] + s * y[:, 1], -s * y[:, 0] + c * y[:, 1], y[:, 2]], 1)
    U = P.field(rb)[0]
    v2 = np.sum(y[:, 3:] ** 2, 1)
    hz = y[:, 0] * y[:, 4] - y[:, 1] * y[:, 3]
    return 0.5 * v2 - w * hz - U


@pytest.mark.parametrize("mode", MODES)
def test_jacobi_constant_rotating_body(mode):
    w = 7.7e-4
    P, T, fm = rotating_body(w=w, mode=mode)
    r0, i = 1.2, np.radians(30)
    vc = np.sqrt(P.GM / r0)
    y0 = np.array([[r0, 0, 0, 0, vc * np.cos(i), vc * np.sin(i)],
                   [0, -2.0, 0.3, 0.8 * np.sqrt(P.GM / 2.0), 0, 0.1 * vc]])
    cfg = tp.integ_config(r_escape=1e3)
    d = core.integrate_particles(fm, np.zeros(2), y0, np.full(2, 2 * 86400.0), np.zeros(2), cfg)
    for k in range(2):
        sl = slice(d["offsets"][k], d["offsets"][k + 1])
        J = jacobi(P, w, d["et"][sl], d["state"][sl])
        assert d["fate"][k] == 0
        assert np.abs(J / J[0] - 1).max() < 1e-10, np.abs(J / J[0] - 1).max()


@pytest.mark.parametrize("mode", MODES)
def test_hermite_rule_of_samples(mode):
    """The samples interpolate (cubic Hermite with velocities) to < 1 cm."""
    P, T, fm = rotating_body(mode=mode)
    y0 = np.array([[0.6, 0, 0.1, 0, np.sqrt(P.GM / 0.6) * 1.05, 0]])
    tend = 86400.0
    cfg = tp.integ_config(r_escape=1e3)
    d = core.integrate_particles(fm, np.zeros(1), y0, np.full(1, tend), np.zeros(1), cfg)
    t, y = d["et"], d["state"]
    # truth at the mid-points: an independent integration with a far tighter Hermite rule
    tight = core.integrate_particles(fm, np.zeros(1), y0, np.full(1, tend), np.zeros(1),
                                     tp.integ_config(r_escape=1e3, herm_tol=1e-10, rtol=1e-13))
    tt, yt = tight["et"], tight["state"]
    tm = 0.5 * (t[1:] + t[:-1])
    from scipy.interpolate import CubicHermiteSpline
    ref = CubicHermiteSpline(tt, yt[:, :3], yt[:, 3:])(tm)
    got = CubicHermiteSpline(t, y[:, :3], y[:, 3:])(tm)
    assert len(tt) > 5 * len(t)
    assert np.abs(got - ref).max() < 1e-5, np.abs(got - ref).max()


# ── fates ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", MODES)
def test_radial_infall_impact_time_and_site(mode):
    GM, R = 3.5e-8, 0.4
    V, F = icosphere(4, R)
    P = core.Polyhedron(V, F, GM)
    t = np.array([0.0, 4e5])
    T = core.HermiteTable(t, np.zeros((2, 3)), np.zeros((2, 3)), np.array([[1.0, 0, 0, 0]] * 2), np.zeros((2, 3)))
    fm = gravity_mode(core.ForceModel(P, None, T, None, None, tp.force_config(secondary=False, sun_tide=False, srp=False)), P, mode)
    r0 = 2.0
    u = np.array([0.3, -0.4, 0.866]); u /= np.linalg.norm(u)
    d = core.integrate_particles(fm, np.zeros(1), np.r_[r0 * u, 0, 0, 0][None], np.array([3e5]), np.zeros(1),
                                 tp.integ_config())
    assert d["fate"][0] == 1
    site = d["fate_site"][0]
    assert np.linalg.norm(site) == pytest.approx(R, rel=2e-3)          # on the icosphere's surface
    assert np.allclose(site / np.linalg.norm(site), u, atol=1e-6)
    # radial Kepler infall from rest at r0 to r: t = sqrt(r0^3/2GM) (sqrt(x(1-x)) + acos(sqrt(x))), x = r/r0
    r = np.linalg.norm(site)
    x = r / r0
    tff = np.sqrt(r0 ** 3 / (2 * GM)) * (np.sqrt(x * (1 - x)) + np.arccos(np.sqrt(x)))
    assert d["fate_et"][0] == pytest.approx(tff, rel=1e-4)
    assert d["et"][d["offsets"][1] - 1] == d["fate_et"][0]


@pytest.mark.parametrize("mode", MODES)
def test_fast_flyby_through_body_between_steps_and_escape(mode):
    """A nearly free particle crossing a rotating body within one step is caught by the sweep;
    one missing it escapes at r_escape."""
    P, T, fm = rotating_body(GM=1e-16, mode=mode)
    y0 = np.array([[-30.0, 0.05, 0.0, 0.05, 0, 0], [-30.0, 3.0, 0.0, 0.05, 0, 0]])
    cfg = tp.integ_config(r_escape=40.0, hmax=1800.0)
    d = core.integrate_particles(fm, np.zeros(2), y0, np.full(2, 2.5 * 86400), np.zeros(2), cfg)
    assert list(d["fate"]) == [1, 3]
    n_samples = np.diff(d["offsets"])
    assert n_samples[0] < 20                              # big steps: the hit came from the sweep
    # impact time: the ray enters the rotating ellipsoid somewhere |x| < 0.45
    assert 29.5 / 0.05 < d["fate_et"][0] < 30.5 / 0.05
    assert d["fate_et"][1] == pytest.approx((30 + np.sqrt(40 ** 2 - 9)) / 0.05, rel=1e-6)


# ── Sun: tide, SRP, eclipses ──────────────────────────────────────────────────

def test_sun_tide_srp_and_eclipse():
    P, T, _ = rotating_body(GM=1e-30, w=0.0)
    au = 149597870.7
    rs = np.array([1.1 * au, 0, 0])
    S = core.HermiteTable(np.array([0.0, 3e5]), np.tile(rs, (2, 1)), np.zeros((2, 3)))
    cfg = tp.force_config(secondary=False)
    fm = core.ForceModel(P, None, T, None, S, cfg)
    pts = np.array([[-2.0, 0, 0], [2.0, 0, 0], [0, 2.0, 0], [-2.0, 0.6, 0], [-0.4, 0.0, 0.2]])
    cram = 0.01
    a, oa, ob, sh = fm.accel(np.zeros(len(pts)), pts, np.full(len(pts), cram))
    assert list(sh) == [1, 0, 0, 0, 1]
    tide = tp.GM_SUN * ((rs - pts) / np.linalg.norm(rs - pts, axis=1)[:, None] ** 3 - rs / np.linalg.norm(rs) ** 3)
    srp = cram * 4.5398e-6 / 1.1 ** 2 * 1e-3
    d = pts - rs
    u = d / np.linalg.norm(d, axis=1)[:, None]
    expect = tide + np.where(sh[:, None] == 0, srp * u, 0)
    assert np.allclose(a, expect, rtol=1e-6, atol=1e-6 * srp)
    # tide is ~ GM_sun r / d^3 (x2 along the Sun line)
    assert np.linalg.norm(tide[1]) == pytest.approx(2 * tp.GM_SUN * 2 / (1.1 * au) ** 3, rel=1e-6)


# ── the binary, tabulated ─────────────────────────────────────────────────────

def _small_binary_sim(order=2):
    import f2bptoolkit as f2bp
    import tempfile, os
    tmp = tempfile.mkdtemp()
    paths = []
    for name, ax in [("A", (400.0, 380.0, 340.0)), ("B", (90.0, 70.0, 60.0))]:
        V, F = icosphere(2, 1.0, ax)                  # metres
        V = (V - fmesh.mass_properties(V, F)[1])
        vp, fp = os.path.join(tmp, f"{name}_v.csv"), os.path.join(tmp, f"{name}_f.csv")
        np.savetxt(vp, np.c_[np.arange(1, len(V) + 1), V], delimiter=",", fmt="%.12g")
        np.savetxt(fp, F + 1, delimiter=",", fmt="%d")
        paths.append((vp, fp))
    sim = f2bp.Simulation()
    sim.gravity_order = order
    A = f2bp.Body("A"); A.shape = f2bp.PolyhedronShape(*paths[0]); A.density = 2400.0; A.inertia_order = order
    B = f2bp.Body("B"); B.shape = f2bp.PolyhedronShape(*paths[1]); B.density = 2400.0; B.inertia_order = order
    sim.add(A); sim.add(B)
    r = 1190.0
    GM = 6.674e-11 * 2400 * (4 / 3 * np.pi) * (400 * 380 * 340 + 90 * 70 * 60)
    n = np.sqrt(GM / r ** 3)
    Rx = np.array([[1, 0, 0], [0, np.cos(0.3), -np.sin(0.3)], [0, np.sin(0.3), np.cos(0.3)]])
    Rb = np.array([[np.cos(0.2), -np.sin(0.2), 0], [np.sin(0.2), np.cos(0.2), 0], [0, 0, 1]])
    sim.set_state(position=[r, 0, 0], velocity=[0, n * r * 1.01, 0], omega_primary=[0, 0, 7.7e-4],
                  omega_secondary=[0.1 * n, 0, n], A_to_N=Rx, B_to_A=Rb)
    return sim


def small_binary(order=2, t_final=4 * 3600.0, out_dt=60.0, tol=1e-12):
    import f2bptoolkit as f2bp
    sim = _small_binary_sim(order)
    res = sim.integrate(t_final=t_final, integrator=f2bp.RK87(tol=tol, out_dt=out_dt))
    return sim, res


def test_binary_exact_grid_conservation_and_frames():
    sim, res = small_binary()
    assert np.allclose(np.diff(res.times), 60.0, atol=1e-9)
    t, dE = sim.analysis.energy_conservation()
    t, dH = sim.analysis.angular_momentum_conservation()
    assert np.abs(dE).max() < 1e-9 and np.abs(dH).max() < 1e-9
    bt = tp.BinaryTrajectory.from_results(res)
    # barycentre at rest at the origin
    M = np.array([1 - bt.nu, bt.nu])
    bc = M[0] * bt.primary_pos + M[1] * bt.secondary_pos
    assert np.abs(bc).max() < 1e-12
    # velocities are the time derivatives of the positions
    dp = np.gradient(bt.secondary_pos, bt.et, axis=0)
    assert np.abs(dp[2:-2] - bt.secondary_vel[2:-2]).max() < 1e-4 * np.abs(bt.secondary_vel).max()
    # body-frame angular velocities agree with R^T dR/dt (both bodies)
    for R, w in [(bt.primary_R, bt.primary_w), (bt.secondary_R, bt.secondary_w)]:
        dR = (R[2:] - R[:-2]) / (2 * 60.0)
        Om = np.einsum("nji,njk->nik", R[1:-1], dR)
        wn = np.stack([Om[:, 2, 1], Om[:, 0, 2], Om[:, 1, 0]], 1)
        assert np.abs(wn - w[1:-1]).max() < 1e-3 * np.abs(w).max()


# ── backward integration and spans ────────────────────────────────────────────

@pytest.mark.parametrize("mode", MODES)
def test_backward_integration_retraces_forward(mode):
    P, T, fm = rotating_body(mode=mode)
    y0 = np.array([[1.1, 0.2, 0.1, -0.01e-3, np.sqrt(P.GM / 1.1), 0.02e-3]])
    cfg = tp.integ_config(r_escape=1e3)
    f = core.integrate_particles(fm, np.zeros(1), y0, np.array([86400.0]), np.zeros(1), cfg)
    yend = f["state"][-1][None]
    b = core.integrate_particles(fm, np.array([86400.0]), yend, np.zeros(1), np.zeros(1), cfg)
    assert b["fate"][0] == 0 and np.all(np.diff(b["et"]) < 0) and b["et"][-1] == 0.0
    assert np.abs(b["state"][-1, :3] - y0[0, :3]).max() < 1e-8          # 1e-5 m after a day each way
    assert np.abs(b["state"][-1, 3:] - y0[0, 3:]).max() < 1e-12


@pytest.mark.parametrize("mode", MODES)
def test_span_launch_and_impact_symmetric(mode):
    """At rest at 2 km above a sphere at t=0: going back it was launched from the surface at -t_ff,
    going forward it lands at +t_ff, at the same site; the samples are one increasing series."""
    GM, R = 3.5e-8, 0.4
    V, F = icosphere(4, R)
    P = core.Polyhedron(V, F, GM)
    t = np.array([-4e5, 4e5])
    T = core.HermiteTable(t, np.zeros((2, 3)), np.zeros((2, 3)), np.array([[1.0, 0, 0, 0]] * 2), np.zeros((2, 3)))
    fm = gravity_mode(core.ForceModel(P, None, T, None, None, tp.force_config(secondary=False, sun_tide=False, srp=False)), P, mode)
    u = np.array([-0.6, 0.0, 0.8])
    y0 = np.r_[2.0 * u, 0, 0, 0][None]
    d = core.integrate_particles_span(fm, np.zeros(1), y0, np.array([-3e5]), np.array([3e5]), np.zeros(1), tp.integ_config())
    assert d["origin"][0] == 1 and d["fate"][0] == 1
    assert d["origin_et"][0] == pytest.approx(-d["fate_et"][0], rel=1e-7)
    assert np.allclose(d["origin_site"][0], d["fate_site"][0], atol=1e-9)
    et = d["et"][d["offsets"][0]:d["offsets"][1]]
    assert np.all(np.diff(et) > 0) and et[0] == d["origin_et"][0] and et[-1] == d["fate_et"][0]
    assert np.any(et == 0.0)


@pytest.mark.parametrize("mode", MODES)
def test_span_alive_and_inbound_through_python_api(mode):
    """Via ParticleField on a tiny binary: one particle alive over the span both ways, one fast
    one that came from beyond r_escape (backward) and leaves again (forward)."""
    sim, res = small_binary(order=2, t_final=6 * 3600.0)
    bt = tp.BinaryTrajectory.from_results(res, et0=1000.0)
    Vs = []
    for ax in [(0.4, 0.38, 0.34), (0.09, 0.07, 0.06)]:
        V, F = icosphere(2, 1.0, ax)
        Vs.append(core.Polyhedron(V, F, 1.0e-9))
    field = tp.ParticleField(bt, Vs[0], Vs[1], None, tp.force_config(sun_tide=False, srp=False), gravity=mode)
    if mode == "hybrid":
        assert set(field.exterior) == {0, 1}
    y0 = np.array([[3.0, 0, 0, 0, np.sqrt(2.3e-8 / 3.0), 0], [0, 5.0, 0, 0, 0, 0.004]])
    et_mid = 1000.0 + 3 * 3600.0
    d = field.integrate_span(np.full(2, et_mid), y0, 1000.0, 1000.0 + 6 * 3600.0, 0.0,
                             tp.integ_config(r_escape=20.0))
    assert list(d["origin"]) == ["start", "inbound"] and list(d["fate"]) == ["alive", "escape"]
    for k in range(2):
        et = d["et"][d["offsets"][k]:d["offsets"][k + 1]]
        assert np.all(np.diff(et) > 0)
    k0 = slice(d["offsets"][0], d["offsets"][1])
    assert d["et"][k0][0] == 1000.0 and d["et"][k0][-1] == 1000.0 + 6 * 3600.0
    assert np.isnan(d["origin_site"]).all()
    # the inbound one crossed r_escape about 15 km / 4 m/s before et_mid
    assert d["origin_et"][1] == pytest.approx(et_mid - np.sqrt(20 ** 2 - 25) / 0.004, rel=1e-3)


# ── exterior expansion ────────────────────────────────────────────────────────

def test_exterior_expansion_matches_polyhedron_and_is_a_gradient():
    V, F = icosphere(3, 1.0, (0.45, 0.38, 0.32))
    V = V - fmesh.mass_properties(V, F)[1] + [0.01, -0.02, 0.005]   # off-centre: odd degrees too
    P = core.Polyhedron(V, F, 3.5e-8)
    sh, rep = tp.fit_exterior(P, 0.6, 30, check_radii=[0.8, 1.2, 5.0])
    assert rep["r=0.6"]["acc_rel_max"] < 1e-6 and rep["r=1.2"]["acc_rel_max"] < 1e-9, rep
    # acceleration = gradient of the expansion's potential
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(10, 3)); pts *= 1.5 / np.linalg.norm(pts, axis=1)[:, None]
    _, A = sh.field(pts)
    h = 1e-6
    for k in range(3):
        d = np.zeros(3); d[k] = h
        g = (sh.field(pts + d)[0] - sh.field(pts - d)[0]) / (2 * h)
        assert np.allclose(g, A[:, k], rtol=1e-6, atol=1e-8 * np.abs(A).max())
    # in the force model: same field outside r_switch, exact polyhedron inside
    t = np.array([0.0, 1e5])
    T = core.HermiteTable(t, np.zeros((2, 3)), np.zeros((2, 3)), np.array([[1.0, 0, 0, 0]] * 2), np.zeros((2, 3)))
    fm = core.ForceModel(P, None, T, None, None, tp.force_config(secondary=False, sun_tide=False, srp=False))
    fm.set_exterior(0, sh, 0.6, 0.63)
    q = np.array([[0.59, 0, 0], [0.615, 0, 0], [0.64, 0, 0], [0, 0, 3.0]])
    a, oa, _, _ = fm.accel(np.zeros(4), q, np.zeros(4))
    assert np.allclose(a[0], P.field(q[:1])[1][0], rtol=1e-14)            # inside: exact
    assert np.allclose(a[1:], P.field(q[1:])[1], rtol=1e-6)               # blend and outside
    assert np.allclose(a[2:], sh.field(q[2:])[1], rtol=1e-14)             # outside: the expansion
    # continuity across the blend shell: no jump larger than the fit error
    rr = np.linspace(0.595, 0.635, 401)
    qq = np.c_[rr, 0.1 * rr, 0.2 * rr] / np.sqrt(1.05)
    aa = fm.accel(np.zeros(len(rr)), qq, np.zeros(len(rr)))[0]
    jumps = np.linalg.norm(np.diff(aa, axis=0), axis=1)
    assert jumps.max() < 2 * np.median(jumps) + 1e-8 * np.linalg.norm(aa, axis=1).max()


# ── the fast mutual potential ─────────────────────────────────────────────────

@pytest.mark.parametrize("integ", ["rk87", "lgvi"])
def test_fast_mutual_potential_matches_original_loops(integ):
    """The precomputed term tables give the original expansion's dynamics (4th order, polyhedra)."""
    import f2bptoolkit as f2bp
    out = {}
    for fast in (True, False):
        sim = _small_binary_sim(order=4)
        sim.fast_potential = fast
        integ_ = f2bp.RK87(tol=1e-12, out_dt=600.0) if integ == "rk87" else f2bp.LGVI(dt=30.0)
        kw = {} if integ == "rk87" else {"nOut": 20}
        res = sim.integrate(t_final=3 * 3600.0, integrator=integ_, **kw)
        out[fast] = res
    a, b = out[True], out[False]
    assert np.allclose(a.times, b.times)
    assert np.abs(a.position - b.position).max() < 1e-9 * np.abs(b.position).max()
    assert np.abs(a.omega_secondary - b.omega_secondary).max() < 1e-9 * np.abs(b.omega_secondary).max()
    assert np.abs(a.B_to_A - b.B_to_A).max() < 1e-9
    assert np.allclose(a.potential_energy, b.potential_energy, rtol=1e-12)


def test_far_field_switch_radius_and_blend_are_settable_per_body():
    """ParticleField(k=, blend=): the switch sphere r_in = k * rmax and r_out = (1 + blend) r_in,
    one value for both bodies or per body; k <= 1 (inside the body) is refused."""
    sim, res = small_binary(order=2, t_final=3600.0)
    bt = tp.BinaryTrajectory.from_results(res, et0=1000.0)
    Vs = []
    for ax in [(0.4, 0.38, 0.34), (0.09, 0.07, 0.06)]:
        V, F = icosphere(2, 1.0, ax)
        Vs.append(core.Polyhedron(V, F, 1.0e-9))
    fc = tp.force_config(sun_tide=False, srp=False)
    f = tp.ParticleField(bt, Vs[0], Vs[1], None, fc, k={0: 3.0, 1: 2.5}, blend=0.1)
    for b, kb in ((0, 3.0), (1, 2.5)):
        _, r_in, r_out = f.exterior[b]
        assert r_in == pytest.approx(kb * Vs[b].rmax) and r_out == pytest.approx(1.1 * r_in)
        assert f.gravity_report[b]["r_in_km"] == pytest.approx(r_in)
    f2 = tp.ParticleField(bt, Vs[0], Vs[1], None, fc)          # the defaults: k 2, blend 0.04
    assert f2.exterior[0][1] == pytest.approx(2.0 * Vs[0].rmax)
    assert f2.exterior[0][2] == pytest.approx(1.04 * f2.exterior[0][1])
    with pytest.raises(ValueError):
        tp.ParticleField(bt, Vs[0], Vs[1], None, fc, k=0.9)


# ── grid-indexed mesh intersection, separate collision mesh ───────────────────

def horseshoe(subdiv=4, kappa=2.4):
    """A closed, strongly non-convex, non-star-shaped mesh: an elongated ellipsoid bent into a C
    (overhangs seen from any interior point); the bend is orientation preserving."""
    V, F = icosphere(subdiv, 1.0, (1.0, 0.22, 0.22))
    rho = 1.0 / kappa
    th = kappa * V[:, 0]
    W = np.stack([(rho + V[:, 2]) * np.sin(th), -V[:, 1], rho - (rho + V[:, 2]) * np.cos(th)], 1)
    return W, F


def bumpy_radius(u, amp=0.12):
    return 1.0 + amp * np.sin(3 * u[:, 0] + 1) * np.cos(2 * u[:, 1]) + 0.5 * amp * np.cos(4 * u[:, 2] + u[:, 0])


def bumpy(subdiv, amp=0.12):
    V, F = icosphere(subdiv, 1.0)
    return V * bumpy_radius(V, amp)[:, None], F


def _query_set(V, F, rng, n=600):
    """Random segments/rays/points: far, near and grazing the surface, starting on it, inside."""
    lo, hi = V.min(0), V.max(0)
    ext = hi - lo
    tri = V[F]
    cen = tri.mean(1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    pick = rng.integers(len(F), size=n)
    unif = lambda m: lo - 0.3 * ext + rng.random((m, 3)) * 1.6 * ext
    h = np.linalg.norm(ext) * 1e-3
    surf = cen[pick] + nrm[pick] * rng.choice([1e-9, 1e-4, 1e-2], size=(n, 1)) * np.linalg.norm(ext)
    tang = np.cross(nrm[pick], rng.normal(size=(n, 3)))
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    p0 = np.concatenate([unif(n), surf, cen[pick], surf, cen[pick] - 0.05 * np.linalg.norm(ext) * nrm[pick]])
    p1 = np.concatenate([unif(n),
                         surf + tang * rng.random((n, 1)) * 0.3 * np.linalg.norm(ext),         # grazing
                         unif(n),                                                              # from a facet centre
                         surf - nrm[pick] * 0.02 * np.linalg.norm(ext),                        # short, into the surface
                         cen[pick] - 0.07 * np.linalg.norm(ext) * nrm[pick] + tang * h])       # fully inside (mostly)
    pts = np.concatenate([unif(2 * n), surf, surf - 2 * (surf - cen[pick]), cen[pick] - 1e-5 * nrm[pick], cen[pick] + 1e-5 * nrm[pick]])
    d = rng.normal(size=(2 * n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    pr = np.concatenate([unif(n), surf])
    return p0, p1, pts, pr, d


@pytest.mark.parametrize("shape", ["sphere", "bumpy", "horseshoe", "cube"])
def test_indexed_intersections_equal_brute_force(shape):
    V, F = {"sphere": lambda: icosphere(3, 1.0), "bumpy": lambda: bumpy(4), "horseshoe": horseshoe, "cube": lambda: cube(2.0)}[shape]()
    C = core.CollisionMesh(V, F)                     # checks closed + outward
    P = core.Polyhedron(V, F, 1.0)
    assert C.n_facets == len(F) and C.rmax == pytest.approx(np.linalg.norm(V, axis=1).max())
    rng = np.random.default_rng(7)
    p0, p1, pts, pr, d = _query_set(V, F, rng)
    nhit = 0
    for M in (C, P):
        s, hit = M.segment_hit(p0, p1)
        sb, hb = M.segment_hit_brute(p0, p1)
        np.testing.assert_array_equal(s, sb)
        np.testing.assert_array_equal(hit, hb)
        nhit = np.isfinite(s).sum()
        assert 0.1 * len(s) < nhit < 0.95 * len(s)                      # both outcomes well covered
        r, rb = M.ray_hit(pr, d[:len(pr)]), M.ray_hit_brute(pr, d[:len(pr)])
        assert np.array_equal(r, rb) and 0 < r.sum() < len(r)
        ins, insb = M.inside(pts), M.inside_brute(pts)
        assert np.array_equal(ins, insb) and 0.05 < ins.mean() < 0.8
    # the exact point-in-solid test agrees with the solid-angle sum of the gravity evaluation
    om = P.field(pts)[2]
    assert np.array_equal(C.inside(pts), om > 2 * np.pi)
    # mesh closed: a ray from far outside crosses an even number of facets, so a segment through the
    # whole body from outside to outside hits, and from deep inside always exits
    ctr = pts[C.inside(pts)][:50]
    far = ctr + 10 * np.linalg.norm(V.max(0) - V.min(0)) * (d[:len(ctr)])
    assert np.isfinite(C.segment_hit(ctr, far)[0]).all()


def test_collision_mesh_rejects_bad_meshes_and_scales():
    V, F = icosphere(2, 1.0)
    with pytest.raises(ValueError):
        core.CollisionMesh(V, F[:, ::-1].copy())
    with pytest.raises(ValueError):
        core.CollisionMesh(V, F[:-1])
    V, F = icosphere(5, 1.0)                                       # 20k facets: the index is a few cells per facet
    C = core.CollisionMesh(V, F)
    assert C.n_cells >= 2 * len(F) and C.index_bytes < 100 * len(F)


def _fm(P, T, C=None):
    cfg = tp.force_config(secondary=False, sun_tide=False, srp=False)
    fm = core.ForceModel(P, None, T, None, None, cfg)
    if C is not None:
        fm.set_collision(0, C)
    return fm


def _static_table(span=4e5):
    t = np.array([0.0, span])
    return core.HermiteTable(t, np.zeros((2, 3)), np.zeros((2, 3)), np.array([[1.0, 0, 0, 0]] * 2), np.zeros((2, 3)))


def _same_results(a, b):
    assert np.array_equal(a["fate"], b["fate"])
    for k in ("fate_et", "fate_site", "offsets", "et", "state"):
        np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize("which", ["collision_mesh", "polyhedron"])
def test_collision_mesh_equal_to_gravity_mesh_changes_nothing(which):
    GM = 3.5e-8
    V, F = bumpy(3, 0.1)
    V = V * 0.4
    P = core.Polyhedron(V, F, GM)
    T = _static_table()
    C = core.CollisionMesh(V, F) if which == "collision_mesh" else P
    rng = np.random.default_rng(3)
    u = rng.normal(size=(8, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    y0 = np.concatenate([np.c_[1.5 * u[:5], np.zeros((5, 3))],                         # infall from rest
                         np.c_[0.8 * u[5:7], 0.8 * np.sqrt(GM / 0.8) * np.cross(u[5:7], [0, 0, 1])],   # low orbits
                         [[0.1, 0.05, 0.0, 0, 0, 0]]])                                 # starts inside
    cfg = tp.integ_config(r_escape=100.0)
    a = core.integrate_particles(_fm(P, T), np.zeros(8), y0, np.full(8, 3e5), np.zeros(8), cfg)
    b = core.integrate_particles(_fm(P, T, C), np.zeros(8), y0, np.full(8, 3e5), np.zeros(8), cfg)
    _same_results(a, b)
    assert a["fate"][-1] == 4 and (a["fate"][:5] == 1).all()
    a = core.integrate_particles_span(_fm(P, T), np.full(8, 1e5), y0, np.zeros(8), np.full(8, 3e5), np.zeros(8), cfg)
    b = core.integrate_particles_span(_fm(P, T, C), np.full(8, 1e5), y0, np.zeros(8), np.full(8, 3e5), np.zeros(8), cfg)
    _same_results(a, b)
    np.testing.assert_array_equal(a["origin_site"], b["origin_site"])


def test_fine_collision_mesh_with_decimated_gravity_mesh():
    GM, s = 3.5e-8, 0.4
    Vf, Ff = bumpy(5, 0.15)
    Vc, Fc = bumpy(2, 0.15)                              # the same body, 64x fewer facets
    Vf, Vc = Vf * s, Vc * s * 1.01                      # (a decimated mesh, volume-corrected: it pokes out of the fine surface in places, inside it in others)
    G = core.Polyhedron(Vc, Fc, GM)
    Cf = core.CollisionMesh(Vf, Ff)
    T = _static_table()
    rng = np.random.default_rng(5)
    u = rng.normal(size=(12, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    y0 = np.c_[1.6 * u, np.zeros((12, 3))]
    cfg = tp.integ_config(r_escape=100.0)
    coarse = core.integrate_particles(_fm(G, T), np.zeros(12), y0, np.full(12, 3.5e5), np.zeros(12), cfg)
    fine = core.integrate_particles(_fm(G, T, Cf), np.zeros(12), y0, np.full(12, 3.5e5), np.zeros(12), cfg)
    assert (coarse["fate"] == 1).all() and (fine["fate"] == 1).all()
    for sites, on_fine in ((fine["fate_site"], True), (coarse["fate_site"], False)):
        eps = 2e-6
        inner, outer = Cf.inside(sites * (1 - eps)), Cf.inside(sites * (1 + eps))
        ok = inner & ~outer
        assert ok.all() if on_fine else not ok.all()                 # fine impacts sit on the fine surface
    # nothing else changed: the same gravity (same flight, until the surfaces differ)
    assert np.abs(fine["fate_et"] - coarse["fate_et"]).max() > 1.0
    # starting between the two surfaces
    # a point inside the fine mesh but outside the coarse one, and one inside the coarse but outside the fine
    cand = rng.normal(size=(20000, 3)); cand /= np.linalg.norm(cand, axis=1)[:, None]
    cand = cand * rng.uniform(0.6, 1.3, size=(20000, 1)) * s
    in_f, in_c = Cf.inside(cand), G.inside(cand)
    a_pt, b_pt = cand[in_f & ~in_c][0], cand[in_c & ~in_f][0]
    y = np.array([np.r_[a_pt, 0, 0, 0], np.r_[b_pt, 0, 0, 0]])
    assert np.isfinite(G.field(y[:, :3])[1]).all() and (G.field(y[:, :3])[2][1] > 2 * np.pi)
    d0 = core.integrate_particles(_fm(G, T), np.zeros(2), y, np.full(2, 1e4), np.zeros(2), cfg)
    d1 = core.integrate_particles(_fm(G, T, Cf), np.zeros(2), y, np.full(2, 1e4), np.zeros(2), cfg)
    # default: both judged by the gravity mesh; with the collision mesh: by the fine one
    assert d0["fate"][0] != 4 and d0["fate"][1] == 4
    assert d1["fate"][0] == 4 and d1["fate"][1] != 4
    # outside the fine mesh but inside the gravity mesh: finite interior gravity, no NaN, flies until it meets the fine surface
    k = slice(d1["offsets"][1], d1["offsets"][2])
    assert np.isfinite(d1["state"][k]).all() and d1["fate_et"][1] > 0
    assert d1["fate"][1] in (0, 1)


def test_collision_mesh_for_eclipses_and_python_api():
    V, F = icosphere(3, 1.0)
    G = core.Polyhedron(V, F, 1e-30)
    C = core.CollisionMesh(0.5 * V, F)
    au = 149597870.7
    rs = np.array([1.1 * au, 0, 0])
    S = core.HermiteTable(np.array([0.0, 3e5]), np.tile(rs, (2, 1)), np.zeros((2, 3)))
    T = _static_table(3e5)
    pts = np.array([[-0.6, 0.7, 0.0], [-0.6, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    out = []
    for coll in (None, C):
        fm = core.ForceModel(G, None, T, None, S, tp.force_config(secondary=False))
        if coll is not None:
            fm.set_collision(0, coll)
        out.append(fm.accel(np.zeros(3), pts, np.full(3, 0.01))[3])
    assert list(out[0]) == [1, 1, 1] and list(out[1]) == [0, 1, 1]      # the shadow is the collision mesh's
    # ParticleField(collision=...)
    sim, res = small_binary(order=2, t_final=3600.0)
    bt = tp.BinaryTrajectory.from_results(res, et0=1000.0)
    Vs = [icosphere(2, 1.0, ax)[0] for ax in [(0.4, 0.38, 0.34), (0.09, 0.07, 0.06)]]
    Fs = icosphere(2, 1.0)[1]
    Ps = [core.Polyhedron(v, Fs, 1.0e-9) for v in Vs]
    Vfine, Ffine = icosphere(4, 1.0, (0.44, 0.418, 0.374))              # 10% bigger than the gravity mesh
    cm = core.CollisionMesh(Vfine, Ffine)
    f = tp.ParticleField(bt, Ps[0], Ps[1], None, tp.force_config(sun_tide=False, srp=False), gravity="exact",
                         collision={0: cm, 1: None})
    assert f.collision == {0: cm}
    f0 = tp.ParticleField(bt, Ps[0], Ps[1], None, tp.force_config(sun_tide=False, srp=False), gravity="exact")
    y0 = np.array([[0.42, 0, 0, 0, 0, 0]])     # outside the gravity mesh (0.4), inside the collision mesh (0.44)
    et0 = bt.et[0]
    assert f0.integrate(et0, y0, et0 + 600.0, 0.0)["fate"][0] != "failed"
    assert f.integrate(et0, y0, et0 + 600.0, 0.0)["fate"][0] == "failed"
    with pytest.raises(ValueError):
        tp.ParticleField(bt, Ps[0], None, None, tp.force_config(sun_tide=False, srp=False), gravity="exact", collision={1: cm})
    with pytest.raises(ValueError):
        tp.ParticleField(bt, Ps[0], Ps[1], None, tp.force_config(sun_tide=False, srp=False), gravity="exact", collision={2: cm})


# ── precomputed gravity table ─────────────────────────────────────────────────

_TAB = {}


def _tab_body(subdiv=2):
    """A bumpy 0.4 km body (a few hundred facets) and its tables, cached: spacing -> table."""
    if subdiv not in _TAB:
        V, F = bumpy(subdiv, 0.12)
        V = V * 0.4
        V = V - fmesh.mass_properties(V, F)[1]
        _TAB[subdiv] = (core.Polyhedron(V, F, 3.5e-8), {})
    return _TAB[subdiv]


def _table(h, subdiv=2, half=(0.6, 0.6, 0.55), **kw):
    P, cache = _tab_body(subdiv)
    key = (h, half, tuple(sorted(kw.items())))
    if key not in cache:
        cache[key] = tp.tabulate(P, h, half=half, n_check=150, **kw)
    return P, cache[key]


def _spin(P, w, span, table=None, collision=None):
    t = np.arange(0, span + 1, 60.0)
    q = np.stack([np.cos(w * t / 2), 0 * t, 0 * t, np.sin(w * t / 2)], 1)
    T = core.HermiteTable(t, np.zeros((len(t), 3)), np.zeros((len(t), 3)), q, np.tile([0, 0, w], (len(t), 1)))
    fm = core.ForceModel(P, None, T, None, None, tp.force_config(secondary=False, sun_tide=False, srp=False))
    if table is not None:
        fm.set_table(0, table.core)
    if collision is not None:
        fm.set_collision(0, collision)
    return fm


def test_gravity_table_error_bands_and_convergence():
    P, T = _table(0.02)
    rep = T.report["errors"]
    assert set(rep) >= {"0.1-1 m", "1-5 m", "5-20 m", "20-100 m", ">100 m", "box_faces"}
    assert T.report["n_nodes"] == T.n_nodes and np.allclose(T.half, [0.6, 0.6, 0.56])
    # an independent sample stays within a small multiple of the reported maxima
    ind = tp.table_error(T, P, n=150, seed=7)
    assert rep["0.1-1 m"]["n"] == 0 and rep["0.1-1 m"]["n_missing"] > 0       # cells cut by the surface are not tabulated
    assert rep[">100 m"]["n_missing"] == 0
    for k, v in ind.items():
        if v["n"] > 20:
            assert v["max"] < 4 * rep[k]["max"] + 1e-7, (k, v, rep[k])
    assert rep["handover"]["n"] > 20 and rep["handover"]["max"] < 1e-2
    # cubic Hermite: halving the spacing divides the error by ~8 away from the facets, and clearly helps near them
    _, T2 = _table(0.01)
    for k in ("20-100 m", ">100 m"):
        assert T2.report["errors"][k]["median"] < rep[k]["median"] / 4, (k, rep[k], T2.report["errors"][k])
    assert T2.report["errors"]["handover"]["median"] < rep["handover"]["median"] / 2
    assert T2.report["errors"]["5-20 m"]["median"] < 1e-3 and T2.report["errors"][">100 m"]["max"] < 1e-4
    # no node inside the body is evaluated; a margin of one more layer of cells lowers the hand-over error
    assert T.report["n_evaluated"] < T.report["n_nodes"] and T.report["n_valid"] <= T.report["n_evaluated"]
    _, Tm = _table(0.02, margin=1)
    assert Tm.report["n_valid"] < T.report["n_valid"] and Tm.report["errors"]["handover"]["median"] < rep["handover"]["median"]


def test_gravity_table_continuity_across_cell_faces_and_mixed_derivatives():
    P, T = _table(0.02)
    rng = np.random.default_rng(4)
    h = T.spacing
    pts = rng.uniform(-0.55, 0.55, (400, 3))
    pts = pts[~P.inside(pts)]
    for ax in range(3):
        q = pts.copy()
        q[:, ax] = (np.floor(q[:, ax] / h) + 1) * h              # on a cell face
        eps = 1e-9
        lo, hi = q.copy(), q.copy()
        lo[:, ax] -= eps; hi[:, ax] += eps
        Ul, Al, ok1 = T.field(lo); Uh, Ah, ok2 = T.field(hi)
        ok = ok1 & ok2
        assert ok.sum() > 100
        scale = np.linalg.norm(Al[ok], axis=1)
        assert (np.abs(Uh - Ul)[ok] < 5 * eps * scale).all()          # U continuous (to the 2 eps of travel)
        assert (np.linalg.norm(Ah - Al, axis=1)[ok] / scale).max() < 1e-6          # acceleration continuous across the face
    # the acceleration is the gradient of the interpolated U
    q = T.field(pts)[0] == T.field(pts)[0]
    q = pts[q][:50]
    d = 1e-6
    for k in range(3):
        e = np.zeros(3); e[k] = d
        g = (T.field(q + e)[0] - T.field(q - e)[0]) / (2 * d)
        assert np.allclose(g, T.field(q)[1][:, k], rtol=1e-5, atol=1e-9 * np.abs(T.field(q)[1]).max())
    # mixed derivatives from the tabulated gradients are what makes it third-order: without them it is far worse
    _, T0 = _table(0.02, mixed=False)
    assert T0.report["errors"][">100 m"]["median"] > 5 * T.report["errors"][">100 m"]["median"]


def test_gravity_table_jacobi_constant():
    """The interpolated potential is a smooth function and the acceleration its exact gradient: the Jacobi constant of
    the interpolated system is conserved to the integrator's error on a field whose acceleration is only continuous (~1e-9 over a day, asserted < 1e-8; the exact field's Jacobi constant
    drifts by the interpolation error, ~1e-5 here, which is the table's accuracy, not a conservation failure)."""
    P, T = _table(0.01)
    w = 7.7e-4
    fm = _spin(P, w, 2 * 86400.0, T)
    r0, i = 0.56, np.radians(20)
    vc = np.sqrt(P.GM / r0)
    y0 = np.array([[r0, 0, 0, 0, vc * np.cos(i), vc * np.sin(i)], [0, -0.55, 0.05, np.sqrt(P.GM / 0.55), 0, 0.0]])
    d = core.integrate_particles(fm, np.zeros(2), y0, np.full(2, 86400.0), np.zeros(2), tp.integ_config(r_escape=1e3))
    for k in range(2):
        sl = slice(d["offsets"][k], d["offsets"][k + 1])
        th = w * d["et"][sl]; c, sn = np.cos(th), np.sin(th)
        y = d["state"][sl]
        rb = np.stack([c * y[:, 0] + sn * y[:, 1], -sn * y[:, 0] + c * y[:, 1], y[:, 2]], 1)
        Ut, _, ok = T.field(rb)
        m = np.argmax(~ok) if (~ok).any() else len(ok)             # while it is in the box
        assert d["fate"][k] == 0 and m > 50
        sl, y, Ut, rb = slice(sl.start, sl.start + m), y[:m], Ut[:m], rb[:m]
        J = 0.5 * np.sum(y[:, 3:] ** 2, 1) - w * (y[:, 0] * y[:, 4] - y[:, 1] * y[:, 3]) - Ut
        assert np.abs(J / J[0] - 1).max() < 1e-8, np.abs(J / J[0] - 1).max()
        Je = jacobi(P, w, d["et"][sl], y)
        assert np.abs(Je / Je[0] - 1).max() > 1e-8            # the exact field's J is not conserved by the table's flow


def test_gravity_table_surface_skimming_trajectories_vs_exact():
    P, T = _table(0.01)
    w = 0.995 * np.sqrt(P.GM / 0.4 ** 3)
    n = 24
    fm_t, fm_e = _spin(P, w, 4 * 3600.0, T), _spin(P, w, 4 * 3600.0)
    cfg = tp.integ_config(r_escape=1e3)
    rng = np.random.default_rng(1)
    u = rng.normal(size=(n, 3)); u[:, 2] *= 0.1; u /= np.linalg.norm(u, axis=1)[:, None]
    r = np.array([P.collision_mesh.segment_hit(np.zeros((1, 3)), (2 * x)[None])[1][0] @ x for x in u])
    p0 = u * (r + 1e-4)[:, None]                                      # 0.1 m above the surface
    y0 = np.c_[p0, 1e-5 * rng.normal(size=(n, 3)) + np.cross([0, 0, w], p0)]
    t1 = np.full(n, 3 * 3600.0)
    a = core.integrate_particles(fm_t, np.zeros(n), y0, t1, np.zeros(n), cfg)
    b = core.integrate_particles(fm_e, np.zeros(n), y0, t1, np.zeros(n), cfg)
    assert (a["fate"] == b["fate"]).all()                            # impacts and survivors agree
    alive = np.where(a["fate"] == 0)[0]
    assert len(alive) >= 2
    for k in alive:                                                   # km: ~ metres after 3 h at 10 m spacing, 80 m facets
        assert np.linalg.norm(a["state"][a["offsets"][k + 1] - 1, :3] - b["state"][b["offsets"][k + 1] - 1, :3]) < 0.01
    imp = a["fate"] == 1
    assert np.median(np.abs(a["fate_et"][imp] - b["fate_et"][imp])) < 5.0
    assert (a["n_reject"] <= a["n_steps"] * 2 + 5).all() and (a["fate"][a["n_steps"] > 0] >= 0).all()


def test_gravity_table_in_the_force_model_and_python_api():
    P, T = _table(0.02, half=(0.6, 0.6, 0.55))
    t0 = np.zeros(1)
    fm_t, fm_e = _spin(P, 0.0, 1.1e5, T), _spin(P, 0.0, 1.1e5)
    # the exterior fallback works through every face of the box: the jump is the interpolation error
    hx = T.half
    for ax in range(3):
        for sgn in (-1, 1):
            q = np.array([0.1, 0.07, -0.05]) * 0.0
            q[(ax + 1) % 3], q[(ax + 2) % 3] = 0.12, -0.2
            lo, hi = q.copy(), q.copy()
            lo[ax] = sgn * (hx[ax] - 1e-7); hi[ax] = sgn * (hx[ax] + 1e-7)
            if (np.abs(lo) > hx).any() and not np.isclose(np.abs(lo[ax]), hx[ax]):
                continue
            al = fm_t.accel(t0, lo[None], t0)[0][0]
            ah = fm_t.accel(t0, hi[None], t0)[0][0]
            ae = fm_e.accel(t0, hi[None], t0)[0][0]
            assert np.allclose(ah, ae, rtol=1e-14)                       # outside: exactly the polyhedron
            assert np.linalg.norm(al - ah) / np.linalg.norm(ah) < 1e-4
    # a particle leaving the box and coming back (both ways through the faces) matches the exact field
    y0 = np.array([[0.56, 0.0, 0.0, 0.0, 1.15 * np.sqrt(P.GM / 0.56), 0.0]])   # apoapsis ~1.0 km: leaves the box and returns
    cfg = tp.integ_config(r_escape=1e3)
    a = core.integrate_particles(fm_t, t0, y0, np.array([6e4]), t0, cfg)
    b = core.integrate_particles(fm_e, t0, y0, np.array([6e4]), t0, cfg)
    assert a["fate"][0] == 0 and np.abs(a["state"][-1, :3] - b["state"][-1, :3]).max() < 1e-4
    assert (np.abs(b["state"][:, :3]).max(0) > hx).any()                       # it did leave the box
    # impact and the inside test come from the collision mesh
    y = np.array([[0.9, 0.0, 0.0, -2e-4, 0.0, 0.0], [0.05, 0.02, 0.0, 0.0, 0.0, 0.0]])
    a = core.integrate_particles(fm_t, np.zeros(2), y, np.full(2, 1e5), np.zeros(2), cfg)
    b = core.integrate_particles(fm_e, np.zeros(2), y, np.full(2, 1e5), np.zeros(2), cfg)
    assert list(a["fate"]) == list(b["fate"]) == [1, 4]
    assert abs(a["fate_et"][0] - b["fate_et"][0]) < 5.0 and np.abs(a["fate_site"][0] - b["fate_site"][0]).max() < 2e-3
    # launches (integrate_span) through the table
    p = P.collision_mesh.segment_hit(np.zeros((1, 3)), np.array([[0.9, 0.2, 0.1]]))[1][0]
    y = np.array([np.r_[p * 1.0005, 0.0, 0.0, 2e-5]])
    s = core.integrate_particles_span(fm_t, np.array([5e3]), y, np.zeros(1), np.array([1e4]), np.zeros(1), cfg)
    assert s["origin"][0] == 1
    # a separate collision mesh with a table
    Vf, Ff = bumpy(4, 0.12)
    Cf = core.CollisionMesh((Vf * 0.4) - fmesh.mass_properties(Vf * 0.4, Ff)[1] * 0, Ff)
    fm_c = _spin(P, 0.0, 1.1e5, T, Cf)
    assert fm_c.accel(t0, np.array([[0.5, 0.1, 0.0]]), t0)[1][0] == 0.0


def test_gravity_table_save_load_and_mismatch(tmp_path):
    P, T = _table(0.02)
    path = tmp_path / "t.npz"
    T.save(path)
    T2 = tp.GravityTable.load(path, P)
    pts = np.random.default_rng(2).uniform(-0.5, 0.5, (200, 3))
    pts = pts[~P.inside(pts)]
    for x, y in zip(T.field(pts), T2.field(pts)):
        np.testing.assert_array_equal(x, y)
    assert T2.meta["mesh_hash"] == T.meta["mesh_hash"] and T2.meta["version"] == tp.TABLE_VERSION
    Q, _ = _tab_body(1)
    with pytest.raises(ValueError):
        tp.GravityTable.load(path, Q)
    V, F = bumpy(2, 0.12)
    with pytest.raises(ValueError):
        tp.GravityTable.load(path, core.Polyhedron(V * 0.4, F, 3.6e-8))      # same shape (shifted COM aside), other GM
    sim, res = small_binary(order=2, t_final=1800.0)
    bt = tp.BinaryTrajectory.from_results(res, et0=1000.0)
    Vs = [icosphere(2, 1.0, ax)[0] for ax in [(0.4, 0.38, 0.34), (0.09, 0.07, 0.06)]]
    Fs = icosphere(2, 1.0)[1]
    Ps = [core.Polyhedron(v, Fs, 1.0e-9) for v in Vs]
    Tb = tp.tabulate(Ps[0], 0.02, half=(1.0, 1.0, 0.6), n_check=0)
    f = tp.ParticleField(bt, Ps[0], Ps[1], None, tp.force_config(sun_tide=False, srp=False), gravity="exact", table={0: Tb, 1: None})
    f0 = tp.ParticleField(bt, Ps[0], Ps[1], None, tp.force_config(sun_tide=False, srp=False), gravity="exact")
    pa, Ra, _, _ = bt.interpolate(bt.et[:1])
    pts = pa[0] + np.array([[0.6, 0.1, 0.05], [0.3, 0.5, 0.0]]) @ Ra[0].T
    a_t = f.accel(bt.et[0], pts)[0]
    a_e = f.accel(bt.et[0], pts, exact=True)[0]
    np.testing.assert_array_equal(a_e, f0.accel(bt.et[0], pts)[0])
    assert np.abs(a_t - a_e).max() < 1e-3 * np.abs(a_e).max()
    with pytest.raises(ValueError):
        tp.ParticleField(bt, Ps[0], Ps[1], None, tp.force_config(sun_tide=False, srp=False), gravity="exact", table={1: Tb})
    with pytest.raises(ValueError):
        tp.ParticleField(bt, Ps[0], Ps[1], None, tp.force_config(sun_tide=False, srp=False), gravity="exact", table={2: Tb})


def test_surface_cells_fall_back_and_fine_table_with_coarse_fallback(tmp_path):
    P, T = _table(0.02)
    Vc, Fc = bumpy(1, 0.12)                                           # a coarser mesh of the same body (same GM)
    Vf, Ff = _tab_body(2)[0].vertices, _tab_body(2)[0].facets
    Pc = core.Polyhedron(Vc * 0.4, Fc, 3.5e-8)
    t0 = np.zeros(1)
    # surface cells fall back to the polyhedron: exactly its field there, the table's elsewhere
    fm = _spin(P, 0.0, 1e4, T)
    near = P.collision_mesh.segment_hit(np.zeros((1, 3)), np.array([[0.9, 0.2, 0.1]]))[1][0] * 1.0003     # 0.1 m-ish above the surface
    far = np.array([[0.55, 0.2, 0.1]])
    fm.reset_counts()
    a_near = fm.accel(t0, near[None], t0)[0][0]
    assert fm.counts() == (0, 1, 0) and np.array_equal(a_near, P.field(near[None])[1][0])
    fm.accel(t0, far, t0)
    fm.accel(t0, np.array([[0.9, 0.9, 0.1]]), t0)
    assert fm.counts() == (1, 1, 1)
    # the table of the fine mesh for a body whose polyhedron is coarse: refused unless asked for; the GM must match
    with pytest.raises(ValueError):
        T.check(Pc)
    T.check(Pc, mesh=False)
    path = tmp_path / "fine.npz"
    T.save(path)
    with pytest.raises(ValueError):
        tp.GravityTable.load(path, Pc)
    tp.GravityTable.load(path, Pc, mesh=False)
    with pytest.raises(ValueError):
        T.check(core.Polyhedron(Vc * 0.4, Fc, 3.6e-8), mesh=False)
    # flight: table cells from the fine mesh, fallback from the coarse mesh, collisions on the fine one
    w = 0.3 * np.sqrt(P.GM / 0.4 ** 3)
    fm_c = _spin(Pc, w, 4e4, T, P.collision_mesh)
    fm_e = _spin(P, w, 4e4)
    y0 = np.array([[0.55, 0.0, 0.0, 0.0, 0.9 * np.sqrt(P.GM / 0.55), 0.0], [0.0, -0.5, 0.2, 0.9 * np.sqrt(P.GM / 0.5), 0.0, 0.0]])
    cfg = tp.integ_config(r_escape=1e3)
    a = core.integrate_particles(fm_c, np.zeros(2), y0, np.full(2, 3e4), np.zeros(2), cfg)
    b = core.integrate_particles(fm_e, np.zeros(2), y0, np.full(2, 3e4), np.zeros(2), cfg)
    assert list(a["fate"]) == list(b["fate"])
    for k in range(2):
        if a["fate"][k] == 0:
            assert np.linalg.norm(a["state"][a["offsets"][k + 1] - 1, :3] - b["state"][b["offsets"][k + 1] - 1, :3]) < 0.02
    # ParticleField: the coarse polyhedron + fine table needs table_mesh_check=False
    sim, res = small_binary(order=2, t_final=600.0)
    bt = tp.BinaryTrajectory.from_results(res, et0=1000.0)
    Fs = icosphere(2, 1.0)[1]
    Pa = core.Polyhedron(icosphere(2, 1.0, (0.4, 0.38, 0.34))[0], Fs, 1.0e-9)
    Pb = core.Polyhedron(icosphere(2, 1.0, (0.09, 0.07, 0.06))[0], Fs, 1.0e-9)
    Pa_fine = core.Polyhedron(icosphere(3, 1.0, (0.4, 0.38, 0.34))[0], icosphere(3, 1.0)[1], 1.0e-9)
    Tf = tp.tabulate(Pa_fine, 0.04, half=(1.0, 1.0, 0.6), n_check=0)
    cfgf = tp.force_config(sun_tide=False, srp=False)
    with pytest.raises(ValueError):
        tp.ParticleField(bt, Pa, Pb, None, cfgf, gravity="exact", table={0: Tf})
    f = tp.ParticleField(bt, Pa, Pb, None, cfgf, gravity="exact", table={0: Tf}, table_mesh_check=False,
                         collision={0: Pa_fine.collision_mesh})
    assert f.table[0] is Tf


# ── performance options: vectorised field, step control, RK5(4) ───────────────

def _bumpy_body(subdiv=3, GM=3.6e-8):
    V, F = bumpy(subdiv, amp=0.05)
    V = 0.4 * V
    V = V - fmesh.mass_properties(V, F)[1]
    return core.Polyhedron(V, F, GM)


def test_fast_field_equals_original_loops():
    P = _bumpy_body(3)
    assert P.fast is False
    rng = np.random.default_rng(5)
    d = rng.normal(size=(300, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    rad = np.r_[np.full(80, 0.405), np.full(80, 0.6), np.full(80, 3.0), np.full(40, 0.2), np.full(20, 1e-4 + 0.4)]
    pts = d * rad[:, None]
    for sl, tol in ((slice(0, 80), 1e-13), (slice(80, 160), 1e-13), (slice(160, 240), 1e-11), (slice(240, 280), 1e-12)):
        U0, A0, W0 = P.field(pts[sl], fast=False)
        U1, A1, W1 = P.field(pts[sl], fast=True)
        assert np.abs(U1 / U0 - 1).max() < tol and (np.linalg.norm(A1 - A0, axis=1) / np.linalg.norm(A0, axis=1)).max() < tol
        assert np.abs(W1 - W0).max() < 1e-12 * 4 * np.pi * 10
    # the property decides what field() uses; both are the same gradient of the same potential
    P.fast = True
    a1 = P.field(pts[:50])[1]
    P.fast = False
    assert P.field(pts[:50], fast=True)[1].tolist() == a1.tolist()
    assert np.abs(P.field(pts[:50])[1] - a1).max() < 1e-13 * np.abs(a1).max()
    # a field point on a vertex / far away / inside: finite
    P.fast = True
    for p in (P.vertices[0], P.vertices[0] * 1e4, np.zeros(3)):
        u, a, w = P.field(p[None])
        assert np.isfinite(u).all() and np.isfinite(a).all() and np.isfinite(w).all() or np.allclose(p, P.vertices[0])


def test_fast_field_in_particle_flight_matches():
    P = _bumpy_body(3)
    w = 0.9 * np.sqrt(P.GM / 0.4 ** 3)
    fm = _spin(P, w, 3 * 3600.0)
    rng = np.random.default_rng(2)
    u = rng.normal(size=(6, 3)); u[:, 2] *= 0.2; u /= np.linalg.norm(u, axis=1)[:, None]
    r = np.array([P.collision_mesh.segment_hit(np.zeros((1, 3)), (2 * x)[None])[1][0] @ x for x in u])
    p0 = u * (r + 2e-4)[:, None]
    y0 = np.c_[p0, 3e-5 * rng.normal(size=(6, 3)) + np.cross([0, 0, w], p0)]
    t1 = np.full(6, 2 * 3600.0)
    cfg = tp.integ_config(r_escape=1e3, rtol=1e-10, atol_pos=1e-9, atol_vel=1e-12, herm_tol=1e-5)
    a = core.integrate_particles(fm, np.zeros(6), y0, t1, np.zeros(6), cfg)
    P.fast = True
    b = core.integrate_particles(fm, np.zeros(6), y0, t1, np.zeros(6), cfg)
    P.fast = False
    assert (a["fate"] == b["fate"]).all()
    for k in range(6):
        ea, eb = a["offsets"][k + 1] - 1, b["offsets"][k + 1] - 1
        assert abs(a["fate_et"][k] - b["fate_et"][k]) < 1e-3
        if a["fate"][k] == 0:
            assert np.linalg.norm(a["state"][ea, :3] - b["state"][eb, :3]) < 1e-6


def test_safe_step_and_rk54_agree_with_default_and_save_work():
    P = _bumpy_body(3)
    w = 0.9 * np.sqrt(P.GM / 0.4 ** 3)
    fm = _spin(P, w, 4 * 3600.0)
    n = 8
    rng = np.random.default_rng(7)
    u = rng.normal(size=(n, 3)); u[:, 2] *= 0.2; u /= np.linalg.norm(u, axis=1)[:, None]
    r = np.array([P.collision_mesh.segment_hit(np.zeros((1, 3)), (2 * x)[None])[1][0] @ x for x in u])
    p0 = u * (r + 2e-4)[:, None]
    east = np.cross([0, 0, 1.0], p0); east /= np.linalg.norm(east, axis=1)[:, None]
    y0 = np.c_[p0, np.cross([0, 0, w], p0) + 3e-5 * east + 1e-5 * u]
    t1 = np.full(n, 3 * 3600.0)
    fine = dict(rtol=1e-11, atol_pos=1e-10, atol_vel=1e-13, herm_tol=2e-6, r_escape=1e3)
    ref = core.integrate_particles(fm, np.zeros(n), y0, t1, np.zeros(n), tp.integ_config(**dict(fine, rtol=1e-13, atol_pos=1e-12, atol_vel=1e-15, herm_tol=1e-8)))
    base = core.integrate_particles(fm, np.zeros(n), y0, t1, np.zeros(n), tp.integ_config(**fine))
    safe = core.integrate_particles(fm, np.zeros(n), y0, t1, np.zeros(n), tp.integ_config(safe_step=True, **fine))
    rk5 = core.integrate_particles(fm, np.zeros(n), y0, t1, np.zeros(n), tp.integ_config(method=1, safe_step=True, **dict(fine, rtol=1e-10, atol_pos=1e-9, atol_vel=1e-12)))
    assert tp.integ_config().method == 0 and tp.integ_config().safe_step is False       # defaults unchanged
    for d, tolkm, tolt in ((base, 2e-6, 1e-3), (safe, 2e-6, 1e-3), (rk5, 2e-5, 0.05)):
        assert (d["fate"] == ref["fate"]).all()
        for k in range(n):
            if ref["fate"][k] == 0:
                assert np.linalg.norm(d["state"][d["offsets"][k + 1] - 1, :3] - ref["state"][ref["offsets"][k + 1] - 1, :3]) < tolkm
            else:
                assert abs(d["fate_et"][k] - ref["fate_et"][k]) < tolt
    assert safe["n_eval"].sum() < 0.85 * base["n_eval"].sum()                                  # the controller wastes fewer steps
    assert safe["n_reject"].sum() < 0.5 * base["n_reject"].sum()
    assert base["n_reject_herm"].sum() > 0 and (base["n_reject_herm"] <= base["n_reject"]).all()
    assert (rk5["n_steps"] > 0).all() and rk5["n_eval"].sum() > 0


# ── high-degree exterior expansion from volume integrals, hybrid down to near the Brillouin sphere ──────────

def test_mesh_expansion_coefficients_normalisation_and_high_degree():
    # point mass and a sphere: only C00 (the polyhedron's mass), field = GM / r^2
    V, F = icosphere(3, 0.5)
    P = core.Polyhedron(V, F, 2.0e-8)
    sh = core.SphHarm.from_mesh(V, F, 20, 0.6, P.GM)
    assert sh.Cn[0] == pytest.approx(1.0, abs=1e-12) and np.abs(sh.Cn[1:]).max() < 5e-3
    # unnormalised and normalised constructors give the same field
    P = _bumpy_body(3)
    rm = P.rmax
    sh, rep = tp.fit_exterior(P, 1.05 * rm, 40, check_radii=[1.3 * rm, 2 * rm])
    un = core.SphHarm(40, sh.R, sh.GM, sh.C, sh.S)
    pts = 1.4 * rm * tp.fibonacci_sphere(50)
    assert np.allclose(un.field(pts)[1], sh.field(pts)[1], rtol=1e-12, atol=0)
    assert np.allclose(sh.accel(pts), sh.field(pts)[1], rtol=1e-14, atol=0)
    # the exact volume-integral coefficients vs the sampled least-squares fit (low degree: both well conditioned)
    lsq, _ = tp.fit_exterior(P, 1.5 * rm, 12, method="lsq")
    msh, _ = tp.fit_exterior(P, 1.5 * rm, 12)
    assert np.allclose(lsq.field(pts)[1], msh.field(pts)[1], rtol=1e-6, atol=0)
    # degree 100: stable (no overflow), and the error outside shrinks with the degree
    hi, _ = tp.fit_exterior(P, 1.05 * rm, 100)
    assert np.isfinite(hi.Cn).all() and np.isfinite(hi.field(pts)[1]).all()
    ref = P.field(pts)[1]
    errs = [np.abs(tp.truncate(hi, n).accel(pts) - ref).max() / np.abs(ref).max() for n in (10, 30, 60, 100)]
    assert errs[0] > errs[1] > errs[2] and errs[3] < 1e-10, errs


def test_exterior_auto_down_to_the_brillouin_sphere():
    P = _bumpy_body(3)
    sh, r_in, r_out, rep = tp.exterior_auto(P, k=1.15, tol=1e-8)
    assert rep["met_tol"] and r_in == pytest.approx(1.15 * P.rmax) and 30 < sh.degree < 400, rep
    assert rep[f"r={r_in:g}"]["acc_rel_max"] <= 1e-8
    # independent check: every direction at and beyond the switch sphere, the equator included
    th = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    pts = np.vstack([r * np.vstack([tp.fibonacci_sphere(300), np.c_[np.cos(th), np.sin(th), 0 * th]]) for r in (r_in, 1.3 * r_in)])
    a, b = P.field(pts)[1], sh.field(pts)[1]
    assert (np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1)).max() < 3e-8
    # a lower tolerance needs a lower degree; an unreachable one is reported
    lo = tp.exterior_auto(P, k=1.15, tol=1e-5)[0]
    assert lo.degree < sh.degree
    assert not tp.exterior_auto(P, k=1.02, tol=1e-12, degrees=(10, 30))[3]["met_tol"]


def test_hybrid_flight_near_the_brillouin_sphere_matches_exact():
    P = _bumpy_body(3)
    w = 0.9 * np.sqrt(P.GM / 0.4 ** 3)
    fm = _spin(P, w, 4 * 3600.0)
    n = 8
    rng = np.random.default_rng(11)
    u = rng.normal(size=(n, 3)); u[:, 2] *= 0.2; u /= np.linalg.norm(u, axis=1)[:, None]
    r = np.array([P.collision_mesh.segment_hit(np.zeros((1, 3)), (2 * x)[None])[1][0] @ x for x in u])
    p0 = u * (r + 2e-4)[:, None]
    east = np.cross([0, 0, 1.0], p0); east /= np.linalg.norm(east, axis=1)[:, None]
    y0 = np.c_[p0, np.cross([0, 0, w], p0) + 4e-5 * east + 2e-5 * u]
    t1 = np.full(n, 3 * 3600.0)
    cfg = tp.integ_config(r_escape=1e3, safe_step=True, rtol=1e-10, atol_pos=1e-9, atol_vel=1e-12, herm_tol=1e-5)
    a = core.integrate_particles(fm, np.zeros(n), y0, t1, np.zeros(n), cfg)
    sh, r_in, r_out, rep = tp.exterior_auto(P, k=1.15, tol=1e-7)
    fm.set_exterior(0, sh, r_in, r_out)
    b = core.integrate_particles(fm, np.zeros(n), y0, t1, np.zeros(n), cfg)
    assert (a["fate"] == b["fate"]).all()
    far = 0
    for k in range(n):
        ea, eb = a["offsets"][k + 1] - 1, b["offsets"][k + 1] - 1
        far += np.linalg.norm(a["state"][a["offsets"][k]:ea + 1, :3], axis=1).max() > r_out
        if a["fate"][k] == 0:
            assert np.linalg.norm(a["state"][ea, :3] - b["state"][eb, :3]) < 1e-5       # 1 cm
        else:
            assert abs(a["fate_et"][k] - b["fate_et"][k]) < 1e-2
    assert far >= 1       # some flights do reach the expansion's region


# ── pure spherical-harmonic gravity (gravity="sh") ────────────────────────────

_SH_NORM = {(2, 0): 5 ** 0.5, (2, 1): (5 / 3) ** 0.5, (2, 2): (5 / 12) ** 0.5}      # normalisation factors N_nm
_SH_C = {(2, 0): -0.08, (2, 1): 0.004, (2, 2): 0.0033}
_SH_S = {(2, 1): -0.003, (2, 2): 0.0021}


def _sh2(GM=3.6e-8, R=0.4):
    return tp.sh_field(2, R, GM, C=_SH_C, S=_SH_S)


def _analytic_U(p, GM, R, C, S):
    """Point mass + degree 2 with UNnormalised C_2m = Cn_2m N_2m (Cartesian form of the P_2m terms); p may be complex."""
    x, y, z = p
    r2 = x * x + y * y + z * z
    r = r2 ** 0.5
    c = {k: v * _SH_NORM[k] for k, v in C.items()}
    s = {k: v * _SH_NORM[k] for k, v in S.items()}
    q = (c[2, 0] * (3 * z * z - r2) / 2 + 3 * (c[2, 1] * x * z + s[2, 1] * y * z)
         + 3 * (c[2, 2] * (x * x - y * y) + 2 * s[2, 2] * x * y)) / r2
    return GM / r * (1 + (R / r) ** 2 * q)


def _fd(U, p, h=1e-30):
    """gradient by complex step (exact to round-off)"""
    g = np.zeros(3)
    for i in range(3):
        q = p.astype(complex); q[i] += 1j * h
        g[i] = U(q).imag / h
    return g


def _sh_model(H, w=0.0, span=1e5, collision=None):
    t = np.arange(0, span + 1, 60.0)
    q = np.stack([np.cos(w * t / 2), 0 * t, 0 * t, np.sin(w * t / 2)], 1)
    T = core.HermiteTable(t, np.zeros((len(t), 3)), np.zeros((len(t), 3)), q, np.tile([0, 0, w], (len(t), 1)))
    fm = core.ForceModel(None, None, T, None, None, tp.force_config(secondary=False, sun_tide=False, srp=False))
    fm.set_sh(0, H)
    if collision is not None:
        fm.set_collision(0, collision)
    return fm


def test_sh_degree2_matches_point_mass_j2_c22_formulas_at_all_radii():
    GM, R = 3.6e-8, 0.4
    H = _sh2(GM, R)
    pts = np.array([[0.7, 0.2, 0.3], [0.1, -0.15, 0.2], [-0.25, 0.1, -0.05], [0.05, 0.02, -0.08], [2.0, -1.0, 0.5]])
    assert (np.linalg.norm(pts, axis=1) < R).sum() >= 3                 # inside the reference sphere
    U, A = H.field(pts)
    fm = _sh_model(H)
    t0 = np.zeros(len(pts))
    Af = fm.accel(t0, pts, t0)[0]
    for p, u, a, af in zip(pts, U, A, Af):
        f = lambda q: _analytic_U(q, GM, R, _SH_C, _SH_S)
        assert u == pytest.approx(f(p), rel=1e-12)
        assert np.allclose(a, _fd(f, p), rtol=1e-11, atol=0)
        assert np.allclose(af, a, rtol=1e-13, atol=0)                   # the force model uses the same field everywhere


def test_sh_degree0_is_the_point_mass_and_degree1_is_zero_by_default():
    GM = 3.6e-8
    H = tp.sh_field(0, 0.4, GM)
    p = np.array([[0.1, 0.2, -0.1], [3.0, 1.0, 2.0]])
    U, A = H.field(p)
    r = np.linalg.norm(p, axis=1)
    assert np.allclose(U, GM / r, rtol=1e-14) and np.allclose(A, -GM * p / r[:, None] ** 3, rtol=1e-14)
    H2 = tp.sh_field(3, 0.4, GM)                                         # all higher coefficients zero
    assert np.allclose(H2.accel(p), A, rtol=1e-14) and not H2.Cn[1:].any() and not H2.Sn.any()
    # degree 1 is a centre-of-mass offset: C11 = d_x / (R sqrt3) puts the point mass at x = d (to first order)
    d = 0.01
    H1 = tp.sh_field(1, 0.4, GM, C={(1, 1): d / 0.4 / 3 ** 0.5})
    far = np.array([[5.0, 0.0, 0.0]])
    assert H1.accel(far)[0, 0] == pytest.approx(-GM / (5.0 - d) ** 2, rel=1e-4)
    with pytest.raises(ValueError):
        tp.sh_field(2, 0.4, GM, C={(3, 0): 1.0})


def test_sh_jacobi_integral_in_a_uniformly_rotating_degree2_field():
    GM = 3.6e-8
    H = _sh2(GM)
    w = 0.7 * np.sqrt(GM / 0.5 ** 3)
    fm = _sh_model(H, w, 2 * 86400.0)
    r0 = 0.55
    vc = np.sqrt(GM / r0)
    y0 = np.array([[r0, 0, 0, 0, vc, 0.3 * vc], [0.0, -0.7, 0.1, np.sqrt(GM / 0.7), 0.0, 0.2 * vc]])
    d = core.integrate_particles(fm, np.zeros(2), y0, np.full(2, 86400.0), np.zeros(2), tp.integ_config(r_escape=1e3))
    assert (d["fate"] == 0).all()
    for k in range(2):
        sl = slice(d["offsets"][k], d["offsets"][k + 1])
        th = w * d["et"][sl]; c, s = np.cos(th), np.sin(th)
        y = d["state"][sl]
        rb = np.stack([c * y[:, 0] + s * y[:, 1], -s * y[:, 0] + c * y[:, 1], y[:, 2]], 1)
        U = H.field(rb)[0]
        J = 0.5 * np.sum(y[:, 3:] ** 2, 1) - w * (y[:, 0] * y[:, 4] - y[:, 1] * y[:, 3]) - U
        assert np.abs(J / J[0] - 1).max() < 1e-9, np.abs(J / J[0] - 1).max()


def test_sh_collisions_use_the_separate_mesh_and_coefficients_change_in_place():
    V, F = icosphere(2, 0.4)
    Cm = core.CollisionMesh(V, F)
    GM = 3.6e-8
    H = tp.sh_field(2, 0.4, GM)
    fm = _sh_model(H, 0.0, 1.1e5, Cm)
    cfg = tp.integ_config(r_escape=1e3)
    y = np.array([[0.9, 0.0, 0.0, -2e-4, 0.0, 0.0], [0.05, 0.02, 0.0, 0.0, 0.0, 0.0], [0.9, 0.0, 0.0, 0.0, 2.0e-4, 0.0]])
    d = core.integrate_particles(fm, np.zeros(3), y, np.full(3, 1e5), np.zeros(3), cfg)
    assert list(d["fate"]) == [1, 4, 0]                                  # impact, starts inside the mesh, flies
    assert np.linalg.norm(d["fate_site"][0]) == pytest.approx(0.4, rel=2e-2) and d["fate_site"][0][0] > 0.3
    # launch: the span integration finds the mesh going backward
    p = Cm.segment_hit(np.zeros((1, 3)), np.array([[0.9, 0.2, 0.1]]))[1][0]
    s = core.integrate_particles_span(fm, np.array([5e3]), np.array([np.r_[p * 1.0005, 0, 0, 2e-5]]), np.zeros(1),
                                      np.array([1e4]), np.zeros(1), cfg)
    assert s["origin"][0] == 1
    # set_coefficients changes the field the model sees, no rebuild
    pt = np.array([[0.3, 0.1, 0.2]])
    a0 = fm.accel(np.zeros(1), pt, np.zeros(1))[0]
    Cn = H.Cn.copy(); Cn[3] = -0.08 / 5 ** 0.5                           # C20
    H.set_coefficients(Cn, H.Sn)
    a1 = fm.accel(np.zeros(1), pt, np.zeros(1))[0]
    assert not np.allclose(a0, a1)
    assert np.allclose(a1, tp.sh_field(2, 0.4, GM, C={(2, 0): -0.08 / 5 ** 0.5}).accel(pt), rtol=1e-13)
    H.set_coefficients(Cn, H.Sn, 2 * GM)
    assert H.GM == 2 * GM
    with pytest.raises(ValueError):
        H.set_coefficients(Cn[:3], H.Sn[:3])


def test_sh_particle_field_python_api():
    sim, res = small_binary(order=2, t_final=6 * 3600.0)
    bt = tp.BinaryTrajectory.from_results(res, et0=1000.0)
    V, F = icosphere(2, 1.0, (0.4, 0.38, 0.34))
    PB = core.Polyhedron(*icosphere(2, 1.0, (0.09, 0.07, 0.06)), 1.0e-9)
    C = core.CollisionMesh(V, F)
    fc = tp.force_config(sun_tide=False, srp=False)
    H = tp.sh_field(2, 0.4, 3.6e-8, C={(2, 0): -0.02})
    f = tp.ParticleField(bt, None, PB, None, fc, gravity="sh", sh={0: H}, collision={0: C})
    assert f.gravity == "sh" and f.exterior == {}
    r = np.array([[0.7, 0.1, 0.0]]) + bt.primary_pos[0]
    a0 = f.accel(1000.0, r)[0]
    f.set_sh(0, GM=7.2e-8)
    assert np.allclose(f.accel(1000.0, r)[0] - 0, f.accel(1000.0, r)[0]) and f.sh[0].GM == 7.2e-8
    with pytest.raises(ValueError):
        tp.ParticleField(bt, None, PB, None, fc, gravity="sh")
    with pytest.raises(ValueError):
        tp.ParticleField(bt, core.Polyhedron(V, F, 1e-9), PB, None, fc, gravity="sh", sh={0: H})
    assert np.isfinite(a0).all()


def test_sh_validation_and_c00():
    V, F = icosphere(1, 0.4)
    Fb = F.copy(); Fb[0, 0] = len(V)                                  # facet index past the last vertex
    with pytest.raises(ValueError):
        core.SphHarm.from_mesh(V, Fb, 2, 0.4, 1e-9)
    with pytest.raises(ValueError):
        core.SphHarm.from_mesh(V, F, -1, 0.4, 1e-9)
    for R in (0.0, -0.4):
        with pytest.raises(ValueError):
            core.SphHarm.from_mesh(V, F, 2, R, 1e-9)
        with pytest.raises(ValueError):
            core.SphHarm(0, R, 1e-9, np.ones(1), np.zeros(1), True)
    H = tp.sh_field(2, 0.4, 1e-9)
    Cn = H.Cn.copy(); Cn[0] = 0.9                                     # C_00 != 1 is rejected when the field is set
    H.set_coefficients(Cn, H.Sn, -1.0)
    with pytest.raises(ValueError):
        _sh_model(H)
