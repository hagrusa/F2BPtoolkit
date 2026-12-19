// bindings.cpp — pybind11 bindings for F2BPtoolkit
//
// Exposes SimConfig, SimResult, and run_simulation() as the Python
// extension module `_core`.
//
// Python layer (simulation.py) works entirely in SI units (m, kg, s).
// This layer merely passes values through; the C++ side expects km/kg/s.
// All unit conversion is done in simulation.py before calling run_simulation.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>      // std::vector, std::string, std::array
#include <pybind11/numpy.h>
#include "gubas_core.h"
#include "particles.h"

namespace py = pybind11;

using darr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using iarr = py::array_t<int, py::array::c_style | py::array::forcecast>;
static std::vector<double> tovec(const darr& a) { return std::vector<double>(a.data(), a.data() + a.size()); }
static std::vector<int> tovec_i(const iarr& a) { return std::vector<int>(a.data(), a.data() + a.size()); }
static void need_cols(const darr& a, int c, const char* name) {
    if (a.ndim() != 2 || a.shape(1) != c) throw std::invalid_argument(std::string(name) + " must be (n, " + std::to_string(c) + ")");
}

// segment_hit / ray_hit / inside (indexed and brute force), shared by Polyhedron and CollisionMesh
template <class T>
static void bind_queries(py::class_<T>& c) {
    c.def("segment_hit", [](const T& P, darr p0, darr p1) {
        need_cols(p0, 3, "p0"); need_cols(p1, 3, "p1");
        ssize_t n = p0.shape(0);
        darr S(n), H({n, (ssize_t)3});
        double *s = S.mutable_data(), *h = H.mutable_data();
        for (ssize_t i = 0; i < n; i++) {
            if (!P.segment_hit(p0.data() + 3*i, p1.data() + 3*i, s + i, h + 3*i)) {
                s[i] = std::nan(""); h[3*i] = h[3*i+1] = h[3*i+2] = std::nan("");
            }
        }
        return py::make_tuple(S, H);
    }, py::arg("p0"), py::arg("p1"), "first intersection of segments p0->p1 (n,3), through the grid index: (fraction s or NaN, point)")
    .def("segment_hit_brute", [](const T& P, darr p0, darr p1) {
        need_cols(p0, 3, "p0"); need_cols(p1, 3, "p1");
        ssize_t n = p0.shape(0);
        darr S(n), H({n, (ssize_t)3});
        double *s = S.mutable_data(), *h = H.mutable_data();
        for (ssize_t i = 0; i < n; i++) {
            if (!P.collision_mesh().segment_hit_brute(p0.data() + 3*i, p1.data() + 3*i, s + i, h + 3*i)) {
                s[i] = std::nan(""); h[3*i] = h[3*i+1] = h[3*i+2] = std::nan("");
            }
        }
        return py::make_tuple(S, H);
    }, py::arg("p0"), py::arg("p1"), "segment_hit testing every facet (for checking the index)")
    .def("ray_hit", [](const T& P, darr p, darr d) {
        need_cols(p, 3, "p"); need_cols(d, 3, "d");
        ssize_t n = p.shape(0);
        py::array_t<bool> out(n);
        bool* o = out.mutable_data();
        for (ssize_t i = 0; i < n; i++) o[i] = P.ray_hit(p.data() + 3*i, d.data() + 3*i, 1e-9);
        return out;
    }, py::arg("p"), py::arg("d"), "does the ray from p (n,3) along unit d (n,3) hit the surface (t > 1e-9)?")
    .def("ray_hit_brute", [](const T& P, darr p, darr d) {
        need_cols(p, 3, "p"); need_cols(d, 3, "d");
        ssize_t n = p.shape(0);
        py::array_t<bool> out(n);
        bool* o = out.mutable_data();
        for (ssize_t i = 0; i < n; i++) o[i] = P.collision_mesh().ray_hit_brute(p.data() + 3*i, d.data() + 3*i, 1e-9);
        return out;
    }, py::arg("p"), py::arg("d"), "ray_hit testing every facet")
    .def("inside", [](const T& P, darr pts) {
        need_cols(pts, 3, "points");
        ssize_t n = pts.shape(0);
        py::array_t<bool> out(n);
        for (ssize_t i = 0; i < n; i++) out.mutable_data()[i] = P.inside(pts.data() + 3*i);
        return out;
    }, py::arg("points"), "is each body-frame point (n,3) inside? Exact ray parity through the grid index")
    .def("inside_brute", [](const T& P, darr pts) {
        need_cols(pts, 3, "points");
        ssize_t n = pts.shape(0);
        py::array_t<bool> out(n);
        for (ssize_t i = 0; i < n; i++) out.mutable_data()[i] = P.collision_mesh().inside_brute(pts.data() + 3*i);
        return out;
    }, py::arg("points"), "inside testing every facet");
}

static void bind_particles(py::module_& m) {
    using namespace f2bp;
    py::class_<CollisionMesh> cmesh(m, "CollisionMesh",
        "A closed triangle mesh (km, body frame) for impact detection only: no gravity tables, so it stays cheap for "
        "millions of facets. Uniform-grid index built at construction; segment_hit / ray_hit / inside give exactly "
        "the brute-force answers. Vertices (nv,3), facets (nf,3) 0-based, counter-clockwise from outside; checked "
        "closed, consistently oriented, positive volume.");
    cmesh.def(py::init([](darr V, iarr F, bool check) {
            need_cols(V, 3, "vertices");
            if (F.ndim() != 2 || F.shape(1) != 3) throw std::invalid_argument("facets must be (nf, 3)");
            return CollisionMesh(tovec(V), tovec_i(F), check);
        }), py::arg("vertices"), py::arg("facets"), py::arg("check") = true)
        .def_property_readonly("volume", &CollisionMesh::volume)
        .def_property_readonly("rmax", &CollisionMesh::rmax)
        .def_property_readonly("n_vertices", &CollisionMesh::nv)
        .def_property_readonly("n_facets", &CollisionMesh::nf)
        .def_property_readonly("n_cells", &CollisionMesh::ncells)
        .def_property_readonly("index_bytes", &CollisionMesh::index_bytes);
    bind_queries<CollisionMesh>(cmesh);

    auto poly = py::class_<Polyhedron>(m, "Polyhedron",
        "Constant-density polyhedron gravity (Werner & Scheeres 1997) and mesh intersection (grid-indexed, see CollisionMesh).\n"
        "Units km, km^3/s^2. Vertices (nv,3), facets (nf,3) 0-based, counter-clockwise from outside.")
        .def(py::init([](darr V, iarr F, double GM) {
            need_cols(V, 3, "vertices");
            if (F.ndim() != 2 || F.shape(1) != 3) throw std::invalid_argument("facets must be (nf, 3)");
            return Polyhedron(tovec(V), tovec_i(F), GM);
        }), py::arg("vertices"), py::arg("facets"), py::arg("GM"))
        .def_property_readonly("GM", &Polyhedron::GM)
        .def_property_readonly("volume", &Polyhedron::volume)
        .def_property_readonly("rmax", &Polyhedron::rmax)
        .def_property_readonly("n_vertices", &Polyhedron::nv)
        .def_property_readonly("n_facets", &Polyhedron::nf)
        .def_property_readonly("n_edges", &Polyhedron::ne)
        .def_property_readonly("vertices", [](const Polyhedron& P) { return darr({(ssize_t)P.nv(), (ssize_t)3}, P.vertices().data()); })
        .def_property_readonly("facets", [](const Polyhedron& P) { return iarr({(ssize_t)P.nf(), (ssize_t)3}, P.facets().data()); })
        .def_property_readonly("collision_mesh", &Polyhedron::collision_mesh, py::return_value_policy::reference_internal)
        .def_property("fast", &Polyhedron::fast, &Polyhedron::set_fast,
            "True: field() uses the vectorised evaluation (inlined log / atan2, ~1e-15 relative from the original loops); default False")
        .def("field", [](const Polyhedron& P, darr pts, int fast) {
            need_cols(pts, 3, "points");
            bool fst = fast < 0 ? P.fast() : fast != 0;
            ssize_t n = pts.shape(0);
            darr U(n), A({n, (ssize_t)3}), W(n);
            const double* p = pts.data();
            double *u = U.mutable_data(), *a = A.mutable_data(), *w = W.mutable_data();
            {
                py::gil_scoped_release rel;
                #pragma omp parallel for schedule(dynamic, 16)
                for (ssize_t i = 0; i < n; i++) {
                    if (fst) P.field_fast(p + 3*i, u + i, a + 3*i, w + i); else P.field_ref(p + 3*i, u + i, a + 3*i, w + i);
                }
            }
            return py::make_tuple(U, A, W);
        }, py::arg("points"), py::arg("fast") = -1, "(U, acc, omega) at body-frame points (n,3); fast=True/False overrides the polyhedron's setting: potential (km^2/s^2, positive), acceleration (km/s^2), solid-angle sum (4 pi inside)");
    bind_queries(poly);

    py::class_<SphHarm>(m, "SphHarm",
        "Exterior spherical-harmonic gravity, U = GM/R sum (R/r)^(n+1) P_nm (C_nm cos m lon + S_nm sin m lon), C and S indexed n(n+1)/2+m: "
        "fully normalised coefficients (normalized=True) or unnormalised (Montenbruck & Gill 2000).")
        .def(py::init([](int N, double R, double GM, darr C, darr S, bool normalized) {
            if (!(R > 0.)) throw py::value_error("R must be > 0");
            return SphHarm(N, R, GM, tovec(C), tovec(S), normalized);
        }), py::arg("degree"), py::arg("R"), py::arg("GM"), py::arg("C"), py::arg("S"), py::arg("normalized") = false)
        .def_static("from_mesh", [](darr V, iarr F, int N, double R, double GM, int order, int threads) {
            need_cols(V, 3, "vertices");
            if (F.ndim() != 2 || F.shape(1) != 3) throw std::invalid_argument("facets must be (nf, 3)");
            if (N < 0) throw py::value_error("degree must be >= 0");
            if (!(R > 0.)) throw py::value_error("R must be > 0");
            auto Vv = tovec(V); auto Fv = tovec_i(F);
            for (int idx : Fv) if (idx < 0 || idx >= V.shape(0)) throw py::value_error("facet index out of range of the vertices");
            py::gil_scoped_release rel;
            return SphHarm::from_mesh(Vv.data(), Fv.data(), (size_t)F.shape(0), N, R, GM, order, threads);
        }, py::arg("vertices"), py::arg("facets"), py::arg("degree"), py::arg("R"), py::arg("GM"), py::arg("order") = 0, py::arg("threads") = 0,
           "Normalised coefficients of the uniform-density polyhedron from its volume integrals (exact to the quadrature order; order 0: automatic)")
        .def_property_readonly("degree", &SphHarm::degree)
        .def_property_readonly("R", &SphHarm::R)
        .def_property_readonly("GM", &SphHarm::GM)
        .def_property_readonly("C", [](const SphHarm& H) { auto c = H.C(); return py::array_t<double>(c.size(), c.data()); })
        .def_property_readonly("S", [](const SphHarm& H) { auto c = H.S(); return py::array_t<double>(c.size(), c.data()); })
        .def_property_readonly("Cn", [](const SphHarm& H) { return py::array_t<double>(H.Cn().size(), H.Cn().data()); })
        .def_property_readonly("Sn", [](const SphHarm& H) { return py::array_t<double>(H.Sn().size(), H.Sn().data()); })
        .def("set_coefficients", [](SphHarm& H, darr Cn, darr Sn, double GM) {
            H.set_coefficients(tovec(Cn), tovec(Sn), GM);
        }, py::arg("Cn"), py::arg("Sn"), py::arg("GM") = -1.,
           "Replace the normalised coefficients (and the GM if >= 0) in place, same degree and radius; cheap, for fitting")
        .def("field", [](const SphHarm& H, darr pts) {
            need_cols(pts, 3, "points");
            ssize_t n = pts.shape(0);
            darr U(n), A({n, (ssize_t)3});
            for (ssize_t i = 0; i < n; i++) H.field(pts.data() + 3*i, U.mutable_data() + i, A.mutable_data() + 3*i);
            return py::make_tuple(U, A);
        }, py::arg("points"))
        .def("accel", [](const SphHarm& H, darr pts) {
            need_cols(pts, 3, "points");
            ssize_t n = pts.shape(0);
            darr A({n, (ssize_t)3});
            for (ssize_t i = 0; i < n; i++) H.field(pts.data() + 3*i, nullptr, A.mutable_data() + 3*i);
            return A;
        }, py::arg("points"), "acceleration only (no potential)")
        .def_static("basis", [](int N, double R, darr pts) {
            need_cols(pts, 3, "points");
            ssize_t n = pts.shape(0), nc = SphHarm::ncoef(N);
            darr B({n, 2 * nc});
            for (ssize_t i = 0; i < n; i++) SphHarm::basis(N, R, pts.data() + 3*i, B.mutable_data() + 2*nc*i);
            return B;
        }, py::arg("degree"), py::arg("R"), py::arg("points"), "(n, 2*ncoef): the normalised basis [V_nm..., W_nm...] at each point (fit normalised coefficients)");

    py::class_<HermiteTable>(m, "HermiteTable",
        "Tabulated trajectory: cubic Hermite in position/velocity; optional attitude as quaternions "
        "(scalar first, body->inertial) with body-frame angular velocities.")
        .def(py::init([](darr t, darr pos, darr vel, py::object q, py::object w) {
            need_cols(pos, 3, "pos"); need_cols(vel, 3, "vel");
            std::vector<double> qv, wv;
            if (!q.is_none()) { darr qa = q.cast<darr>(); need_cols(qa, 4, "q"); qv = tovec(qa); }
            if (!w.is_none()) { darr wa = w.cast<darr>(); need_cols(wa, 3, "w"); wv = tovec(wa); }
            return HermiteTable(tovec(t), tovec(pos), tovec(vel), qv, wv);
        }), py::arg("t"), py::arg("pos"), py::arg("vel"), py::arg("q") = py::none(), py::arg("w") = py::none())
        .def_property_readonly("t0", &HermiteTable::t0)
        .def_property_readonly("t1", &HermiteTable::t1)
        .def("eval", [](const HermiteTable& T, darr t) {
            ssize_t n = t.size();
            darr P({n, (ssize_t)3}), V({n, (ssize_t)3}), R({n, (ssize_t)3, (ssize_t)3});
            for (ssize_t i = 0; i < n; i++)
                T.eval(t.data()[i], P.mutable_data() + 3*i, V.mutable_data() + 3*i,
                       T.has_attitude() ? R.mutable_data() + 9*i : nullptr);
            if (!T.has_attitude()) return py::object(py::make_tuple(P, V, py::none()));
            return py::object(py::make_tuple(P, V, R));
        }, py::arg("t"));

    py::class_<GravityTable>(m, "GravityTable",
        "A polyhedron's potential and gradient on a dense uniform Cartesian grid (body frame, box of half-widths hx, hy, hz), "
        "interpolated by tricubic Hermite polynomials; acceleration = gradient of the interpolant. "
        "Use particles.tabulate to build, save and check one.")
        .def(py::init([](std::array<int, 3> n, double h, double GM, darr dat, bool mixed, int margin) {
            return GravityTable(n.data(), h, GM, tovec(dat), mixed, margin);
        }), py::arg("n"), py::arg("spacing"), py::arg("GM"), py::arg("data"), py::arg("mixed") = true, py::arg("margin") = 0,
        "n = (nx, ny, nz) (odd) nodes per axis; data (nx ny nz, 4) = U, ax, ay, az per node (x slowest; NaN = not tabulated)")
        .def_static("build", [](const Polyhedron& P, double h, std::array<double, 3> half, int threads, bool mixed, int margin) {
            py::gil_scoped_release rel;
            return GravityTable::build(P, h, half.data(), threads, mixed, margin);
        }, py::arg("poly"), py::arg("spacing"), py::arg("half"), py::arg("threads") = 0, py::arg("mixed") = true, py::arg("margin") = 0)
        .def_property_readonly("margin", &GravityTable::margin)
        .def_property_readonly("n_evaluated", &GravityTable::n_tab)
        .def_property_readonly("n_valid", &GravityTable::n_valid)
        .def_property_readonly("GM", &GravityTable::GM)
        .def_property_readonly("n", [](const GravityTable& T) { return std::array<int, 3>{T.n(0), T.n(1), T.n(2)}; })
        .def_property_readonly("spacing", &GravityTable::h)
        .def_property_readonly("half", [](const GravityTable& T) { return std::array<double, 3>{T.half(0), T.half(1), T.half(2)}; })
        .def_property_readonly("mixed", &GravityTable::mixed)
        .def_property_readonly("n_nodes", &GravityTable::nodes)
        .def_property_readonly("nbytes", &GravityTable::bytes)
        .def_property_readonly("data", [](const GravityTable& T) { auto d = T.data4(); return darr({(ssize_t)T.nodes(), (ssize_t)4}, d.data()); })
        .def("field", [](const GravityTable& T, darr pts) {
            need_cols(pts, 3, "points");
            ssize_t n = pts.shape(0);
            darr U(n), A({n, (ssize_t)3});
            py::array_t<bool> ok(n);
            for (ssize_t i = 0; i < n; i++) {
                bool o = T.field(pts.data() + 3*i, U.mutable_data() + i, A.mutable_data() + 3*i);
                ok.mutable_data()[i] = o;
                if (!o) { U.mutable_data()[i] = std::nan(""); for (int k = 0; k < 3; k++) A.mutable_data()[3*i+k] = std::nan(""); }
            }
            return py::make_tuple(U, A, ok);
        }, py::arg("points"), "(U, acc, ok) at body-frame points (n,3); NaN and ok False outside the box or in an unused cell");

    py::class_<ForceConfig>(m, "ForceConfig")
        .def(py::init<>())
        .def_readwrite("primary", &ForceConfig::primary)
        .def_readwrite("secondary", &ForceConfig::secondary)
        .def_readwrite("sun_tide", &ForceConfig::sun_tide)
        .def_readwrite("srp", &ForceConfig::srp)
        .def_readwrite("eclipse", &ForceConfig::eclipse)
        .def_readwrite("GM_sun", &ForceConfig::GM_sun)
        .def_readwrite("P_srp_1au", &ForceConfig::P_srp_1au)
        .def_readwrite("au_km", &ForceConfig::au_km);

    py::class_<ForceModel>(m, "ForceModel")
        .def(py::init<const Polyhedron*, const Polyhedron*, const HermiteTable*, const HermiteTable*,
                      const HermiteTable*, ForceConfig>(),
             py::arg("primary"), py::arg("secondary"), py::arg("primary_traj"), py::arg("secondary_traj"),
             py::arg("sun"), py::arg("cfg"),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
             py::keep_alive<1, 5>(), py::keep_alive<1, 6>())
        .def("set_exterior", &ForceModel::set_exterior, py::arg("body"), py::arg("expansion"), py::arg("r_in"),
             py::arg("r_out"), py::keep_alive<1, 3>(),
             "Body 0/1's gravity: polyhedron inside r_in, the expansion outside r_out (km from its centre), "
             "C2 blend between; expansion=None for the exact polyhedron everywhere")
        .def("set_sh", [](ForceModel& fm, int body, const SphHarm* sh) {
            if (body < 0 || body > 1) throw std::invalid_argument("body must be 0 or 1");
            if (sh && std::fabs(sh->Cn()[0] - 1.) > 1e-9) throw py::value_error("SphHarm C_00 must be 1 (the field is GM/R times the series)");
            fm.set_sh(body, sh);
        }, py::arg("body"), py::arg("sh"), py::keep_alive<1, 3>(),
        "Body 0/1's gravity is this SphHarm at all radii (no polyhedron needed: pass None for it in the constructor); "
        "SphHarm.set_coefficients changes it between flights")
        .def("set_collision", [](ForceModel& fm, int body, const CollisionMesh* m) {
            if (body < 0 || body > 1) throw std::invalid_argument("body must be 0 or 1");
            fm.set_collision(body, m);
        }, py::arg("body"), py::arg("mesh"), py::keep_alive<1, 3>(),
        "Body 0/1's impacts, launch sites, starts-inside check and eclipses use this CollisionMesh (None: the "
        "gravity polyhedron's own facets). Gravity stays on the polyhedron.")
        .def("set_collision", [](ForceModel& fm, int body, const Polyhedron* p) {
            if (body < 0 || body > 1) throw std::invalid_argument("body must be 0 or 1");
            fm.set_collision(body, p ? &p->collision_mesh() : nullptr);
        }, py::arg("body"), py::arg("mesh"), py::keep_alive<1, 3>())
        .def("set_table", [](ForceModel& fm, int body, const GravityTable* t) {
            if (body < 0 || body > 1) throw std::invalid_argument("body must be 0 or 1");
            fm.set_table(body, t);
        }, py::arg("body"), py::arg("table"), py::keep_alive<1, 3>(),
        "Body 0/1's gravity from this GravityTable inside its box (None: none). The inside test "
        "is then the collision mesh's, not the solid-angle sum.")
        .def("counts", [](const ForceModel& fm) { long c[3]; fm.counts(c); return py::make_tuple(c[0], c[1], c[2]); },
             "(table, unused cell inside the box, outside the box): gravity evaluations of bodies with a table")
        .def("reset_counts", &ForceModel::reset_counts)
        .def("ext_counts", [](const ForceModel& M) { long c[3]; M.ext_counts(c); return py::make_tuple(c[0], c[1], c[2]); },
             "(polyhedron only, expansion only, blend) evaluations of the exterior switch since reset_counts (both bodies)")
        .def("use_tables", &ForceModel::use_tables, py::arg("on"), "False: ignore the tables (exact polyhedron), for checking")
        .def_property_readonly("tmin", &ForceModel::tmin)
        .def_property_readonly("tmax", &ForceModel::tmax)
        .def("accel", [](const ForceModel& fm, darr t, darr r, darr cram) {
            need_cols(r, 3, "r");
            ssize_t n = r.shape(0);
            if (t.size() != n || cram.size() != n) throw std::invalid_argument("t, r, cram sizes");
            darr A({n, (ssize_t)3}), OA(n), OB(n);
            py::array_t<int> S(n);
            for (ssize_t i = 0; i < n; i++) {
                int sh;
                fm.accel(t.data()[i], r.data() + 3*i, cram.data()[i], A.mutable_data() + 3*i,
                         OA.mutable_data() + i, OB.mutable_data() + i, &sh);
                S.mutable_data()[i] = sh;
            }
            return py::make_tuple(A, OA, OB, S);
        }, py::arg("t"), py::arg("r"), py::arg("cram"),
        "(acc km/s^2, omega_primary, omega_secondary, shadow 0/1/2) at inertial points");

    py::class_<IntegConfig>(m, "IntegConfig")
        .def(py::init<>())
        .def_readwrite("rtol", &IntegConfig::rtol)
        .def_readwrite("atol_pos", &IntegConfig::atol_pos)
        .def_readwrite("atol_vel", &IntegConfig::atol_vel)
        .def_readwrite("hmax", &IntegConfig::hmax)
        .def_readwrite("hmin", &IntegConfig::hmin)
        .def_readwrite("herm_tol", &IntegConfig::herm_tol)
        .def_readwrite("r_escape", &IntegConfig::r_escape)
        .def_readwrite("sub_dt", &IntegConfig::sub_dt)
        .def_readwrite("max_steps", &IntegConfig::max_steps)
        .def_readwrite("method", &IntegConfig::method)
        .def_readwrite("safe_step", &IntegConfig::safe_step)
        .def_readwrite("threads", &IntegConfig::threads);

    auto pack = [](std::vector<ParticleOut>& res) {
        ssize_t n = (ssize_t)res.size(), N = 0;
        for (auto& r : res) N += (ssize_t)r.t.size();
        py::array_t<long long> off(n + 1);
        py::array_t<int> fate(n), origin(n);
        darr fate_t(n), site({n, (ssize_t)3}), origin_t(n), osite({n, (ssize_t)3}), T(N), Y({N, (ssize_t)6}), cpu(n);
        py::array_t<long long> nst(n), nrej(n), nev(n), nrh(n);
        ssize_t k = 0;
        for (ssize_t i = 0; i < n; i++) {
            auto& r = res[i];
            off.mutable_data()[i] = k;
            fate.mutable_data()[i] = r.fate; fate_t.mutable_data()[i] = r.fate_t;
            origin.mutable_data()[i] = r.origin; origin_t.mutable_data()[i] = r.origin_t;
            for (int j = 0; j < 3; j++) { site.mutable_data()[3*i+j] = r.site[j]; osite.mutable_data()[3*i+j] = r.origin_site[j]; }
            nst.mutable_data()[i] = r.n_steps; nrej.mutable_data()[i] = r.n_reject; nev.mutable_data()[i] = r.n_eval; nrh.mutable_data()[i] = r.n_reject_herm;
            cpu.mutable_data()[i] = r.cpu_s;
            std::copy(r.t.begin(), r.t.end(), T.mutable_data() + k);
            std::copy(r.y.begin(), r.y.end(), Y.mutable_data() + 6*k);
            k += (ssize_t)r.t.size();
        }
        off.mutable_data()[n] = k;
        py::dict d;
        d["offsets"] = off; d["fate"] = fate; d["fate_et"] = fate_t; d["fate_site"] = site;
        d["origin"] = origin; d["origin_et"] = origin_t; d["origin_site"] = osite;
        d["et"] = T; d["state"] = Y; d["n_steps"] = nst; d["n_reject"] = nrej; d["n_eval"] = nev; d["n_reject_herm"] = nrh;
        d["wall_s"] = cpu;
        return d;
    };

    m.def("integrate_particles", [pack](const ForceModel& fm, darr t0, darr y0, darr t1, darr cram,
                                        const IntegConfig& ic) {
        need_cols(y0, 6, "y0");
        std::vector<ParticleOut> res;
        {
            std::vector<double> a = tovec(t0), b = tovec(y0), c = tovec(t1), d = tovec(cram);
            py::gil_scoped_release rel;
            res = integrate_particles(fm, a, b, c, d, ic);
        }
        return pack(res);
    }, py::arg("force_model"), py::arg("t0"), py::arg("y0"), py::arg("t1"), py::arg("cram"), py::arg("cfg"),
    "Integrate test particles from t0 to t1 (backward if t1 < t0; samples then in decreasing time), "
    "OpenMP over particles. Returns a dict of arrays; fate codes 0 alive, 1 impact_primary, "
    "2 impact_secondary, 3 escape, 4 failed.");

    m.def("integrate_particles_span", [pack](const ForceModel& fm, darr t0, darr y0, darr tstart, darr tend,
                                             darr cram, const IntegConfig& ic) {
        need_cols(y0, 6, "y0");
        std::vector<ParticleOut> res;
        {
            std::vector<double> a = tovec(t0), b = tovec(y0), c = tovec(tstart), e = tovec(tend), d = tovec(cram);
            py::gil_scoped_release rel;
            res = integrate_particles_span(fm, a, b, c, e, d, ic);
        }
        return pack(res);
    }, py::arg("force_model"), py::arg("t0"), py::arg("y0"), py::arg("tstart"), py::arg("tend"), py::arg("cram"), py::arg("cfg"),
    "Integrate each particle from its state at t0 backward to tstart and forward to tend; samples increase in "
    "time. 'origin' is the backward end's code (0 reached tstart, 1/2 launched from the primary/secondary, "
    "3 came from beyond r_escape, 4 failed), 'fate' the forward end's.");
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "F2BPtoolkit C++ extension — Full Two-Body Problem integrator";
    bind_particles(m);

    // ── SimConfig ─────────────────────────────────────────────────────────────
    py::class_<SimConfig>(m, "SimConfig",
        "Input configuration for a F2BP simulation.\n\n"
        "All length quantities in km, masses in kg, times in seconds.\n"
        "The Python Simulation class is responsible for unit conversion.")
        .def(py::init<>())

        // Gravity / expansion orders
        .def_readwrite("G",             &SimConfig::G)
        .def_readwrite("gravity_order", &SimConfig::gravity_order)
        .def_readwrite("fast_potential", &SimConfig::fast_potential)
        .def_readwrite("order_a",       &SimConfig::order_a)
        .def_readwrite("order_b",       &SimConfig::order_b)

        // Primary shape
        .def_readwrite("a_shape",    &SimConfig::a_shape)
        .def_readwrite("aA",         &SimConfig::aA)
        .def_readwrite("bA",         &SimConfig::bA)
        .def_readwrite("cA",         &SimConfig::cA)
        .def_readwrite("rhoA",       &SimConfig::rhoA)
        .def_readwrite("tet_fileA",  &SimConfig::tet_fileA)
        .def_readwrite("vert_fileA", &SimConfig::vert_fileA)

        // Secondary shape
        .def_readwrite("b_shape",    &SimConfig::b_shape)
        .def_readwrite("aB",         &SimConfig::aB)
        .def_readwrite("bB",         &SimConfig::bB)
        .def_readwrite("cB",         &SimConfig::cB)
        .def_readwrite("rhoB",       &SimConfig::rhoB)
        .def_readwrite("tet_fileB",  &SimConfig::tet_fileB)
        .def_readwrite("vert_fileB", &SimConfig::vert_fileB)

        // Initial state: list/array of 30 doubles
        // pybind11/stl.h converts between Python list and std::array<double,30>
        .def_readwrite("x0", &SimConfig::x0)

        // Integration settings
        .def_readwrite("integ_flag", &SimConfig::integ_flag)
        .def_readwrite("t0",         &SimConfig::t0)
        .def_readwrite("tf",         &SimConfig::tf)
        .def_readwrite("dt",         &SimConfig::dt)
        .def_readwrite("tol",        &SimConfig::tol)
        .def_readwrite("out_freq",   &SimConfig::out_freq)
        .def_readwrite("exact_out",  &SimConfig::exact_out)

        // Perturbation toggles
        .def_readwrite("flyby_toggle", &SimConfig::flyby_toggle)
        .def_readwrite("helio_toggle", &SimConfig::helio_toggle)
        .def_readwrite("sg_toggle",    &SimConfig::sg_toggle)
        .def_readwrite("tt_toggle",    &SimConfig::tt_toggle)

        // Flyby perturber parameters
        .def_readwrite("Mplanet",  &SimConfig::Mplanet)
        .def_readwrite("a_hyp",    &SimConfig::a_hyp)
        .def_readwrite("e_hyp",    &SimConfig::e_hyp)
        .def_readwrite("i_hyp",    &SimConfig::i_hyp)
        .def_readwrite("RAAN_hyp", &SimConfig::RAAN_hyp)
        .def_readwrite("om_hyp",   &SimConfig::om_hyp)
        .def_readwrite("tau_hyp",  &SimConfig::tau_hyp)

        // Heliocentric orbit parameters
        .def_readwrite("Msolar",     &SimConfig::Msolar)
        .def_readwrite("a_helio",    &SimConfig::a_helio)
        .def_readwrite("e_helio",    &SimConfig::e_helio)
        .def_readwrite("i_helio",    &SimConfig::i_helio)
        .def_readwrite("RAAN_helio", &SimConfig::RAAN_helio)
        .def_readwrite("om_helio",   &SimConfig::om_helio)
        .def_readwrite("tau_helio",  &SimConfig::tau_helio)

        // Solar radiation / Hill gravity
        .def_readwrite("sol_rad", &SimConfig::sol_rad)
        .def_readwrite("au_def",  &SimConfig::au_def)

        // Tidal torque parameters
        .def_readwrite("love1",   &SimConfig::love1)
        .def_readwrite("love2",   &SimConfig::love2)
        .def_readwrite("refrad1", &SimConfig::refrad1)
        .def_readwrite("refrad2", &SimConfig::refrad2)
        .def_readwrite("eps1",    &SimConfig::eps1)
        .def_readwrite("eps2",    &SimConfig::eps2)
        .def_readwrite("Msun",    &SimConfig::Msun)

        .def("__repr__", [](const SimConfig& c) {
            return "<SimConfig G=" + std::to_string(c.G) +
                   " order=" + std::to_string(c.gravity_order) +
                   " tf=" + std::to_string(c.tf) + ">";
        });

    // ── SimResult ─────────────────────────────────────────────────────────────
    py::class_<SimResult>(m, "SimResult",
        "Output from run_simulation().\n\n"
        "Lengths in km, velocities in km/s, angular velocities in rad/s.\n"
        "Masses in kg, inertia in kg·km².\n"
        "The Python SimulationResults class converts km → m.")
        .def(py::init<>())

        .def_readwrite("status",            &SimResult::status)
        .def_readwrite("times",             &SimResult::times)
        .def_readwrite("states",            &SimResult::states)
        .def_readwrite("hyp_states",        &SimResult::hyp_states)
        .def_readwrite("solar_states",      &SimResult::solar_states)
        .def_readwrite("potential_energy",  &SimResult::potential_energy)
        .def_readwrite("mass_primary",      &SimResult::mass_primary)
        .def_readwrite("mass_secondary",    &SimResult::mass_secondary)
        .def_readwrite("inertia_primary",   &SimResult::inertia_primary)
        .def_readwrite("inertia_secondary", &SimResult::inertia_secondary)

        .def("__repr__", [](const SimResult& r) {
            return "<SimResult status='" + r.status +
                   "' n_steps=" + std::to_string(r.times.size()) + ">";
        });

    // ── run_simulation ────────────────────────────────────────────────────────
    m.def("run_simulation", &run_simulation,
          py::arg("cfg"),
          py::call_guard<py::gil_scoped_release>(),
          "Run a Full Two-Body Problem simulation.\n\n"
          "Parameters\n"
          "----------\n"
          "cfg : SimConfig\n"
          "    Fully populated configuration struct.\n\n"
          "Returns\n"
          "-------\n"
          "SimResult\n"
          "    Times (s), states (N×30, km/km·s/rad·s), masses (kg),\n"
          "    inertia tensors (kg·km²), and optional perturber states.");
}
