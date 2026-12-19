#pragma once
// particles.h — massless test particles in a stored F2BP binary trajectory.
//
// Units: km, s, km^3/s^2 (GM), rad.  Frames: an inertial frame N (e.g. J2000 axes),
// origin at the binary barycentre.  Attitudes R map body-fixed vectors to N.
//
// Pieces:
//   CollisionMesh     a closed triangle mesh with a uniform-grid index: exact segment / ray
//                     intersection (Moller-Trumbore) and point-inside (ray parity), no gravity tables.
//   Polyhedron        constant-density polyhedron gravity (Werner & Scheeres 1997); owns a
//                     CollisionMesh of its own facets for the intersection queries.
//   HermiteTable      a tabulated trajectory: positions + velocities (cubic Hermite),
//                     optionally attitudes as quaternions + body angular velocities
//                     (quaternion cubic Hermite, renormalised).
//   GravityTable      a polyhedron's potential and gradient tabulated on a dense uniform Cartesian grid
//                     (body frame) and interpolated (tricubic Hermite; acceleration = its gradient).
//   ForceModel        polyhedron gravity of the primary and secondary at their
//                     interpolated poses + solar tide + SRP cannonball with eclipses;
//                     optionally a separate (finer) CollisionMesh per body for impacts.
//   integrate_particles  Prince-Dormand RK8(7)13M per particle, OpenMP over particles,
//                     with impact / escape detection and dense-enough output.

#include <vector>
#include <string>
#include <cstdint>
#include <algorithm>
#include <atomic>

namespace f2bp {

// ─────────────────────────────────────────────────────────────────────────────
// A closed, outward-oriented triangle mesh (body frame, km) for intersection queries only.
// The facets are binned in a uniform 3-D grid over the bounding box (CSR cell lists, ~4 cells
// per facet); segments and rays walk the cells they cross (Amanatides-Woo) and test only those
// facets, so a segment near but outside the surface costs a few empty cells. Any closed mesh
// works (non-convex, non-star-shaped, several lobes). Queries are const and thread-safe, and
// return exactly what the *_brute versions (every facet, Moller-Trumbore) return.
class CollisionMesh {
public:
    CollisionMesh() {}
    // V: nv x 3 (km), F: nf x 3 (0-based, counter-clockwise from outside). check: verify the mesh
    // is closed, consistently oriented and of positive volume (throws std::invalid_argument).
    CollisionMesh(const std::vector<double>& V, const std::vector<int>& F, bool check = true);

    // First intersection of segment p0->p1 with the surface: true, the fraction s in [0,1] and
    // the point.
    bool segment_hit(const double p0[3], const double p1[3], double* s, double hit[3]) const;
    // Does the ray from p along d (unit; t in units of |d|) hit the surface at t > tmin (tmin >= 0)?
    bool ray_hit(const double p[3], const double d[3], double tmin) const;
    // Is p inside the solid? Parity of the surface crossings of a ray (another direction is
    // tried if one passes through an edge or vertex); undefined for p on the surface.
    bool inside(const double p[3]) const;

    bool segment_hit_brute(const double p0[3], const double p1[3], double* s, double hit[3]) const;
    bool ray_hit_brute(const double p[3], const double d[3], double tmin) const;
    bool inside_brute(const double p[3]) const;

    const CollisionMesh& collision_mesh() const { return *this; }
    double rmax() const { return rmax_; }
    double volume() const { return volume_; }
    int nv() const { return nv_; }
    int nf() const { return nf_; }
    size_t ncells() const { return (size_t)n_[0] * n_[1] * n_[2]; }
    size_t index_bytes() const { return cell_start_.size() * 4 + cell_tri_.size() * 4; }

private:
    template <class Fn> void walk(const double p[3], const double d[3], double ta, double tb, Fn&& f) const;
    int parity(const double p[3], const double d[3], bool brute) const;
    int nv_ = 0, nf_ = 0;
    double rmax_ = 0., volume_ = 0.;
    std::vector<double> V_;
    std::vector<int> F_;
    int n_[3] = {1, 1, 1};
    double lo_[3] = {0., 0., 0.}, cs_[3] = {1., 1., 1.};         // grid origin and cell size per axis
    std::vector<unsigned> cell_start_, cell_tri_;                 // CSR: facets of cell c
};

// ─────────────────────────────────────────────────────────────────────────────
class Polyhedron {
public:
    Polyhedron() {}
    // V: nv x 3 (km), F: nf x 3 vertex indices (0-based, counter-clockwise seen from
    // outside), GM: km^3/s^2.  Checks the mesh is closed and consistently oriented.
    Polyhedron(const std::vector<double>& V, const std::vector<int>& F, double GM);

    // Gravity at field point p (body frame, km): potential U (positive convention,
    // U -> GM/r far away; acceleration = grad U), acceleration a (km/s^2), and the
    // sum of the facets' signed solid angles (4 pi inside, 0 outside, 2 pi on a face).
    void field(const double p[3], double* U, double a[3], double* omega) const;
    // field() by the original scalar loops (libm log / atan2) and by the vectorised ones (structure-of-arrays,
    // inlined log / atan2 good to ~1 ulp); they differ by rounding only (~1e-15 relative). set_fast chooses
    // which field() uses (default: the original).
    void field_ref(const double p[3], double* U, double a[3], double* omega) const;
    void field_fast(const double p[3], double* U, double a[3], double* omega) const;
    void set_fast(bool on) { fast_ = on; }
    bool fast() const { return fast_; }
    // Intersection queries, through the facets' CollisionMesh (see there); inside() is the
    // exact ray-parity test (the solid-angle sum of field() is the same answer, but costs O(nf)).
    bool inside(const double p[3]) const { return cm_.inside(p); }
    bool segment_hit(const double p0[3], const double p1[3], double* s, double hit[3]) const { return cm_.segment_hit(p0, p1, s, hit); }
    bool ray_hit(const double p[3], const double d[3], double tmin) const { return cm_.ray_hit(p, d, tmin); }
    const CollisionMesh& collision_mesh() const { return cm_; }
    const std::vector<double>& vertices() const { return V_; }
    const std::vector<int>& facets() const { return F_; }

    double GM() const { return GM_; }
    double volume() const { return volume_; }
    double rmax() const { return rmax_; }
    int nv() const { return nv_; }
    int nf() const { return nf_; }
    int ne() const { return ne_; }

private:
    int nv_ = 0, nf_ = 0, ne_ = 0;
    double GM_ = 0., volume_ = 0., Gsig_ = 0., rmax_ = 0.;
    std::vector<double> V_;      // nv*3
    std::vector<int>    F_;      // nf*3
    std::vector<double> Fd_;     // nf*6 facet dyads n n^T (xx,yy,zz,xy,xz,yz)
    std::vector<int>    E_;      // ne*2 edge vertex indices
    std::vector<double> Ed_;     // ne*6 edge dyads n_A n_A^e^T + n_B n_B^e^T (symmetric part)
    std::vector<double> Ee_;     // ne edge lengths
    CollisionMesh cm_;           // the facets, indexed
    bool fast_ = false;
    std::vector<double> fc_, ec_;        // field_fast's structure-of-arrays copies of the facets / edges (see build_soa)
    void build_soa();
};

// ─────────────────────────────────────────────────────────────────────────────
// Exterior spherical-harmonic gravity: U = GM/R sum_{n<=N, m<=n} (R/r)^(n+1) P_nm(sin lat) (C_nm cos m lon + S_nm sin m lon)
// outside the sphere enclosing the body; used to replace a polyhedron's exact field far from it.
// Coefficients are given fully normalised (4 pi geodesy convention, the default for the factories) or unnormalised
// (Montenbruck & Gill 2000 sec. 3.2; they overflow beyond degree ~100). The evaluation always runs on the
// normalised, scaled recursion (no overflow to degree several hundred) with the gradient folded into precomputed
// coefficients: per evaluation two recursions and eight dot products, ~N^2/2 terms each. The field is singular at r = 0.
class SphHarm {
public:
    SphHarm() {}
    // C, S: (N+1)(N+2)/2 each, index n(n+1)/2 + m.
    SphHarm(int N, double R, double GM, const std::vector<double>& C, const std::vector<double>& S, bool normalized = false);
    // Normalised coefficients of the uniform-density polyhedron (V nv*3, F nf*3, outward ccw) about the origin, from its volume
    // integrals (divergence theorem + Gauss quadrature on every facet; exact to the quadrature order). order <= 0: chosen
    // per facet from its size (see the .cpp); order > 0: that many Gauss points per direction on every facet.
    static SphHarm from_mesh(const double* V, const int* F, size_t nf, int N, double R, double GM, int order = 0, int threads = 0);
    void field(const double p[3], double* U, double a[3]) const;
    // the normalised, scaled basis V_nm, W_nm (n <= N) at p: out[k], out[ncoef + k]
    static void basis(int N, double R, const double p[3], double* out);
    static int ncoef(int N) { return (N + 1) * (N + 2) / 2; }
    static double norm(int n, int m);                 // the normalisation factor of P_nm
    int degree() const { return N_; }
    double R() const { return R_; }
    double GM() const { return GM_; }
    const std::vector<double>& Cn() const { return Cn_; }      // normalised
    const std::vector<double>& Sn() const { return Sn_; }
    std::vector<double> C() const;                             // unnormalised (may overflow at high degree)
    std::vector<double> S() const;
    // Replace the normalised coefficients (same degree and reference radius) and, if GM >= 0, the GM, in place: re-folds the
    // acceleration coefficients (O(N^2), no allocation of the evaluator's state). Not thread-safe against a running flight.
    void set_coefficients(const std::vector<double>& Cn, const std::vector<double>& Sn, double GM = -1.);
private:
    void prepare();
    int N_ = 0;
    double R_ = 1., GM_ = 0.;
    std::vector<double> Cn_, Sn_;
    std::vector<double> a_, b_;                                    // recursion coefficients, n <= N+1
    std::vector<double> ax_, bx_, ay_, by_, az_, bz_;              // acceleration = GM/R^2 sum (ax V + bx W), V, W normalised
};

// ─────────────────────────────────────────────────────────────────────────────
// A polyhedron's gravity tabulated in its body frame on a dense uniform Cartesian grid, for
// constant-time evaluation inside the box [-hx, hx] x [-hy, hy] x [-hz, hz] (nodes at integer multiples of
// h on every axis, one at the origin). Each node holds U and grad U (one polyhedron evaluation); the mixed derivatives
// d2U/dxdy.., d3U/dxdydz are central differences of the tabulated gradients (no further evaluations).
// The cell interpolant is the tricubic Hermite polynomial of that data: U is C1, the acceleration (its
// exact gradient, so conservative) is continuous across cells. With mixed = false they are taken as 0
// (32 numbers per cell; continuous too, but only first-order accurate: for comparison).
// Nodes inside the body are not evaluated, and every cell with a node inside (plus `margin` more
// layers of cells) is unused: queries there are not answered (the force model falls back to the
// polyhedron). Mixed derivatives next to unused nodes are one-sided differences of the available
// neighbours (a node without a usable stencil makes its cells unused too).
class GravityTable {
public:
    GravityTable() {}
    // n[3] (odd) nodes per axis, spacing h, dat: n0 n1 n2 x 4 (U, ax, ay, az; NaN = not tabulated), x slowest.
    GravityTable(const int n[3], double h, double GM, std::vector<double> dat, bool mixed = true, int margin = 0);
    // half[3]: the box's half-widths (km) in the body frame, rounded up to whole cells.
    static GravityTable build(const Polyhedron& P, double h, const double half[3], int threads, bool mixed = true, int margin = 0);
    bool in_box(const double p[3]) const;
    // U (may be null) and a at p (body frame, km); false if p is outside the box or in an unused cell.
    bool field(const double p[3], double* U, double a[3]) const;
    int n(int m) const { return n_[m]; }
    double h() const { return h_; }
    double half(int m) const { return 0.5 * (n_[m] - 1) * h_; }
    double GM() const { return GM_; }
    bool mixed() const { return mixed_; }
    int margin() const { return margin_; }
    size_t n_tab() const;        // nodes evaluated (outside the body)
    size_t n_valid() const;      // nodes whose cells are usable
    size_t nodes() const { return (size_t)n_[0] * n_[1] * n_[2]; }
    size_t bytes() const { return d_.size() * sizeof(double); }
    std::vector<double> data4() const;       // the n0 n1 n2 x 4 node data
private:
    int n_[3] = {0, 0, 0};
    double h_ = 0., GM_ = 0.;
    bool mixed_ = true;
    int margin_ = 0;
    std::vector<double> d_;                  // nodes x 8: U ax ay az fxy fxz fyz fxyz
};

// ─────────────────────────────────────────────────────────────────────────────
class HermiteTable {
public:
    HermiteTable() {}
    // t: n strictly increasing; pos, vel: n*3.  q (n*4, scalar first, body->N) and
    // w (n*3, body frame) may be empty (no attitude).
    HermiteTable(const std::vector<double>& t, const std::vector<double>& pos,
                 const std::vector<double>& vel, const std::vector<double>& q,
                 const std::vector<double>& w);
    // Position/velocity at time t; R (row-major 3x3, body->N) if attitude present.
    void eval(double t, double pos[3], double vel[3], double* R) const;
    double t0() const { return t_.front(); }
    double t1() const { return t_.back(); }
    bool has_attitude() const { return !q_.empty(); }
    size_t n() const { return t_.size(); }
private:
    size_t locate(double t) const;
    std::vector<double> t_, p_, v_, q_, qd_;
    bool uniform_ = false;
    double dt_ = 0.;
};

// ─────────────────────────────────────────────────────────────────────────────
struct ForceConfig {
    bool primary = true;
    bool secondary = true;
    bool sun_tide = true;
    bool srp = true;
    bool eclipse = true;
    double GM_sun = 1.32712440041e11;   // km^3/s^2
    double P_srp_1au = 4.5398e-6;       // N/m^2 (1361 W/m^2 / c)
    double au_km = 149597870.7;
};

class ForceModel {
public:
    ForceModel(const Polyhedron* A, const Polyhedron* B,
               const HermiteTable* binA, const HermiteTable* binB,
               const HermiteTable* sun, ForceConfig cfg)
        : A_(A), B_(B), binA_(binA), binB_(binB), sun_(sun), cfg_(cfg) { reset_counts(); }
    // Acceleration of a particle at (t, r) with C_r A/m = cram (m^2/kg).  Also returns the
    // solid angle sums inside A and B (to flag a point inside a body) and the shadow flag.
    void accel(double t, const double r[3], double cram, double a[3],
               double* omegaA, double* omegaB, int* shadow) const;
    // Impacts, launches, the starts-inside check and eclipses use body k's collision mesh: the
    // one set here, else the gravity polyhedron's own facets (nullptr resets). Gravity is
    // the polyhedron's (or a table's, or with set_sh a pure SH field), so a particle may be inside one mesh and outside the other.
    void set_collision(int k, const CollisionMesh* m) { C_[k] = m; }
    bool has_collision(int k) const { return C_[k] != nullptr; }
    // Body k's gravity from a GravityTable wherever the point is in a usable cell of its box, else what it
    // is without (the exact polyhedron, or the exterior expansion). There is then no solid-angle sum, so
    // the inside test is the collision mesh's (the polyhedron's own facets unless set_collision).
    void set_table(int k, const GravityTable* t) { T_[k] = t; }
    void use_tables(bool on) { tables_on_ = on; }
    // gravity evaluations of the bodies with a table: answered by it, fallen back inside the box (unused
    // cells next to the surface), fallen back outside the box
    void counts(long c[3]) const { c[0] = cn_[0]; c[1] = cn_[1]; c[2] = cn_[2]; }
    // evaluations of the exterior switch (both bodies): [0] polyhedron only, [1] expansion only, [2] blend (both)
    void ext_counts(long c[3]) const { c[0] = ec_[0]; c[1] = ec_[1]; c[2] = ec_[2]; }
    void reset_counts() { cn_[0] = cn_[1] = cn_[2] = 0; ec_[0] = ec_[1] = ec_[2] = 0; }      // false: the exact polyhedron (for checking)
    bool mesh_inside(int k) const { return C_[k] != nullptr || sh_[k] != nullptr || (tables_on_ && T_[k] != nullptr); }
    const CollisionMesh* collision(int k) const { return C_[k] ? C_[k] : (body(k) ? &body(k)->collision_mesh() : nullptr); }   // may be null (SH body without a mesh)
    // Is the inertial point r inside body k at t (its collision mesh; om = the gravity
    // polyhedron's solid-angle sum there, used when no separate collision mesh is set)?
    bool inside(int k, double t, const double r[3], double om) const;
    // Pose of body k (0 = primary, 1 = secondary) at t.
    void pose(int k, double t, double pos[3], double vel[3], double R[9]) const;
    const Polyhedron* body(int k) const { return k == 0 ? A_ : B_; }
    // Body k's gravity: the polyhedron inside r_in (km, body-centred), the exterior expansion
    // outside r_out, and a C2 blend (smootherstep in r) of the two in between, so the
    // integrator sees no discontinuity. Collisions, eclipses and the inside test always use
    // the mesh (the collision mesh). sh = nullptr: exact polyhedron everywhere.
    void set_exterior(int k, const SphHarm* sh, double r_in, double r_out) {
        ext_[k] = sh; rin_[k] = r_in; rout_[k] = std::max(r_out, r_in);
    }
    // Body k's gravity is this spherical-harmonic field at ALL radii (no polyhedron, no Brillouin switch); the body then
    // needs no gravity polyhedron (pass nullptr to the constructor) and impacts / launches use its collision mesh
    // (set_collision), or none if it has none (a point mass that cannot be hit). nullptr: back to the polyhedron.
    // The SphHarm is held by pointer: SphHarm::set_coefficients changes the field between flights.
    // The field is singular at the body's centre (NaN at the origin); a particle reaching it ends FAILED.
    void set_sh(int k, const SphHarm* sh) { sh_[k] = sh; }
    bool has_sh(int k) const { return sh_[k] != nullptr; }
    bool has(int k) const { return sh_[k] != nullptr || body(k) != nullptr; }
    bool enabled(int k) const { return k == 0 ? cfg_.primary : cfg_.secondary; }
    const ForceConfig& cfg() const { return cfg_; }
    double tmin() const;
    double tmax() const;
private:
    const Polyhedron *A_, *B_;
    const HermiteTable *binA_, *binB_, *sun_;
    ForceConfig cfg_;
    const CollisionMesh* C_[2] = {nullptr, nullptr};
    const SphHarm* ext_[2] = {nullptr, nullptr};
    const SphHarm* sh_[2] = {nullptr, nullptr};
    const GravityTable* T_[2] = {nullptr, nullptr};
    bool tables_on_ = true;
    mutable std::atomic<long> cn_[3];
    mutable std::atomic<long> ec_[3];
    void inner(int k, const double pb[3], double ab[3], double* om) const;
    double rin_[2] = {0., 0.}, rout_[2] = {0., 0.};
};

// ─────────────────────────────────────────────────────────────────────────────
struct IntegConfig {
    double rtol = 1e-12;
    double atol_pos = 1e-10;     // km
    double atol_vel = 1e-13;     // km/s
    double hmax = 1800.;         // s
    double hmin = 1e-6;          // s
    double herm_tol = 2e-6;      // km: cubic-vs-quintic Hermite midpoint difference allowed
    double r_escape = 50.;       // km from the barycentre
    double sub_dt = 20.;         // s: sub-chord length for the collision sweep
    long   max_steps = 5000000;
    int    threads = 0;          // 0: OpenMP default
    int    method = 0;           // 0: Prince-Dormand RK8(7)13M, 1: Dormand-Prince RK5(4)7M
    bool   safe_step = false;    // step control: also predict the Hermite test's limit, no growth right after a rejection
};

enum Fate : int { ALIVE = 0, IMPACT_PRIMARY = 1, IMPACT_SECONDARY = 2, ESCAPE = 3, FAILED = 4 };

struct ParticleOut {
    int fate = ALIVE;
    double fate_t = 0.;
    double site[3] = {0., 0., 0.};
    // backward end of a span integration (integrate_particles_span): ALIVE (reached the
    // span's start), IMPACT_* (= launched from that body going forward in time), ESCAPE
    // (= came in from beyond r_escape), FAILED
    int origin = ALIVE;
    double origin_t = 0.;
    double origin_site[3] = {0., 0., 0.};
    long n_steps = 0, n_reject = 0, n_eval = 0;
    long n_reject_herm = 0;      // of n_reject, those by the Hermite (herm_tol) test
    double cpu_s = 0.;
    std::vector<double> t;     // samples
    std::vector<double> y;     // samples * 6
};

// Integrate particle k from (t0[k], y0[k]) to t1[k] (forward, or backward if t1 < t0).
std::vector<ParticleOut> integrate_particles(const ForceModel& fm,
        const std::vector<double>& t0, const std::vector<double>& y0,
        const std::vector<double>& t1, const std::vector<double>& cram,
        const IntegConfig& ic);

// Integrate particle k from its state at t0[k] backward to tstart[k] and forward to tend[k];
// the samples are one increasing time series; origin* describe the backward end, fate* the forward one.
std::vector<ParticleOut> integrate_particles_span(const ForceModel& fm,
        const std::vector<double>& t0, const std::vector<double>& y0,
        const std::vector<double>& tstart, const std::vector<double>& tend,
        const std::vector<double>& cram, const IntegConfig& ic);

}  // namespace f2bp
