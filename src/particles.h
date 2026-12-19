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
//   ForceModel        polyhedron gravity of the primary and secondary at their
//                     interpolated poses + solar tide + SRP cannonball with eclipses;
//                     optionally a separate (finer) CollisionMesh per body for impacts.
//   integrate_particles  Prince-Dormand RK8(7)13M per particle, OpenMP over particles,
//                     with impact / escape detection and dense-enough output.

#include <vector>
#include <string>
#include <cstdint>
#include <algorithm>

namespace f2bp {

// ─────────────────────────────────────────────────────────────────────────────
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
    // Intersection queries, through the facets' CollisionMesh (see there); inside() is the
    // exact ray-parity test (the solid-angle sum of field() is the same answer, but costs O(nf)).
    bool inside(const double p[3]) const { return cm_.inside(p); }
    bool segment_hit(const double p0[3], const double p1[3], double* s, double hit[3]) const { return cm_.segment_hit(p0, p1, s, hit); }
    bool ray_hit(const double p[3], const double d[3], double tmin) const { return cm_.ray_hit(p, d, tmin); }
    const CollisionMesh& collision_mesh() const { return cm_; }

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
};

// ─────────────────────────────────────────────────────────────────────────────
// Exterior spherical-harmonic gravity (unnormalised coefficients, Montenbruck & Gill
// 2000, sec. 3.2): U = GM/R sum_{n<=N, m<=n} (C_nm V_nm + S_nm W_nm), valid outside the
// sphere enclosing the body.  Used to replace a polyhedron's exact field far from it
// (the coefficients are fitted to that polyhedron, see particles.fit_exterior).
class SphHarm {
public:
    SphHarm() {}
    // C, S: (N+1)(N+2)/2 each, index n(n+1)/2 + m.
    SphHarm(int N, double R, double GM, const std::vector<double>& C, const std::vector<double>& S);
    void field(const double p[3], double* U, double a[3]) const;
    // the basis V_nm, W_nm (n <= N) at p, for fitting: out[k], out[ncoef + k]
    static void basis(int N, double R, const double p[3], double* out);
    static int ncoef(int N) { return (N + 1) * (N + 2) / 2; }
    int degree() const { return N_; }
    double R() const { return R_; }
    double GM() const { return GM_; }
    const std::vector<double>& C() const { return C_; }
    const std::vector<double>& S() const { return S_; }
private:
    int N_ = 0;
    double R_ = 1., GM_ = 0.;
    std::vector<double> C_, S_;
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
        : A_(A), B_(B), binA_(binA), binB_(binB), sun_(sun), cfg_(cfg) {}
    // Acceleration of a particle at (t, r) with C_r A/m = cram (m^2/kg).  Also returns the
    // solid angle sums inside A and B (to flag a point inside a body) and the shadow flag.
    void accel(double t, const double r[3], double cram, double a[3],
               double* omegaA, double* omegaB, int* shadow) const;
    // Impacts, launches, the starts-inside check and eclipses use body k's collision mesh: the
    // one set here, else the gravity polyhedron's own facets (nullptr resets). Gravity is
    // always the polyhedron's, so a particle may be inside one mesh and outside the other.
    void set_collision(int k, const CollisionMesh* m) { C_[k] = m; }
    bool has_collision(int k) const { return C_[k] != nullptr; }
    const CollisionMesh* collision(int k) const { return C_[k] ? C_[k] : (body(k) ? &body(k)->collision_mesh() : nullptr); }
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
