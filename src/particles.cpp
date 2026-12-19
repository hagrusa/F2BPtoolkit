// particles.cpp — test particles in a stored F2BP binary trajectory (see particles.h).
#include "particles.h"
#include <cmath>
#include <map>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <unordered_set>
#include <cstring>
#include <cstdint>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace f2bp {

static inline double dot3(const double* a, const double* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
static inline void cross3(const double* a, const double* b, double* c) {
    c[0] = a[1]*b[2] - a[2]*b[1]; c[1] = a[2]*b[0] - a[0]*b[2]; c[2] = a[0]*b[1] - a[1]*b[0];
}
static inline double norm3(const double* a) { return std::sqrt(dot3(a, a)); }
// y = R x, R row-major
static inline void matvec(const double* R, const double* x, double* y) {
    y[0] = R[0]*x[0] + R[1]*x[1] + R[2]*x[2];
    y[1] = R[3]*x[0] + R[4]*x[1] + R[5]*x[2];
    y[2] = R[6]*x[0] + R[7]*x[1] + R[8]*x[2];
}
// y = R^T x
static inline void matTvec(const double* R, const double* x, double* y) {
    y[0] = R[0]*x[0] + R[3]*x[1] + R[6]*x[2];
    y[1] = R[1]*x[0] + R[4]*x[1] + R[7]*x[2];
    y[2] = R[2]*x[0] + R[5]*x[1] + R[8]*x[2];
}
// symmetric dyad (xx,yy,zz,xy,xz,yz) times vector
static inline void symvec(const double* S, const double* x, double* y) {
    y[0] = S[0]*x[0] + S[3]*x[1] + S[4]*x[2];
    y[1] = S[3]*x[0] + S[1]*x[1] + S[5]*x[2];
    y[2] = S[4]*x[0] + S[5]*x[1] + S[2]*x[2];
}

// ─────────────────────────────────────────────────────────────────────────────
// CollisionMesh
// ─────────────────────────────────────────────────────────────────────────────

// Moller-Trumbore; returns the ray parameter t (in units of |d|) or -1.
static inline double tri_hit(const double* o, const double* d, const double* v0, const double* v1, const double* v2) {
    double e1[3] = {v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2]};
    double e2[3] = {v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2]};
    double pv[3]; cross3(d, e2, pv);
    double det = dot3(e1, pv);
    if (std::fabs(det) < 1e-300) return -1.;
    double inv = 1. / det;
    double tv[3] = {o[0]-v0[0], o[1]-v0[1], o[2]-v0[2]};
    double u = dot3(tv, pv) * inv;
    if (u < 0. || u > 1.) return -1.;
    double qv[3]; cross3(tv, e1, qv);
    double v = dot3(d, qv) * inv;
    if (v < 0. || u + v > 1.) return -1.;
    return dot3(e2, qv) * inv;
}

// Moller-Trumbore for the parity test: also the smallest barycentric coordinate (negative: miss).
static inline bool tri_cross(const double* o, const double* d, const double* v0, const double* v1, const double* v2,
                             double* t, double* bmin) {
    double e1[3] = {v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2]};
    double e2[3] = {v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2]};
    double pv[3]; cross3(d, e2, pv);
    double det = dot3(e1, pv);
    if (std::fabs(det) < 1e-300) return false;
    double inv = 1. / det;
    double tv[3] = {o[0]-v0[0], o[1]-v0[1], o[2]-v0[2]};
    double u = dot3(tv, pv) * inv;
    double qv[3]; cross3(tv, e1, qv);
    double v = dot3(d, qv) * inv;
    *bmin = std::min(std::min(u, v), 1. - u - v);
    *t = dot3(e2, qv) * inv;
    return true;
}

CollisionMesh::CollisionMesh(const std::vector<double>& V, const std::vector<int>& F, bool check)
    : V_(V), F_(F) {
    if (V.size() % 3 || F.size() % 3) throw std::invalid_argument("CollisionMesh: V and F must be n x 3");
    nv_ = (int)(V.size() / 3);
    nf_ = (int)(F.size() / 3);
    if (nv_ == 0 || nf_ == 0) throw std::invalid_argument("CollisionMesh: empty mesh");
    for (int i : F) if (i < 0 || i >= nv_) throw std::invalid_argument("CollisionMesh: facet index out of range");
    double hi[3];
    for (int k = 0; k < 3; k++) lo_[k] = hi[k] = V_[k];
    for (int i = 0; i < nv_; i++) {
        const double* p = &V_[3*i];
        rmax_ = std::max(rmax_, norm3(p));
        for (int k = 0; k < 3; k++) { lo_[k] = std::min(lo_[k], p[k]); hi[k] = std::max(hi[k], p[k]); }
    }
    double vol6 = 0.;
    for (int f = 0; f < nf_; f++) {
        const double *p1 = &V_[3*F_[3*f]], *p2 = &V_[3*F_[3*f+1]], *p3 = &V_[3*F_[3*f+2]];
        double c[3]; cross3(p2, p3, c);
        vol6 += dot3(p1, c);
    }
    volume_ = vol6 / 6.;
    if (check) {
        // closed and consistently oriented: the directed edges (i->j) and their reverses are the same set, each once
        std::vector<unsigned long long> fw(3 * (size_t)nf_), bw(3 * (size_t)nf_);
        for (int f = 0; f < nf_; f++) for (int k = 0; k < 3; k++) {
            unsigned long long i = F_[3*f+k], j = F_[3*f+(k+1)%3];
            fw[3*(size_t)f+k] = i * nv_ + j; bw[3*(size_t)f+k] = j * nv_ + i;
        }
        std::sort(fw.begin(), fw.end()); std::sort(bw.begin(), bw.end());
        if (fw != bw || std::adjacent_find(fw.begin(), fw.end()) != fw.end())
            throw std::invalid_argument("CollisionMesh: mesh is not closed and consistently oriented (each edge must be used once in each direction)");
        if (!(volume_ > 0.)) throw std::invalid_argument("CollisionMesh: non-positive volume (facets must be counter-clockwise seen from outside)");
    }
    // grid: ~4 cells per facet (at most 2^25), cubic cells, each axis at least one cell
    double ext[3], emax = 0.;
    for (int k = 0; k < 3; k++) { ext[k] = hi[k] - lo_[k]; emax = std::max(emax, ext[k]); }
    if (!(emax > 0.)) throw std::invalid_argument("CollisionMesh: zero-size mesh");
    double target = std::min(4. * nf_, 33554432.), vbox = 1.;
    for (int k = 0; k < 3; k++) vbox *= std::max(ext[k], 1e-3 * emax);
    double cell = std::cbrt(vbox / std::max(target, 8.));
    for (int k = 0; k < 3; k++) {
        n_[k] = std::max(1, std::min(2048, (int)std::ceil(ext[k] / cell)));
        cs_[k] = std::max(ext[k], 1e-3 * emax) / n_[k];
        if (ext[k] < 1e-3 * emax) lo_[k] -= 0.5 * (1e-3 * emax - ext[k]);
    }
    size_t nc = ncells();
    cell_start_.assign(nc + 1, 0);
    auto range = [&](int f, int* i0, int* i1) {                  // cells the facet's bounding box touches
        const double* p[3] = {&V_[3*F_[3*f]], &V_[3*F_[3*f+1]], &V_[3*F_[3*f+2]]};
        for (int k = 0; k < 3; k++) {
            double a = std::min(p[0][k], std::min(p[1][k], p[2][k])) - 1e-6 * cs_[k];
            double b = std::max(p[0][k], std::max(p[1][k], p[2][k])) + 1e-6 * cs_[k];
            i0[k] = std::max(0, std::min(n_[k] - 1, (int)std::floor((a - lo_[k]) / cs_[k])));
            i1[k] = std::max(0, std::min(n_[k] - 1, (int)std::floor((b - lo_[k]) / cs_[k])));
        }
    };
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            for (size_t c = 0; c < nc; c++) cell_start_[c+1] += cell_start_[c];
            cell_tri_.resize(cell_start_[nc]);
        }
        std::vector<unsigned> pos;
        if (pass == 1) pos.assign(cell_start_.begin(), cell_start_.end() - 1);
        for (int f = 0; f < nf_; f++) {
            int i0[3], i1[3]; range(f, i0, i1);
            for (int z = i0[2]; z <= i1[2]; z++) for (int y = i0[1]; y <= i1[1]; y++) for (int x = i0[0]; x <= i1[0]; x++) {
                size_t c = ((size_t)z * n_[1] + y) * n_[0] + x;
                if (pass == 0) cell_start_[c+1]++; else cell_tri_[pos[c]++] = (unsigned)f;
            }
        }
    }
}

// Calls f(cell, t_exit) for the grid cells along p + t d, t in [ta, tb], in order, until f returns true.
// The facets are binned with a margin, so the cells visited cover the line even with round-off.
template <class Fn>
void CollisionMesh::walk(const double p[3], const double d[3], double ta, double tb, Fn&& f) const {
    for (int k = 0; k < 3; k++) {
        double a = lo_[k], b = lo_[k] + n_[k] * cs_[k];
        if (d[k] == 0.) { if (p[k] < a || p[k] > b) return; continue; }
        double t1 = (a - p[k]) / d[k], t2 = (b - p[k]) / d[k];
        if (t1 > t2) std::swap(t1, t2);
        ta = std::max(ta, t1); tb = std::min(tb, t2);
    }
    if (!(ta <= tb)) return;
    int i[3], step[3];
    double tmax[3], tdel[3];
    for (int k = 0; k < 3; k++) {
        double x = p[k] + ta * d[k];
        i[k] = std::max(0, std::min(n_[k] - 1, (int)std::floor((x - lo_[k]) / cs_[k])));
        if (d[k] > 0.)      { step[k] = 1;  tmax[k] = (lo_[k] + (i[k] + 1) * cs_[k] - p[k]) / d[k]; tdel[k] = cs_[k] / d[k]; }
        else if (d[k] < 0.) { step[k] = -1; tmax[k] = (lo_[k] + i[k] * cs_[k] - p[k]) / d[k];       tdel[k] = -cs_[k] / d[k]; }
        else                { step[k] = 0;  tmax[k] = tdel[k] = std::numeric_limits<double>::infinity(); }
    }
    for (;;) {
        int ax = tmax[0] < tmax[1] ? (tmax[0] < tmax[2] ? 0 : 2) : (tmax[1] < tmax[2] ? 1 : 2);
        double tex = tmax[ax];
        if (f(((size_t)i[2] * n_[1] + i[1]) * n_[0] + i[0], tex)) return;
        if (tex >= tb) return;
        i[ax] += step[ax];
        if (i[ax] < 0 || i[ax] >= n_[ax]) return;
        tmax[ax] += tdel[ax];
    }
}

bool CollisionMesh::segment_hit(const double p0[3], const double p1[3], double* s, double hit[3]) const {
    double d[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
    double best = 2.;
    walk(p0, d, 0., 1., [&](size_t c, double tex) {
        for (unsigned j = cell_start_[c]; j < cell_start_[c+1]; j++) {
            const int* f = &F_[3*(size_t)cell_tri_[j]];
            double t = tri_hit(p0, d, &V_[3*f[0]], &V_[3*f[1]], &V_[3*f[2]]);
            if (t >= 0. && t <= 1. && t < best) best = t;
        }
        return best <= tex;       // a hit inside this cell cannot be beaten by the cells ahead
    });
    if (best > 1.) return false;
    if (s) *s = best;
    if (hit) for (int k = 0; k < 3; k++) hit[k] = p0[k] + best * d[k];
    return true;
}

bool CollisionMesh::ray_hit(const double p[3], const double d[3], double tmin) const {
    if (tmin < 0.) return ray_hit_brute(p, d, tmin);
    bool found = false;
    walk(p, d, 0., std::numeric_limits<double>::infinity(), [&](size_t c, double) {
        for (unsigned j = cell_start_[c]; j < cell_start_[c+1] && !found; j++) {
            const int* f = &F_[3*(size_t)cell_tri_[j]];
            if (tri_hit(p, d, &V_[3*f[0]], &V_[3*f[1]], &V_[3*f[2]]) > tmin) found = true;
        }
        return found;
    });
    return found;
}

// Crossings of the surface by the ray p + t d, t > 0: the parity (1 inside), or -1 if a facet
// is hit within round-off of an edge or vertex, or the point lies on the surface.
int CollisionMesh::parity(const double p[3], const double d[3], bool brute) const {
    static thread_local std::vector<unsigned> ids;
    ids.clear();
    bool amb = false;
    const double eps_t = 1e-12 * rmax_;
    auto test = [&](unsigned f) {
        const int* v = &F_[3*(size_t)f];
        double t, b;
        if (!tri_cross(p, d, &V_[3*v[0]], &V_[3*v[1]], &V_[3*v[2]], &t, &b)) return;
        if (b < -1e-9 || t < -eps_t) return;
        if (b <= 1e-9 || t <= eps_t) { amb = true; return; }
        ids.push_back(f);
    };
    if (brute) for (int f = 0; f < nf_; f++) test((unsigned)f);
    else walk(p, d, 0., std::numeric_limits<double>::infinity(), [&](size_t c, double) {
        for (unsigned j = cell_start_[c]; j < cell_start_[c+1]; j++) test(cell_tri_[j]);
        return false;
    });
    if (amb) return -1;
    std::sort(ids.begin(), ids.end());                 // a facet spanning cells is met once per cell
    return (int)(std::unique(ids.begin(), ids.end()) - ids.begin()) & 1;
}

static const double PARITY_DIRS[4][3] = {{0.371390676, 0.557086015, 0.742781353}, {-0.532198, 0.231247, 0.815403},
                                         {0.668403, -0.713581, 0.208215}, {-0.296149, -0.388602, -0.872581}};

bool CollisionMesh::inside(const double p[3]) const {
    int r = 0;
    for (int k = 0; k < 4; k++) {
        double d[3]; double n = norm3(PARITY_DIRS[k]);
        for (int i = 0; i < 3; i++) d[i] = PARITY_DIRS[k][i] / n;
        r = parity(p, d, false);
        if (r >= 0) break;
    }
    return r == 1;
}

bool CollisionMesh::inside_brute(const double p[3]) const {
    int r = 0;
    for (int k = 0; k < 4; k++) {
        double d[3]; double n = norm3(PARITY_DIRS[k]);
        for (int i = 0; i < 3; i++) d[i] = PARITY_DIRS[k][i] / n;
        r = parity(p, d, true);
        if (r >= 0) break;
    }
    return r == 1;
}

bool CollisionMesh::segment_hit_brute(const double p0[3], const double p1[3], double* s, double hit[3]) const {
    double d[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
    // bounding sphere: closest point of the segment to the origin
    double dd = dot3(d, d);
    double tc = dd > 0. ? std::min(1., std::max(0., -dot3(p0, d) / dd)) : 0.;
    double c[3] = {p0[0]+tc*d[0], p0[1]+tc*d[1], p0[2]+tc*d[2]};
    if (norm3(c) > rmax_ * (1. + 1e-9)) return false;
    double best = 2.;
    for (int f = 0; f < nf_; f++) {
        double t = tri_hit(p0, d, &V_[3*F_[3*f]], &V_[3*F_[3*f+1]], &V_[3*F_[3*f+2]]);
        if (t >= 0. && t <= 1. && t < best) best = t;
    }
    if (best > 1.) return false;
    if (s) *s = best;
    if (hit) for (int k = 0; k < 3; k++) hit[k] = p0[k] + best * d[k];
    return true;
}

bool CollisionMesh::ray_hit_brute(const double p[3], const double d[3], double tmin) const {
    double tc = -dot3(p, d);
    double pp = dot3(p, p);
    double r2 = rmax_ * rmax_ * (1. + 1e-9);
    if (pp > r2) {
        if (tc <= 0.) return false;                 // body behind the ray origin
        if (pp - tc * tc > r2) return false;        // ray misses the bounding sphere
    }
    for (int f = 0; f < nf_; f++) {
        double t = tri_hit(p, d, &V_[3*F_[3*f]], &V_[3*F_[3*f+1]], &V_[3*F_[3*f+2]]);
        if (t > tmin) return true;
    }
    return false;
}


// ─────────────────────────────────────────────────────────────────────────────
// Polyhedron
// ─────────────────────────────────────────────────────────────────────────────

Polyhedron::Polyhedron(const std::vector<double>& V, const std::vector<int>& F, double GM)
    : V_(V), F_(F) {
    if (V.size() % 3 || F.size() % 3) throw std::invalid_argument("Polyhedron: V and F must be n x 3");
    nv_ = (int)(V.size() / 3);
    nf_ = (int)(F.size() / 3);
    GM_ = GM;
    for (int i : F) if (i < 0 || i >= nv_) throw std::invalid_argument("Polyhedron: facet index out of range");

    // facet normals and signed volume
    std::vector<double> nrm(3 * nf_);
    double vol6 = 0.;
    for (int f = 0; f < nf_; f++) {
        const double* p1 = &V_[3*F_[3*f]];
        const double* p2 = &V_[3*F_[3*f+1]];
        const double* p3 = &V_[3*F_[3*f+2]];
        double e1[3] = {p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]};
        double e2[3] = {p3[0]-p1[0], p3[1]-p1[1], p3[2]-p1[2]};
        double n[3]; cross3(e1, e2, n);
        double nn = norm3(n);
        if (!(nn > 0.)) throw std::invalid_argument("Polyhedron: degenerate facet");
        for (int k = 0; k < 3; k++) nrm[3*f+k] = n[k] / nn;
        double c[3]; cross3(p2, p3, c);
        vol6 += dot3(p1, c);
    }
    volume_ = vol6 / 6.;
    if (!(volume_ > 0.)) throw std::invalid_argument("Polyhedron: non-positive volume (facets must be counter-clockwise seen from outside)");
    Gsig_ = GM_ / volume_;

    Fd_.resize(6 * nf_);
    for (int f = 0; f < nf_; f++) {
        const double* n = &nrm[3*f];
        double* S = &Fd_[6*f];
        S[0] = n[0]*n[0]; S[1] = n[1]*n[1]; S[2] = n[2]*n[2];
        S[3] = n[0]*n[1]; S[4] = n[0]*n[2]; S[5] = n[1]*n[2];
    }

    // edges: each undirected edge must be used exactly twice, in opposite directions
    std::map<long long, int> idx;           // key (min,max) -> edge id
    std::vector<int> first_dir;             // the from-vertex of the first use
    std::vector<int> uses;
    std::vector<double> dy;                 // 9 per edge (full dyad sum)
    for (int f = 0; f < nf_; f++) {
        for (int k = 0; k < 3; k++) {
            int i = F_[3*f+k], j = F_[3*f+(k+1)%3];
            long long key = (long long)std::min(i, j) * nv_ + std::max(i, j);
            auto it = idx.find(key);
            int e;
            if (it == idx.end()) {
                e = (int)E_.size() / 2;
                idx[key] = e;
                E_.push_back(i); E_.push_back(j);
                first_dir.push_back(i);
                uses.push_back(0);
                dy.resize(dy.size() + 9, 0.);
            } else {
                e = it->second;
                if (first_dir[e] == i) throw std::invalid_argument("Polyhedron: inconsistent facet orientation");
            }
            uses[e]++;
            const double* pi = &V_[3*i];
            const double* pj = &V_[3*j];
            double d[3] = {pj[0]-pi[0], pj[1]-pi[1], pj[2]-pi[2]};
            double dl = norm3(d);
            for (int m = 0; m < 3; m++) d[m] /= dl;
            const double* n = &nrm[3*f];
            double ne[3]; cross3(d, n, ne);       // outward edge normal in the facet plane
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) dy[9*e + 3*a + b] += n[a] * ne[b];
        }
    }
    ne_ = (int)E_.size() / 2;
    for (int e = 0; e < ne_; e++) if (uses[e] != 2) throw std::invalid_argument("Polyhedron: mesh is not closed (an edge is not shared by exactly two facets)");
    if (nv_ - ne_ + nf_ != 2) {
        // genus != 0 is allowed physically, but our meshes are spheres topologically; warn by exception text only if Euler fails badly
    }
    Ed_.resize(6 * ne_);
    Ee_.resize(ne_);
    for (int e = 0; e < ne_; e++) {
        const double* D = &dy[9*e];
        double* S = &Ed_[6*e];
        S[0] = D[0]; S[1] = D[4]; S[2] = D[8];
        S[3] = 0.5*(D[1]+D[3]); S[4] = 0.5*(D[2]+D[6]); S[5] = 0.5*(D[5]+D[7]);
        const double* pi = &V_[3*E_[2*e]];
        const double* pj = &V_[3*E_[2*e+1]];
        double d[3] = {pj[0]-pi[0], pj[1]-pi[1], pj[2]-pi[2]};
        Ee_[e] = norm3(d);
    }
    rmax_ = 0.;
    for (int i = 0; i < nv_; i++) rmax_ = std::max(rmax_, norm3(&V_[3*i]));
    cm_ = CollisionMesh(V_, F_, false);
    build_soa();
}

void Polyhedron::field_ref(const double p[3], double* U, double a[3], double* omega) const {
    static thread_local std::vector<double> R;   // r_i = V_i - p, and |r_i|
    R.resize(4 * (size_t)nv_);
    for (int i = 0; i < nv_; i++) {
        double* r = &R[4*i];
        r[0] = V_[3*i] - p[0]; r[1] = V_[3*i+1] - p[1]; r[2] = V_[3*i+2] - p[2];
        r[3] = std::sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    }
    double ue = 0., ae[3] = {0., 0., 0.};
    for (int e = 0; e < ne_; e++) {
        const double* ri = &R[4*E_[2*e]];
        const double* rj = &R[4*E_[2*e+1]];
        double s = ri[3] + rj[3];
        double L = std::log((s + Ee_[e]) / (s - Ee_[e]));
        double v[3]; symvec(&Ed_[6*e], ri, v);
        ue += L * dot3(ri, v);
        ae[0] += L*v[0]; ae[1] += L*v[1]; ae[2] += L*v[2];
    }
    double uf = 0., af[3] = {0., 0., 0.}, om = 0.;
    for (int f = 0; f < nf_; f++) {
        const double* r1 = &R[4*F_[3*f]];
        const double* r2 = &R[4*F_[3*f+1]];
        const double* r3 = &R[4*F_[3*f+2]];
        double c[3]; cross3(r2, r3, c);
        double num = dot3(r1, c);
        double den = r1[3]*r2[3]*r3[3] + r1[3]*dot3(r2, r3) + r2[3]*dot3(r3, r1) + r3[3]*dot3(r1, r2);
        double w = 2. * std::atan2(num, den);
        om += w;
        double v[3]; symvec(&Fd_[6*f], r1, v);
        uf += w * dot3(r1, v);
        af[0] += w*v[0]; af[1] += w*v[1]; af[2] += w*v[2];
    }
    if (U) *U = 0.5 * Gsig_ * (ue - uf);
    if (a) for (int k = 0; k < 3; k++) a[k] = Gsig_ * (-ae[k] + af[k]);
    if (omega) *omega = om;
}

// ---- the vectorised field --------------------------------------------------------------------------
// Same sums as field_ref, but: structure-of-arrays data, the vertex distances computed once per call, blocks of
// facets / edges processed in branch-free elementwise loops (auto-vectorised) with inlined log and atan2
// (below, ~1 ulp, no libm calls), then summed with independent accumulators. Differs from field_ref by rounding
// (~1e-15 relative) only.
namespace {
// log(x) for finite x > 0 (normal): x = 2^k m, m in [sqrt(1/2), sqrt(2)), log m = 2 s Q(s^2), s = (m-1)/(m+1).
// Returns x itself for x = inf (a field point on an edge; as std::log would, positive infinity).
// Polynomial coefficients, read through a volatile pointer so that the vectorised loops load them (ld1r) instead
// of rebuilding every constant from 4 immediates each iteration.
static const double kFC[] = {
    // log: Q(w) coefficients from the highest power (7) down to 0
    0.0740485518032763835, 0.0765626407418209548, 0.090918158401146644, 0.111110985283630233,
    0.142857143803208399, 0.199999999996511691, 0.333333333333338228, 1.,
    // atan: coefficients of the u^11 .. u^0 terms
    -0.0178053972054194452, 0.0379652574538659362, -0.0503510245660155184, 0.0584687829733087252,
    -0.0666295181362919009, 0.0769204533090222495, -0.0909089680906402708, 0.111111107449196582,
    -0.142857142792502449, 0.199999999999408915, -0.333333333333331212, 1.,
    // ln2 (high, low), pi/4, pi/2, pi, tan(pi/8)
    6.93147180369123816490e-01, 1.90821492927058770002e-10, 0.78539816339744830962, 1.57079632679489661923,
    3.14159265358979323846, 0.41421356237309504880};
static const double* volatile kFCp = kFC;

static inline double flog(double x, const double* c) {
    uint64_t ix; std::memcpy(&ix, &x, 8);
    int64_t k = ((int64_t)(ix - 0x3FE6A09E667F3BCDull)) >> 52;
    uint64_t im = ix - ((uint64_t)k << 52);
    double m; std::memcpy(&m, &im, 8);
    double s = (m - 1.) / (m + 1.), w = s * s;
    double q = c[0];
    q = q*w + c[1]; q = q*w + c[2]; q = q*w + c[3]; q = q*w + c[4]; q = q*w + c[5]; q = q*w + c[6]; q = q*w + c[7];
    double kd = (double)k;
    double r = kd * c[20] + (2.*s*q + kd * c[21]);
    return x > 1.7976931348623157e308 ? x : r;
}
// atan2(y, x) (y, x not both 0; (0, 0) gives 0): z = min/max in [0, 1], reduced to |z'| <= tan(pi/8).
static inline double fatan2(double y, double x, const double* c) {
    double ax = std::fabs(x), ay = std::fabs(y);
    double mx = std::max(ax, ay), mn = std::min(ax, ay);
    double z = mx > 0. ? mn / mx : 0.;
    bool red = z > c[25];
    double zr = red ? (z - 1.) / (z + 1.) : z;
    double u = zr * zr;
    double q = c[8];
    q = q*u + c[9]; q = q*u + c[10]; q = q*u + c[11]; q = q*u + c[12]; q = q*u + c[13]; q = q*u + c[14];
    q = q*u + c[15]; q = q*u + c[16]; q = q*u + c[17]; q = q*u + c[18]; q = q*u + c[19];
    double r = zr * q + (red ? c[22] : 0.);
    r = ax < ay ? c[23] - r : r;
    r = x < 0. ? c[24] - r : r;
    return std::copysign(r, y);
}
constexpr int FB = 128;       // block length of the elementwise loops
#if defined(__clang__)
#define F2BP_VEC _Pragma("clang loop vectorize(enable) interleave(enable)")
#elif defined(__GNUC__)
#define F2BP_VEC _Pragma("GCC ivdep")
#else
#define F2BP_VEC
#endif
// sum of n (<= FB) values with 4 independent accumulators
static inline double sum_arr(const double* a, int n) {
    double s0 = 0., s1 = 0., s2 = 0., s3 = 0.;
    int i = 0;
    for (; i + 4 <= n; i += 4) { s0 += a[i]; s1 += a[i+1]; s2 += a[i+2]; s3 += a[i+3]; }
    for (; i < n; i++) s0 += a[i];
    return (s0 + s1) + (s2 + s3);
}
}  // namespace

void Polyhedron::build_soa() {
    // facet f: rows 0-8 the vertices' coordinates (x1 y1 z1 x2 .. z3), 9-11 the unit normal; edge e: rows 0-5 the end
    // points (xi yi zi xj yj zj), 6-11 the dyad, 12 the length; row c of n entries at [c*n + i]
    fc_.resize(12 * (size_t)nf_); ec_.resize(13 * (size_t)ne_);
    for (int f = 0; f < nf_; f++) {
        const double* p1 = &V_[3*F_[3*f]]; const double* p2 = &V_[3*F_[3*f+1]]; const double* p3 = &V_[3*F_[3*f+2]];
        double e1[3] = {p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]}, e2[3] = {p3[0]-p1[0], p3[1]-p1[1], p3[2]-p1[2]}, n[3];
        cross3(e1, e2, n);
        double nn = norm3(n);
        for (int k = 0; k < 3; k++) {
            fc_[(size_t)k*nf_ + f] = p1[k]; fc_[(size_t)(3+k)*nf_ + f] = p2[k]; fc_[(size_t)(6+k)*nf_ + f] = p3[k];
            fc_[(size_t)(9+k)*nf_ + f] = n[k] / nn;
        }
    }
    for (int e = 0; e < ne_; e++) {
        for (int k = 0; k < 3; k++) { ec_[(size_t)k*ne_ + e] = V_[3*E_[2*e]+k]; ec_[(size_t)(3+k)*ne_ + e] = V_[3*E_[2*e+1]+k]; }
        for (int c = 0; c < 6; c++) ec_[(size_t)(6+c)*ne_ + e] = Ed_[6*e+c];
        ec_[(size_t)12*ne_ + e] = Ee_[e];
    }
}

void Polyhedron::field_fast(const double p[3], double* U, double a[3], double* omega) const {
    const double px = p[0], py = p[1], pz = p[2];
    const double* fcp = kFCp;
    double ue = 0., ae[3] = {0., 0., 0.};
    {
        alignas(16) double o0[FB], o1[FB], o2[FB], o3[FB];
        for (int e0 = 0; e0 < ne_; e0 += FB) {
            int nb = std::min(FB, ne_ - e0);
            const double* c = ec_.data() + e0;
            const double *xi = c, *yi = c + ne_, *zi = c + 2*(size_t)ne_, *xj = c + 3*(size_t)ne_, *yj = c + 4*(size_t)ne_, *zj = c + 5*(size_t)ne_;
            const double *sxx = c + 6*(size_t)ne_, *syy = c + 7*(size_t)ne_, *szz = c + 8*(size_t)ne_;
            const double *sxy = c + 9*(size_t)ne_, *sxz = c + 10*(size_t)ne_, *syz = c + 11*(size_t)ne_, *el = c + 12*(size_t)ne_;
            F2BP_VEC
            for (int j = 0; j < nb; j++) {
                double ax = xi[j] - px, ay = yi[j] - py, az = zi[j] - pz;
                double bx = xj[j] - px, by = yj[j] - py, bz = zj[j] - pz;
                double s = std::sqrt(ax*ax + ay*ay + az*az) + std::sqrt(bx*bx + by*by + bz*bz);
                double L = flog((s + el[j]) / (s - el[j]), fcp);
                double vx = sxx[j]*ax + sxy[j]*ay + sxz[j]*az;
                double vy = sxy[j]*ax + syy[j]*ay + syz[j]*az;
                double vz = sxz[j]*ax + syz[j]*ay + szz[j]*az;
                o0[j] = L * (ax*vx + ay*vy + az*vz);
                o1[j] = L*vx; o2[j] = L*vy; o3[j] = L*vz;
            }
            ue += sum_arr(o0, nb); ae[0] += sum_arr(o1, nb); ae[1] += sum_arr(o2, nb); ae[2] += sum_arr(o3, nb);
        }
    }
    double uf = 0., af[3] = {0., 0., 0.}, om = 0.;
    {
        alignas(16) double o0[FB], o1[FB], o2[FB], o3[FB], o4[FB];
        for (int f0 = 0; f0 < nf_; f0 += FB) {
            int nb = std::min(FB, nf_ - f0);
            const double* c = fc_.data() + f0;
            const double *X1 = c, *Y1 = c + nf_, *Z1 = c + 2*(size_t)nf_, *X2 = c + 3*(size_t)nf_, *Y2 = c + 4*(size_t)nf_, *Z2 = c + 5*(size_t)nf_;
            const double *X3 = c + 6*(size_t)nf_, *Y3 = c + 7*(size_t)nf_, *Z3 = c + 8*(size_t)nf_;
            const double *nx = c + 9*(size_t)nf_, *ny = c + 10*(size_t)nf_, *nz = c + 11*(size_t)nf_;
            F2BP_VEC
            for (int j = 0; j < nb; j++) {
                double x1 = X1[j] - px, y1 = Y1[j] - py, z1 = Z1[j] - pz;
                double x2 = X2[j] - px, y2 = Y2[j] - py, z2 = Z2[j] - pz;
                double x3 = X3[j] - px, y3 = Y3[j] - py, z3 = Z3[j] - pz;
                double n1 = std::sqrt(x1*x1 + y1*y1 + z1*z1), n2 = std::sqrt(x2*x2 + y2*y2 + z2*z2), n3 = std::sqrt(x3*x3 + y3*y3 + z3*z3);
                double cx = y2*z3 - z2*y3, cy = z2*x3 - x2*z3, cz = x2*y3 - y2*x3;
                double num = x1*cx + y1*cy + z1*cz;
                double d23 = x2*x3 + y2*y3 + z2*z3, d31 = x3*x1 + y3*y1 + z3*z1, d12 = x1*x2 + y1*y2 + z1*z2;
                double den = n1*n2*n3 + n1*d23 + n2*d31 + n3*d12;
                double w = 2. * fatan2(num, den, fcp);
                double cc = nx[j]*x1 + ny[j]*y1 + nz[j]*z1;       // n . r1; the dyad n n^T r1 = n cc
                double wc = w * cc;
                o0[j] = wc * cc;
                o1[j] = wc*nx[j]; o2[j] = wc*ny[j]; o3[j] = wc*nz[j]; o4[j] = w;
            }
            uf += sum_arr(o0, nb); af[0] += sum_arr(o1, nb); af[1] += sum_arr(o2, nb); af[2] += sum_arr(o3, nb); om += sum_arr(o4, nb);
        }
    }
    if (U) *U = 0.5 * Gsig_ * (ue - uf);
    if (a) for (int k = 0; k < 3; k++) a[k] = Gsig_ * (-ae[k] + af[k]);
    if (omega) *omega = om;
}

void Polyhedron::field(const double p[3], double* U, double a[3], double* omega) const {
    if (fast_) field_fast(p, U, a, omega); else field_ref(p, U, a, omega);
}

// ─────────────────────────────────────────────────────────────────────────────
// GravityTable
// ─────────────────────────────────────────────────────────────────────────────

GravityTable::GravityTable(const int nn[3], double h, double GM, std::vector<double> dat, bool mixed, int margin)
    : h_(h), GM_(GM), mixed_(mixed), margin_(margin) {
    for (int m = 0; m < 3; m++) n_[m] = nn[m];
    const long n[3] = {n_[0], n_[1], n_[2]};
    if (n[0] < 3 || n[1] < 3 || n[2] < 3 || n[0] % 2 == 0 || n[1] % 2 == 0 || n[2] % 2 == 0 || !(h > 0.) || dat.size() != 4 * nodes() || margin < 0)
        throw std::invalid_argument("GravityTable: need odd n >= 3 per axis, h > 0, margin >= 0 and n0 n1 n2 x 4 data");
    d_.assign(8 * nodes(), std::nan(""));
    auto idx = [&](long i, long j, long k) { return ((size_t)i * n[1] + (size_t)j) * n[2] + (size_t)k; };
    auto fin = [&](long i, long j, long k) { return std::isfinite(dat[4 * idx(i, j, k)]); };
    // gradient component c (1..3) at node (i, j, k)
    auto g = [&](int c, long i, long j, long k) { return dat[4 * idx(i, j, k) + c]; };
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n[0]; i++) for (long j = 0; j < n[1]; j++) for (long k = 0; k < n[2]; k++) {
        size_t q = idx(i, j, k);
        if (!fin(i, j, k)) continue;                              // inside the body: not tabulated
        bool ok = true;                                           // no unusable node within `margin` cells
        for (long a = std::max(0L, i - margin); a <= std::min(n[0] - 1, i + margin) && ok; a++)
            for (long b = std::max(0L, j - margin); b <= std::min(n[1] - 1, j + margin) && ok; b++)
                for (long c = std::max(0L, k - margin); c <= std::min(n[2] - 1, k + margin) && ok; c++) ok = fin(a, b, c);
        if (!ok) continue;
        for (int c = 0; c < 4; c++) d_[8*q + c] = dat[4*q + c];
        if (!mixed) { for (int c = 4; c < 8; c++) d_[8*q + c] = 0.; continue; }
        // neighbours along each axis: the central ones, or one-sided where one is not tabulated
        long p[3] = {i, j, k}, lo[3], hi[3];
        bool good = true;
        for (int m = 0; m < 3; m++) {
            long a[3] = {i, j, k}, b[3] = {i, j, k};
            a[m] = p[m] - 1; b[m] = p[m] + 1;
            lo[m] = (a[m] >= 0 && fin(a[0], a[1], a[2])) ? a[m] : p[m];
            hi[m] = (b[m] < n[m] && fin(b[0], b[1], b[2])) ? b[m] : p[m];
            if (lo[m] == hi[m]) good = false;
        }
        if (!good) continue;
        double dl[3] = {(hi[0]-lo[0]) * h, (hi[1]-lo[1]) * h, (hi[2]-lo[2]) * h};
        double dxfy = (g(2, hi[0], j, k) - g(2, lo[0], j, k)) / dl[0], dyfx = (g(1, i, hi[1], k) - g(1, i, lo[1], k)) / dl[1];
        double dxfz = (g(3, hi[0], j, k) - g(3, lo[0], j, k)) / dl[0], dzfx = (g(1, i, j, hi[2]) - g(1, i, j, lo[2])) / dl[2];
        double dyfz = (g(3, i, hi[1], k) - g(3, i, lo[1], k)) / dl[1], dzfy = (g(2, i, j, hi[2]) - g(2, i, j, lo[2])) / dl[2];
        d_[8*q + 4] = 0.5 * (dxfy + dyfx);
        d_[8*q + 5] = 0.5 * (dxfz + dzfx);
        d_[8*q + 6] = 0.5 * (dyfz + dzfy);
        // d3U/dxdydz: the mean of the second differences of one gradient component whose corners are tabulated
        double s = 0.; int ns = 0;
        if (fin(i, hi[1], hi[2]) && fin(i, hi[1], lo[2]) && fin(i, lo[1], hi[2]) && fin(i, lo[1], lo[2])) {
            s += (g(1, i, hi[1], hi[2]) - g(1, i, hi[1], lo[2]) - g(1, i, lo[1], hi[2]) + g(1, i, lo[1], lo[2])) / (dl[1] * dl[2]); ns++; }
        if (fin(hi[0], j, hi[2]) && fin(hi[0], j, lo[2]) && fin(lo[0], j, hi[2]) && fin(lo[0], j, lo[2])) {
            s += (g(2, hi[0], j, hi[2]) - g(2, hi[0], j, lo[2]) - g(2, lo[0], j, hi[2]) + g(2, lo[0], j, lo[2])) / (dl[0] * dl[2]); ns++; }
        if (fin(hi[0], hi[1], k) && fin(hi[0], lo[1], k) && fin(lo[0], hi[1], k) && fin(lo[0], lo[1], k)) {
            s += (g(3, hi[0], hi[1], k) - g(3, hi[0], lo[1], k) - g(3, lo[0], hi[1], k) + g(3, lo[0], lo[1], k)) / (dl[0] * dl[1]); ns++; }
        if (!ns) { for (int c = 4; c < 7; c++) d_[8*q + c] = std::nan(""); continue; }
        d_[8*q + 7] = s / ns;
    }
}

size_t GravityTable::n_tab() const { size_t c = 0; for (size_t q = 0; q < nodes(); q++) c += std::isfinite(d_[8*q]); return c; }
size_t GravityTable::n_valid() const { size_t c = 0; for (size_t q = 0; q < nodes(); q++) c += std::isfinite(d_[8*q + 4]); return c; }

bool GravityTable::in_box(const double p[3]) const {
    for (int m = 0; m < 3; m++) { double x = p[m] / h_ + 0.5 * (n_[m] - 1); if (!(x >= 0. && x <= n_[m] - 1)) return false; }
    return true;
}

std::vector<double> GravityTable::data4() const {
    std::vector<double> o(4 * nodes());
    for (size_t q = 0; q < nodes(); q++) for (int c = 0; c < 4; c++) o[4*q + c] = d_[8*q + c];
    return o;
}

bool GravityTable::field(const double p[3], double* U, double a[3]) const {
    double x[3]; long c[3];
    for (int m = 0; m < 3; m++) {
        x[m] = p[m] / h_ + 0.5 * (n_[m] - 1);
        double fl = std::floor(x[m]);
        if (!(fl >= 0. && fl <= n_[m] - 2)) return false;
        c[m] = (long)fl; x[m] -= fl;
    }
    const double* D[8];
    for (int q = 0; q < 8; q++) {
        D[q] = &d_[8 * (((size_t)(c[0] + (q >> 2 & 1)) * n_[1] + (size_t)(c[1] + (q >> 1 & 1))) * n_[2] + (size_t)(c[2] + (q & 1)))];
        if (!std::isfinite(D[q][4])) return false;
    }
    // 1-D Hermite bases per axis: B[node 0/1][value, derivative], dB their d/dt
    double B[3][2][2], dB[3][2][2];
    for (int m = 0; m < 3; m++) {
        double t = x[m], t2 = t*t, t3 = t2*t;
        B[m][0][0] = 2*t3 - 3*t2 + 1;  B[m][1][0] = -2*t3 + 3*t2;
        B[m][0][1] = h_ * (t3 - 2*t2 + t); B[m][1][1] = h_ * (t3 - t2);
        dB[m][0][0] = 6*t2 - 6*t;      dB[m][1][0] = -6*t2 + 6*t;
        dB[m][0][1] = h_ * (3*t2 - 4*t + 1); dB[m][1][1] = h_ * (3*t2 - 2*t);
    }
    // D: U ax ay az fxy fxz fyz fxyz = f^(000) f^(100) f^(010) f^(001) f^(110) f^(101) f^(011) f^(111)
    static const int AL[8][3] = {{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,0,1},{0,1,1},{1,1,1}};
    double u = 0., g[3] = {0., 0., 0.};
    for (int q = 0; q < 8; q++) {
        int ia = q >> 2 & 1, ib = q >> 1 & 1, ic = q & 1;
        for (int d = 0; d < 8; d++) {
            double bx = B[0][ia][AL[d][0]], by = B[1][ib][AL[d][1]], bz = B[2][ic][AL[d][2]], v = D[q][d];
            u += v * bx * by * bz;
            g[0] += v * dB[0][ia][AL[d][0]] * by * bz;
            g[1] += v * bx * dB[1][ib][AL[d][1]] * bz;
            g[2] += v * bx * by * dB[2][ic][AL[d][2]];
        }
    }
    if (U) *U = u;
    for (int m = 0; m < 3; m++) a[m] = g[m] / h_;
    return true;
}

GravityTable GravityTable::build(const Polyhedron& P, double h, const double half[3], int threads, bool mixed, int margin) {
    if (!(h > 0.) || !(half[0] > 0.) || !(half[1] > 0.) || !(half[2] > 0.)) throw std::invalid_argument("GravityTable::build: bad arguments");
    long cn[3], n[3];
    for (int m = 0; m < 3; m++) { cn[m] = std::max(2L, (long)std::ceil(half[m] / h - 1e-9)); n[m] = 2 * cn[m] + 1; }
    if ((double)n[0] * n[1] * n[2] > 2.5e9) throw std::invalid_argument("GravityTable::build: too many nodes (2.5e9 max)");
    const size_t NN = (size_t)n[0] * n[1] * n[2];
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    const CollisionMesh& cm = P.collision_mesh();
    const double rmax = P.rmax();
    std::vector<double> dat(4 * NN, std::nan(""));
    bool bad = false;
    #pragma omp parallel for schedule(dynamic, 256)
    for (long q = 0; q < (long)NN; q++) {          // the nodes outside the body
        double p[3] = {((double)(q / ((long)n[1] * n[2])) - cn[0]) * h, ((double)(q / n[2] % n[1]) - cn[1]) * h, ((double)(q % n[2]) - cn[2]) * h};
        if (norm3(p) <= rmax && cm.inside(p)) continue;
        double* v = &dat[4 * q];
        P.field(p, v, v + 1, nullptr);
        if (!std::isfinite(v[0] + v[1] + v[2] + v[3])) {          // on a mesh edge or vertex: nudge by 1e-9 h
            p[0] += 1.0e-9 * h; p[1] += 0.7e-9 * h; p[2] += 0.3e-9 * h;
            P.field(p, v, v + 1, nullptr);
        }
        for (int m = 0; m < 4; m++) if (!std::isfinite(v[m])) bad = true;
    }
    if (bad) throw std::runtime_error("GravityTable::build: non-finite field at a node (degenerate mesh?)");
    int ni[3] = {(int)n[0], (int)n[1], (int)n[2]};
    return GravityTable(ni, h, P.GM(), std::move(dat), mixed, margin);
}

// ─────────────────────────────────────────────────────────────────────────────
// SphHarm
// ─────────────────────────────────────────────────────────────────────────────

double SphHarm::norm(int n, int m) {
    return std::exp(0.5 * (std::log((m == 0 ? 1.0 : 2.0) * (2.0 * n + 1.0)) + std::lgamma(n - m + 1.0) - std::lgamma(n + m + 1.0)));
}

static inline int shI(int n, int m) { return n * (n + 1) / 2 + m; }

// recursion coefficients for the normalised harmonics, n <= M: H_nm = a z0 H_{n-1,m} - b rho H_{n-2,m}
static void sh_ab(int M, std::vector<double>& a, std::vector<double>& b) {
    int nc = SphHarm::ncoef(M);
    a.assign(nc, 0.); b.assign(nc, 0.);
    for (int n = 2; n <= M; n++)
        for (int m = 0; m <= n - 1; m++) {
            a[shI(n, m)] = std::sqrt((2. * n + 1.) * (2. * n - 1.) / ((double)(n - m) * (n + m)));
            if (n - m >= 2)
                b[shI(n, m)] = std::sqrt((2. * n + 1.) * (n + m - 1.) * (n - m - 1.) / ((2. * n - 3.) * (n + m) * (double)(n - m)));
        }
}

// Normalised, scaled harmonics to degree M (index n(n+1)/2 + m):
//   V_nm = v00 * Pbar_nm(z/r) cos(m lon) * s^n,  W_nm = ... sin(m lon),   with (x0, y0, z0, rho) = (x, y, z, r^2) * s^... :
// callers pass x0, y0, z0 and rho = x0^2 + y0^2 + z0^2 (exterior: R x / r^2 ..., rho = R^2/r^2; regular: x/R ..., rho = r^2/R^2).
static void sh_recur(int M, const double* a, const double* b, double x0, double y0, double z0, double rho, double v00,
                     double* V, double* W) {
    V[0] = v00; W[0] = 0.;
    for (int m = 0; m <= M; m++) {
        if (m > 0) {
            double f = m == 1 ? 1.7320508075688772 : std::sqrt((2. * m + 1.) / (2. * m));
            double v = V[shI(m-1, m-1)], w = W[shI(m-1, m-1)];
            V[shI(m, m)] = f * (x0 * v - y0 * w);
            W[shI(m, m)] = f * (x0 * w + y0 * v);
        }
        if (m + 1 <= M) {
            double f = std::sqrt(2. * m + 3.) * z0;
            V[shI(m+1, m)] = f * V[shI(m, m)];
            W[shI(m+1, m)] = f * W[shI(m, m)];
        }
        for (int n = m + 2; n <= M; n++) {
            int k = shI(n, m);
            double az = a[k] * z0, br = b[k] * rho;
            V[k] = az * V[shI(n-1, m)] - br * V[shI(n-2, m)];
            W[k] = az * W[shI(n-1, m)] - br * W[shI(n-2, m)];
        }
    }
}

SphHarm::SphHarm(int N, double R, double GM, const std::vector<double>& C, const std::vector<double>& S, bool normalized)
    : N_(N), R_(R), GM_(GM), Cn_(C), Sn_(S) {
    if (!(R > 0.)) throw std::invalid_argument("SphHarm: R must be > 0");
    if (N < 0 || (int)C.size() != ncoef(N) || (int)S.size() != ncoef(N))
        throw std::invalid_argument("SphHarm: C and S must have (N+1)(N+2)/2 entries");
    if (!normalized)
        for (int n = 0; n <= N; n++) for (int m = 0; m <= n; m++) { double f = norm(n, m); Cn_[shI(n, m)] /= f; Sn_[shI(n, m)] /= f; }
    prepare();
}

std::vector<double> SphHarm::C() const {
    std::vector<double> c = Cn_;
    for (int n = 0; n <= N_; n++) for (int m = 0; m <= n; m++) c[shI(n, m)] *= norm(n, m);
    return c;
}
std::vector<double> SphHarm::S() const {
    std::vector<double> c = Sn_;
    for (int n = 0; n <= N_; n++) for (int m = 0; m <= n; m++) c[shI(n, m)] *= norm(n, m);
    return c;
}

// The gradient of sum_nm (C V_nm + S W_nm) (unnormalised, Montenbruck & Gill eq. 3.33) is a combination of V, W of degree
// n+1; with C = Cn N_nm and V = Vn / N_nm it is a fixed linear form of the normalised Vn, Wn: fold it into coefficients once.
void SphHarm::prepare() {
    sh_ab(N_ + 1, a_, b_);
    int nc = ncoef(N_ + 1);
    ax_.assign(nc, 0.); bx_ = ay_ = by_ = az_ = bz_ = ax_;
    auto ln = [](int n, int m) { return 0.5 * (std::log((m == 0 ? 1.0 : 2.0) * (2.0 * n + 1.0)) + std::lgamma(n - m + 1.0) - std::lgamma(n + m + 1.0)); };
    for (int n = 0; n <= N_; n++)
        for (int m = 0; m <= n; m++) {
            double C = Cn_[shI(n, m)], S = Sn_[shI(n, m)];
            double f = (double)(n - m + 2) * (n - m + 1);
            double l0 = ln(n, m);
            auto q = [&](int mm) { return std::exp(l0 - ln(n + 1, mm)); };     // N_nm / N_{n+1,mm}: V_{n+1,mm} = Vn / N
            auto at = [&](int mm) { return shI(n + 1, mm); };
            if (m == 0) {
                double c = C * q(1);
                ax_[at(1)] += -c; by_[at(1)] += -c;
            } else {
                double qp = q(m + 1), qm = q(m - 1);
                ax_[at(m+1)] += -0.5 * C * qp;      bx_[at(m+1)] += -0.5 * S * qp;
                ax_[at(m-1)] += 0.5 * f * C * qm;   bx_[at(m-1)] += 0.5 * f * S * qm;
                by_[at(m+1)] += -0.5 * C * qp;      ay_[at(m+1)] += 0.5 * S * qp;
                by_[at(m-1)] += -0.5 * f * C * qm;  ay_[at(m-1)] += 0.5 * f * S * qm;
            }
            double q0 = q(m);
            az_[at(m)] += -(double)(n - m + 1) * C * q0;  bz_[at(m)] += -(double)(n - m + 1) * S * q0;
        }
}

void SphHarm::basis(int N, double R, const double p[3], double* out) {
    std::vector<double> a, b;
    sh_ab(N, a, b);
    double r2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    sh_recur(N, a.data(), b.data(), R * p[0] / r2, R * p[1] / r2, R * p[2] / r2, R * R / r2, R / std::sqrt(r2), out, out + ncoef(N));
}

void SphHarm::set_coefficients(const std::vector<double>& Cn, const std::vector<double>& Sn, double GM) {
    if ((int)Cn.size() != ncoef(N_) || (int)Sn.size() != ncoef(N_))
        throw std::invalid_argument("SphHarm::set_coefficients: C and S must have (N+1)(N+2)/2 entries");
    Cn_ = Cn; Sn_ = Sn;
    if (GM >= 0.) GM_ = GM;
    prepare();
}

void SphHarm::field(const double p[3], double* U, double acc[3]) const {
    // stack buffers up to degree 14 (no allocation per call); thread_local ones beyond
    constexpr int NSTACK = 120;      // ncoef(M) for M = 14 + 1 = 15: 16 * 15 / 2
    double Vs[NSTACK], Ws[NSTACK];
    static thread_local std::vector<double> Vh, Wh;
    int M = N_ + 1, nc = ncoef(M);
    double *V = Vs, *W = Ws;
    if (nc > NSTACK) { Vh.resize(nc); Wh.resize(nc); V = Vh.data(); W = Wh.data(); }
    double r2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    sh_recur(M, a_.data(), b_.data(), R_ * p[0] / r2, R_ * p[1] / r2, R_ * p[2] / r2, R_ * R_ / r2, R_ / std::sqrt(r2), V, W);
    double k = GM_ / R_;
    if (U) {
        double u = 0.;
        int n0 = ncoef(N_);
        for (int i = 0; i < n0; i++) u += Cn_[i] * V[i] + Sn_[i] * W[i];
        *U = k * u;
    }
    if (acc) {
        double ax = 0., ay = 0., az = 0.;
        const double *Vp = V, *Wp = W;
        for (int i = 1; i < nc; i++) {
            ax += ax_[i] * Vp[i] + bx_[i] * Wp[i];
            ay += ay_[i] * Vp[i] + by_[i] * Wp[i];
            az += az_[i] * Vp[i] + bz_[i] * Wp[i];
        }
        double kk = k / R_;
        acc[0] = kk * ax; acc[1] = kk * ay; acc[2] = kk * az;
    }
}

static void gauss_legendre01(int p, std::vector<double>& x, std::vector<double>& w) {
    x.assign(p, 0.); w.assign(p, 0.);
    for (int i = 0; i < p; i++) {
        double z = std::cos(M_PI * (i + 0.75) / (p + 0.5)), pp = 1.;
        for (int it = 0; it < 100; it++) {
            double p1 = 1., p2 = 0.;
            for (int j = 0; j < p; j++) { double p3 = p2; p2 = p1; p1 = ((2. * j + 1.) * z * p2 - j * p3) / (j + 1.); }
            pp = p * (z * p1 - p2) / (z * z - 1.);
            double dz = p1 / pp; z -= dz;
            if (std::fabs(dz) < 1e-15) break;
        }
        x[i] = 0.5 * (1. - z); w[i] = 1. / ((1. - z * z) * pp * pp);      // on [0,1]: weights sum to 1
    }
}

// Coefficients from volume integrals: C_nm = 1/((2n+1) Vol) int_V (r/R)^n Pbar_nm(sin lat) cos(m lon) dV, and the S analogue.
// The integrand h is a homogeneous polynomial of degree n, so div(x h) = (n+3) h and int_V h = 1/(n+3) sum_f d_f int_f h dS
// (d_f the facet's plane distance: constant on the facet). Every facet is integrated with a Gauss rule on the triangle
// (Duffy map), p points per direction, exact for polynomials of degree 2p-2, so p = (N+3)/2 is exact at any size; for facets
// small against R the integrand is smooth and p ~ 0.3 N edge/R + 3 is at round-off (coefficient error ~1e-13).
SphHarm SphHarm::from_mesh(const double* V, const int* F, size_t nf, int N, double R, double GM, int order, int threads) {
    int nc = ncoef(N);
    std::vector<double> a, b;
    sh_ab(N, a, b);
    int pmax = (N + 3) / 2 + 1;
    std::vector<std::vector<double>> gx(pmax + 1), gw(pmax + 1);
    for (int p = 1; p <= pmax; p++) gauss_legendre01(p, gx[p], gw[p]);
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    std::vector<double> Cs(nc, 0.), Ss(nc, 0.);
    double vol6 = 0.;
    #pragma omp parallel
    {
        std::vector<double> Ca(nc, 0.), Sa(nc, 0.), Hc(nc), Hs(nc);
        double v6 = 0.;
        #pragma omp for schedule(dynamic, 16)
        for (long f = 0; f < (long)nf; f++) {
            const double *v0 = V + 3 * F[3*f], *v1 = V + 3 * F[3*f+1], *v2 = V + 3 * F[3*f+2];
            double T = v0[0] * (v1[1]*v2[2] - v1[2]*v2[1]) + v0[1] * (v1[2]*v2[0] - v1[0]*v2[2]) + v0[2] * (v1[0]*v2[1] - v1[1]*v2[0]);
            v6 += T;
            double l01 = 0., l12 = 0., l20 = 0.;
            for (int i = 0; i < 3; i++) { l01 += (v1[i]-v0[i])*(v1[i]-v0[i]); l12 += (v2[i]-v1[i])*(v2[i]-v1[i]); l20 += (v0[i]-v2[i])*(v0[i]-v2[i]); }
            double e = std::sqrt(std::max(l01, std::max(l12, l20)));
            int p = order > 0 ? order : (int)std::ceil(0.3 * N * e / R) + 3;
            p = std::max(1, std::min(p, pmax));
            const std::vector<double>& xs = gx[p]; const std::vector<double>& ws = gw[p];
            for (int iu = 0; iu < p; iu++) for (int iv = 0; iv < p; iv++) {
                double u = xs[iu], t = xs[iv], wq = ws[iu] * ws[iv] * u;      // weights of the reference triangle sum to 1/2
                double pt[3];
                for (int i = 0; i < 3; i++) pt[i] = (v0[i] + u * ((v1[i] - v0[i]) + t * (v2[i] - v1[i]))) / R;
                double rho = pt[0]*pt[0] + pt[1]*pt[1] + pt[2]*pt[2];
                sh_recur(N, a.data(), b.data(), pt[0], pt[1], pt[2], rho, 1., Hc.data(), Hs.data());
                double s = T * wq;
                for (int i = 0; i < nc; i++) { Ca[i] += s * Hc[i]; Sa[i] += s * Hs[i]; }
            }
        }
        #pragma omp critical
        { for (int i = 0; i < nc; i++) { Cs[i] += Ca[i]; Ss[i] += Sa[i]; } vol6 += v6; }
    }
    double vol = vol6 / 6.;
    for (int n = 0; n <= N; n++)
        for (int m = 0; m <= n; m++) {
            double s = 1. / ((2. * n + 1.) * (n + 3.) * vol);
            Cs[shI(n, m)] *= s; Ss[shI(n, m)] *= s;
        }
    return SphHarm(N, R, GM, Cs, Ss, true);
}

// ─────────────────────────────────────────────────────────────────────────────
// HermiteTable
// ─────────────────────────────────────────────────────────────────────────────

static void quat_to_R(const double* q, double* R) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    double n = std::sqrt(w*w + x*x + y*y + z*z);
    w /= n; x /= n; y /= n; z /= n;
    R[0] = 1 - 2*(y*y + z*z); R[1] = 2*(x*y - w*z);     R[2] = 2*(x*z + w*y);
    R[3] = 2*(x*y + w*z);     R[4] = 1 - 2*(x*x + z*z); R[5] = 2*(y*z - w*x);
    R[6] = 2*(x*z - w*y);     R[7] = 2*(y*z + w*x);     R[8] = 1 - 2*(x*x + y*y);
}

HermiteTable::HermiteTable(const std::vector<double>& t, const std::vector<double>& pos,
                           const std::vector<double>& vel, const std::vector<double>& q,
                           const std::vector<double>& w)
    : t_(t), p_(pos), v_(vel), q_(q) {
    size_t n = t.size();
    if (n < 2) throw std::invalid_argument("HermiteTable: need >= 2 samples");
    if (pos.size() != 3*n || vel.size() != 3*n) throw std::invalid_argument("HermiteTable: pos/vel must be n x 3");
    for (size_t i = 1; i < n; i++) if (!(t[i] > t[i-1])) throw std::invalid_argument("HermiteTable: times must increase strictly");
    if (!q.empty()) {
        if (q.size() != 4*n || w.size() != 3*n) throw std::invalid_argument("HermiteTable: q must be n x 4 and w n x 3");
        // quaternion rate qdot = 0.5 q (x) (0, w_body); make the sequence sign-continuous
        for (size_t i = 1; i < n; i++) {
            double d = 0.; for (int k = 0; k < 4; k++) d += q_[4*i+k] * q_[4*(i-1)+k];
            if (d < 0.) for (int k = 0; k < 4; k++) q_[4*i+k] = -q_[4*i+k];
        }
        qd_.resize(4*n);
        for (size_t i = 0; i < n; i++) {
            const double* a = &q_[4*i];
            const double* b = &w[3*i];
            qd_[4*i]   = 0.5 * (-a[1]*b[0] - a[2]*b[1] - a[3]*b[2]);
            qd_[4*i+1] = 0.5 * ( a[0]*b[0] + a[2]*b[2] - a[3]*b[1]);
            qd_[4*i+2] = 0.5 * ( a[0]*b[1] + a[3]*b[0] - a[1]*b[2]);
            qd_[4*i+3] = 0.5 * ( a[0]*b[2] + a[1]*b[1] - a[2]*b[0]);
        }
    }
    dt_ = (t.back() - t.front()) / (double)(n - 1);
    uniform_ = true;
    for (size_t i = 1; i < n; i++)
        if (std::fabs((t[i] - t[i-1]) - dt_) > 1e-9 * dt_ + 1e-9) { uniform_ = false; break; }
}

size_t HermiteTable::locate(double t) const {
    size_t n = t_.size();
    size_t k;
    if (uniform_) {
        double x = (t - t_[0]) / dt_;
        if (x <= 0.) return 0;
        k = (size_t)x;
        if (k > n - 2) k = n - 2;
        // guard against round-off at the cell boundary
        while (k > 0 && t < t_[k]) k--;
        while (k < n - 2 && t > t_[k+1]) k++;
        return k;
    }
    auto it = std::upper_bound(t_.begin(), t_.end(), t);
    if (it == t_.begin()) return 0;
    k = (size_t)(it - t_.begin()) - 1;
    if (k > n - 2) k = n - 2;
    return k;
}

void HermiteTable::eval(double t, double pos[3], double vel[3], double* R) const {
    size_t k = locate(t);
    double h = t_[k+1] - t_[k];
    double s = (t - t_[k]) / h;
    double s2 = s*s, s3 = s2*s;
    double h00 = 2*s3 - 3*s2 + 1, h10 = s3 - 2*s2 + s, h01 = -2*s3 + 3*s2, h11 = s3 - s2;
    double d00 = (6*s2 - 6*s) / h, d10 = 3*s2 - 4*s + 1, d01 = (-6*s2 + 6*s) / h, d11 = 3*s2 - 2*s;
    const double *p0 = &p_[3*k], *p1 = &p_[3*k+3], *v0 = &v_[3*k], *v1 = &v_[3*k+3];
    for (int i = 0; i < 3; i++) {
        if (pos) pos[i] = h00*p0[i] + h10*h*v0[i] + h01*p1[i] + h11*h*v1[i];
        if (vel) vel[i] = d00*p0[i] + d10*v0[i] + d01*p1[i] + d11*v1[i];
    }
    if (R && !q_.empty()) {
        const double *q0 = &q_[4*k], *q1 = &q_[4*k+4], *qd0 = &qd_[4*k], *qd1 = &qd_[4*k+4];
        double q[4];
        for (int i = 0; i < 4; i++) q[i] = h00*q0[i] + h10*h*qd0[i] + h01*q1[i] + h11*h*qd1[i];
        quat_to_R(q, R);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ForceModel
// ─────────────────────────────────────────────────────────────────────────────

void ForceModel::pose(int k, double t, double pos[3], double vel[3], double R[9]) const {
    const HermiteTable* tb = k == 0 ? binA_ : binB_;
    tb->eval(t, pos, vel, R);
}

bool ForceModel::inside(int k, double t, const double r[3], double om) const {
    const HermiteTable* tb = k == 0 ? binA_ : binB_;
    if (!enabled(k) || !has(k) || !tb) return false;
    if (!mesh_inside(k)) return om > 2. * M_PI;
    if (!collision(k)) return false;
    double pos[3], R[9];
    tb->eval(t, pos, nullptr, R);
    double d[3] = {r[0]-pos[0], r[1]-pos[1], r[2]-pos[2]}, pb[3];
    matTvec(R, d, pb);
    return collision(k)->inside(pb);
}

double ForceModel::tmin() const {
    double t = -std::numeric_limits<double>::infinity();
    if (binA_) t = std::max(t, binA_->t0());
    if (binB_) t = std::max(t, binB_->t0());
    if (sun_ && (cfg_.sun_tide || cfg_.srp)) t = std::max(t, sun_->t0());
    return t;
}
double ForceModel::tmax() const {
    double t = std::numeric_limits<double>::infinity();
    if (binA_) t = std::min(t, binA_->t1());
    if (binB_) t = std::min(t, binB_->t1());
    if (sun_ && (cfg_.sun_tide || cfg_.srp)) t = std::min(t, sun_->t1());
    return t;
}

// The gravity of body k inside the exterior switch radius: the table where it has a usable cell, else the polyhedron.
void ForceModel::inner(int k, const double pb[3], double ab[3], double* om) const {
    if (tables_on_ && T_[k]) {
        if (T_[k]->field(pb, nullptr, ab)) { cn_[0].fetch_add(1, std::memory_order_relaxed); *om = 0.; return; }
        cn_[T_[k]->in_box(pb) ? 1 : 2].fetch_add(1, std::memory_order_relaxed);
    }
    body(k)->field(pb, nullptr, ab, om);
}

void ForceModel::accel(double t, const double r[3], double cram, double a[3],
                       double* omegaA, double* omegaB, int* shadow) const {
    a[0] = a[1] = a[2] = 0.;
    double om[2] = {0., 0.};
    double Rb[2][9], rb[2][3];
    bool have[2] = {false, false};
    for (int k = 0; k < 2; k++) {
        const HermiteTable* tb = k == 0 ? binA_ : binB_;
        if (!enabled(k) || !has(k) || !tb) continue;
        tb->eval(t, rb[k], nullptr, Rb[k]);
        have[k] = true;
        double d[3] = {r[0]-rb[k][0], r[1]-rb[k][1], r[2]-rb[k][2]};
        double pb[3]; matTvec(Rb[k], d, pb);
        double ab[3];
        if (sh_[k]) {
            // singular at pb = 0 (NaN): a particle that reaches the origin is rejected by the step controller and ends FAILED
            sh_[k]->field(pb, nullptr, ab);
            double an[3]; matvec(Rb[k], ab, an);
            a[0] += an[0]; a[1] += an[1]; a[2] += an[2];
            continue;
        }
        double rr = ext_[k] ? norm3(pb) : 0.;
        if (ext_[k] && rr >= rout_[k]) { ext_[k]->field(pb, nullptr, ab); om[k] = 0.; ec_[1].fetch_add(1, std::memory_order_relaxed); }
        else {
            inner(k, pb, ab, &om[k]);
            if (ext_[k]) ec_[rr > rin_[k] ? 2 : 0].fetch_add(1, std::memory_order_relaxed);
            if (ext_[k] && rr > rin_[k]) {
                double x = (rr - rin_[k]) / (rout_[k] - rin_[k]);
                double w = x * x * x * (x * (6. * x - 15.) + 10.);     // smootherstep: C2 at both ends
                double ae[3]; ext_[k]->field(pb, nullptr, ae);
                for (int i = 0; i < 3; i++) ab[i] = (1. - w) * ab[i] + w * ae[i];
            }
        }
        double an[3]; matvec(Rb[k], ab, an);
        a[0] += an[0]; a[1] += an[1]; a[2] += an[2];
    }
    if (omegaA) *omegaA = om[0];
    if (omegaB) *omegaB = om[1];
    int shad = 0;
    if (sun_ && (cfg_.sun_tide || cfg_.srp)) {
        double rs[3]; sun_->eval(t, rs, nullptr, nullptr);
        double d[3] = {r[0]-rs[0], r[1]-rs[1], r[2]-rs[2]};     // Sun -> particle
        double dn = norm3(d);
        if (cfg_.sun_tide) {
            double rsn = norm3(rs);
            double c1 = cfg_.GM_sun / (dn*dn*dn), c0 = cfg_.GM_sun / (rsn*rsn*rsn);
            for (int i = 0; i < 3; i++) a[i] += -c1 * d[i] - c0 * rs[i];
        }
        if (cfg_.srp && cram > 0.) {
            double u[3] = {-d[0]/dn, -d[1]/dn, -d[2]/dn};        // toward the Sun
            if (cfg_.eclipse) {
                for (int k = 0; k < 2 && !shad; k++) {
                    const HermiteTable* tb = k == 0 ? binA_ : binB_;
                    if (!has(k) || !tb || !collision(k)) continue;       // the shadow is cast by the collision mesh
                    if (!have[k]) { tb->eval(t, rb[k], nullptr, Rb[k]); have[k] = true; }
                    double dd[3] = {r[0]-rb[k][0], r[1]-rb[k][1], r[2]-rb[k][2]};
                    double pb[3], ub[3]; matTvec(Rb[k], dd, pb); matTvec(Rb[k], u, ub);
                    if (collision(k)->ray_hit(pb, ub, 1e-9)) shad = k + 1;
                }
            }
            if (!shad) {
                double s = cram * cfg_.P_srp_1au * (cfg_.au_km/dn) * (cfg_.au_km/dn) * 1e-3;   // m/s^2 -> km/s^2
                for (int i = 0; i < 3; i++) a[i] += s * d[i] / dn;
            }
        }
    }
    if (shadow) *shadow = shad;
}

// ─────────────────────────────────────────────────────────────────────────────
// Integrator: Prince & Dormand (1981) RK8(7)13M, propagating the 8th-order solution
// ─────────────────────────────────────────────────────────────────────────────

namespace {
const double C_[13] = {0., 1./18., 1./12., 1./8., 5./16., 3./8., 59./400., 93./200.,
                       5490023248./9719169821., 13./20., 1201146811./1299019798., 1., 1.};
// A[i][j-1]: weight of stage i in stage j (the toolkit's GUBAS tableau layout)
const double A_[13][12] = {
 {1./18., 1./48., 1./32., 5./16., 3./80., 29443841./614563906., 16016141./946692911., 39632708./573591083., 246121993./1340847787., -1028468189./846180014., 185892177./718116043., 403863854./491063109.},
 {0., 1./16., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.},
 {0., 0., 3./32., -75./64., 0., 0., 0., 0., 0., 0., 0., 0.},
 {0., 0., 0., 75./64., 3./16., 77736538./692538347., 61564180./158732637., -433636366./683701615., -37695042795./15268766246., 8478235783./508512852., -3185094517./667107341., -5068492393./434740067.},
 {0., 0., 0., 0., 3./20., -28693883./1125000000., 22789713./633445777., -421739975./2616292301., -309121744./1061227803., 1311729495./1432422823., -477755414./1098053517., -411421997./543043805.},
 {0., 0., 0., 0., 0., 23124283./1800000000., 545815736./2771057229., 100302831./723423059., -12992083./490766935., -10304129995./1701304382., -703635378./230739211., 652783627./914296604.},
 {0., 0., 0., 0., 0., 0., -180193667./1043307555., 790204164./839813087., 6005943493./2108947869., -48777925059./3047939560., 5731566787./1027545527., 11173962825./925320556.},
 {0., 0., 0., 0., 0., 0., 0., 800635310./3783071287., 393006217./1396673457., 15336726248./1032824649., 5232866602./850066563., -13158990841./6184727034.},
 {0., 0., 0., 0., 0., 0., 0., 0., 123872331./1001029789., -45442868181./3398467696., -4093664535./808688257., 3936647629./1978049680.},
 {0., 0., 0., 0., 0., 0., 0., 0., 0., 3065993473./597172653., 3962137247./1805957418., -160528059./685178525.},
 {0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 65686358./487910083., 248638103./1413531060.},
 {0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.},
 {0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.}};
const double B8_[13] = {14005451./335480064., 0., 0., 0., 0., -59238493./1068277825., 181606767./758867731.,
                        561292985./797845732., -1041891430./1371343529., 760417239./1151165299.,
                        118820643./751138087., -528747749./2220607170., 1./4.};
const double B7_[13] = {13451932./455176623., 0., 0., 0., 0., -808719846./976000145., 1757004468./5645159321.,
                        656045339./265891186., -3867574721./1518517206., 465885868./322736535.,
                        53011238./667516719., 2./45., 0.};

// An explicit embedded RK pair: s stages, A[j][m] (m < j) the weight of stage m in stage j, solution weights bh (the
// order-p method that is propagated) and bl (the embedded one), err exponent 1/(p_embedded + 1); fsal: the last stage is
// the derivative at the end of the step (A[s-1] = bh), so one evaluation is shared with the next step.
struct Tab {
    int s = 0; bool fsal = false; double expo = 0.125;
    double c[13] = {}, A[13][12] = {}, bh[13] = {}, bl[13] = {};
};
static Tab make_dp8() {
    Tab T; T.s = 13; T.expo = 1. / 8.;
    for (int j = 0; j < 13; j++) { T.c[j] = C_[j]; T.bh[j] = B8_[j]; T.bl[j] = B7_[j]; }
    for (int j = 1; j < 13; j++) for (int m = 0; m < j; m++) T.A[j][m] = A_[m][j-1];
    return T;
}
// Dormand & Prince (1980) 5(4)7M (FSAL), propagating the 5th-order solution
static Tab make_dp5() {
    Tab T; T.s = 7; T.fsal = true; T.expo = 1. / 5.;
    const double c[7] = {0., 1./5., 3./10., 4./5., 8./9., 1., 1.};
    const double A[7][6] = {
        {0}, {1./5.},
        {3./40., 9./40.},
        {44./45., -56./15., 32./9.},
        {19372./6561., -25360./2187., 64448./6561., -212./729.},
        {9017./3168., -355./33., 46732./5247., 49./176., -5103./18656.},
        {35./384., 0., 500./1113., 125./192., -2187./6784., 11./84.}};
    const double b5[7] = {35./384., 0., 500./1113., 125./192., -2187./6784., 11./84., 0.};
    const double b4[7] = {5179./57600., 0., 7571./16695., 393./640., -92097./339200., 187./2100., 1./40.};
    for (int j = 0; j < 7; j++) { T.c[j] = c[j]; T.bh[j] = b5[j]; T.bl[j] = b4[j]; for (int m = 0; m < 6; m++) T.A[j][m] = A[j][m]; }
    return T;
}
static const Tab& tableau(int method) {
    static const Tab dp8 = make_dp8(), dp5 = make_dp5();
    return method == 1 ? dp5 : dp8;
}

struct Deriv {
    const ForceModel& fm; double cram; long* nev;
    void operator()(double t, const double* y, double* f, double* omA, double* omB) const {
        f[0] = y[3]; f[1] = y[4]; f[2] = y[5];
        fm.accel(t, y, cram, f + 3, omA, omB, nullptr);
        (*nev)++;
    }
};

// cubic Hermite state at time t inside a step [t0, t0+h]
inline void herm(double t0, double h, const double* y0, const double* f0,
                 const double* y1, const double* f1, double t, double* y) {
    double s = (t - t0) / h, s2 = s*s, s3 = s2*s;
    double h00 = 2*s3 - 3*s2 + 1, h10 = s3 - 2*s2 + s, h01 = -2*s3 + 3*s2, h11 = s3 - s2;
    double d00 = (6*s2 - 6*s) / h, d10 = 3*s2 - 4*s + 1, d01 = (-6*s2 + 6*s) / h, d11 = 3*s2 - 2*s;
    for (int i = 0; i < 3; i++) {
        y[i]   = h00*y0[i] + h10*h*y0[3+i] + h01*y1[i] + h11*h*y1[3+i];
        y[3+i] = d00*y0[i] + d10*y0[3+i] + d01*y1[i] + d11*y1[3+i];
    }
    (void)f0; (void)f1;
}

void integrate_one(const ForceModel& fm, double t0, const double* y0, double t1, double cram,
                   const IntegConfig& ic, ParticleOut& out) {
#ifdef _OPENMP
    double w0 = omp_get_wtime();
#endif
    long nev = 0;
    Deriv F{fm, cram, &nev};
    const Tab& TB = tableau(ic.method);
    double y[6], f[6], k[13][6], ytmp[6], y8[6], y7[6], ynew[6], fnew[6];
    for (int i = 0; i < 6; i++) y[i] = y0[i];
    double t = t0;
    double omA, omB;
    F(t, y, f, &omA, &omB);
    out.t.push_back(t);
    out.y.insert(out.y.end(), y, y + 6);
    if (fm.inside(0, t, y, omA) || fm.inside(1, t, y, omB)) {
        out.fate = FAILED; out.fate_t = t;   // starts inside a body
        out.site[0] = out.site[1] = out.site[2] = std::nan("");
        out.n_eval = nev;
        return;
    }
    const double dir = t1 >= t0 ? 1. : -1.;      // backward when t1 < t0 (h below is the step's magnitude)
    double h = std::min(ic.hmax, std::max(1.0, 1e-3 * std::fabs(t1 - t0)));
    h = std::min(h, 10.);
    const double atol[6] = {ic.atol_pos, ic.atol_pos, ic.atol_pos, ic.atol_vel, ic.atol_vel, ic.atol_vel};
    out.fate = ALIVE;
    bool just_rejected = false;
    while (dir * (t1 - t) > 0.) {
        if (out.n_steps + out.n_reject > ic.max_steps || h < ic.hmin) { out.fate = FAILED; break; }
        double hs = dir * std::min(h, std::fabs(t1 - t));     // signed step
        bool last = (std::fabs(hs) >= std::fabs(t1 - t));
        for (int i = 0; i < 6; i++) k[0][i] = f[i];
        const int nst = TB.fsal ? TB.s - 1 : TB.s;
        for (int j = 1; j < nst; j++) {
            for (int i = 0; i < 6; i++) {
                double s = 0.;
                for (int m = 0; m < j; m++) s += TB.A[j][m] * k[m][i];
                ytmp[i] = y[i] + hs * s;
            }
            F(t + TB.c[j] * hs, ytmp, k[j], nullptr, nullptr);
        }
        double tn = last ? t1 : t + hs;
        if (TB.fsal) {
            for (int i = 0; i < 6; i++) {
                double s = 0.;
                for (int m = 0; m < nst; m++) s += TB.bh[m] * k[m][i];
                ynew[i] = y[i] + hs * s;
            }
            F(tn, ynew, k[nst], &omA, &omB);
        }
        double err = 0.;
        for (int i = 0; i < 6; i++) {
            double s8 = 0., s7 = 0.;
            for (int m = 0; m < TB.s; m++) { s8 += TB.bh[m] * k[m][i]; s7 += TB.bl[m] * k[m][i]; }
            y8[i] = y[i] + hs * s8; y7[i] = y[i] + hs * s7;
            double sc = atol[i] + ic.rtol * std::max(std::fabs(y[i]), std::fabs(y8[i]));
            err = std::max(err, std::fabs(y8[i] - y7[i]) / sc);
        }
        if (!(err <= 1.)) {
            out.n_reject++; just_rejected = true;
            double fac = std::isfinite(err) ? std::max(0.2, 0.9 * std::pow(err, -TB.expo)) : 0.2;
            h = std::fabs(hs) * fac;
            continue;
        }
        for (int i = 0; i < 6; i++) ynew[i] = y8[i];
        if (TB.fsal) { for (int i = 0; i < 6; i++) fnew[i] = k[nst][i]; }
        else F(tn, ynew, fnew, &omA, &omB);
        // Hermite rule: cubic vs quintic Hermite at the midpoint
        double hd = 0.;
        for (int i = 0; i < 3; i++) {
            double d = hs/32. * (y[3+i] - ynew[3+i]) + hs*hs/64. * (f[3+i] + fnew[3+i]);
            hd += d*d;
        }
        hd = std::sqrt(hd);
        if (hd > ic.herm_tol) {
            out.n_reject++; out.n_reject_herm++; just_rejected = true;
            h = std::fabs(hs) * std::max(0.2, std::min(0.9, 0.9 * std::pow(ic.herm_tol / hd, 0.25)));
            continue;
        }
        // events --------------------------------------------------------------
        int fate = ALIVE; double tf = tn; double site[3] = {0., 0., 0.};
        // impacts
        for (int b = 0; b < 2 && fate == ALIVE; b++) {
            const CollisionMesh* M = fm.collision(b);
            if (!fm.enabled(b) || !fm.has(b) || !M) continue;
            double pb0[3], vb0[3], pb1[3], vb1[3], R[9];
            fm.pose(b, t, pb0, vb0, R);
            fm.pose(b, tn, pb1, vb1, R);
            double d0[3], d1[3], u0[3], u1[3];
            for (int i = 0; i < 3; i++) { d0[i] = y[i]-pb0[i]; d1[i] = ynew[i]-pb1[i]; u0[i] = y[3+i]-vb0[i]; u1[i] = ynew[3+i]-vb1[i]; }
            double vmax = 1.2 * std::max(norm3(u0), norm3(u1));
            double dmin = 0.5 * (norm3(d0) + norm3(d1) - vmax * std::fabs(hs));
            bool near = dmin <= M->rmax() * 1.01 + 1e-3;
            // inside at the step's end: the gravity's solid angle, or the collision mesh's own test
            bool ins = fm.mesh_inside(b) ? near && fm.inside(b, tn, ynew, 0.) : (b == 0 ? omA : omB) > 2.*M_PI;
            if (!near && !ins) continue;
            for (int pass = 0; pass < 2 && fate == ALIVE; pass++) {
                int K = pass == 0 ? std::max(4, (int)std::ceil(std::fabs(hs) / ic.sub_dt)) : 512;
                double tp = t, pp[3];
                { double Rr[9], pbb[3]; fm.pose(b, tp, pbb, nullptr, Rr); double dd[3] = {y[0]-pbb[0], y[1]-pbb[1], y[2]-pbb[2]}; matTvec(Rr, dd, pp); }
                for (int j = 1; j <= K; j++) {
                    double tq = (j == K) ? tn : t + hs * (double)j / K;
                    double yq[6]; herm(t, tn - t, y, f, ynew, fnew, tq, yq);
                    if (j == K) for (int i = 0; i < 6; i++) yq[i] = ynew[i];
                    double Rr[9], pbb[3]; fm.pose(b, tq, pbb, nullptr, Rr);
                    double dd[3] = {yq[0]-pbb[0], yq[1]-pbb[1], yq[2]-pbb[2]};
                    double pq[3]; matTvec(Rr, dd, pq);
                    double s, hit[3];
                    if (M->segment_hit(pp, pq, &s, hit)) {
                        fate = b == 0 ? IMPACT_PRIMARY : IMPACT_SECONDARY;
                        tf = tp + s * (tq - tp);
                        for (int i = 0; i < 3; i++) site[i] = hit[i];
                        break;
                    }
                    tp = tq; pp[0] = pq[0]; pp[1] = pq[1]; pp[2] = pq[2];
                }
                if (!ins) break;   // the fine pass only when the end point is inside
            }
            if (fate == ALIVE && ins) {
                // inside but no crossing found (should not happen): impact at the end point
                fate = b == 0 ? IMPACT_PRIMARY : IMPACT_SECONDARY;
                tf = tn;
                double Rr[9], pbb[3]; fm.pose(b, tn, pbb, nullptr, Rr);
                double dd[3] = {ynew[0]-pbb[0], ynew[1]-pbb[1], ynew[2]-pbb[2]};
                matTvec(Rr, dd, site);
            }
        }
        // escape
        if (fate == ALIVE && norm3(ynew) > ic.r_escape) {
            double a = t, bb = tn;
            for (int it = 0; it < 60; it++) {
                double m = 0.5 * (a + bb), yq[6];
                herm(t, tn - t, y, f, ynew, fnew, m, yq);
                if (norm3(yq) > ic.r_escape) bb = m; else a = m;
            }
            fate = ESCAPE; tf = bb;
        }
        out.n_steps++;
        if (fate != ALIVE) {
            double yq[6];
            if (dir * (tf - tn) >= 0.) { for (int i = 0; i < 6; i++) yq[i] = ynew[i]; tf = tn; }
            else herm(t, tn - t, y, f, ynew, fnew, tf, yq);
            if (dir * (tf - t) > 0.) { out.t.push_back(tf); out.y.insert(out.y.end(), yq, yq + 6); }
            else { out.t.back() = tf; }
            out.fate = fate; out.fate_t = tf;
            for (int i = 0; i < 3; i++) out.site[i] = site[i];
            if (fate == ESCAPE) out.site[0] = out.site[1] = out.site[2] = std::nan("");
            break;
        }
        t = tn;
        for (int i = 0; i < 6; i++) { y[i] = ynew[i]; f[i] = fnew[i]; }
        out.t.push_back(t);
        out.y.insert(out.y.end(), y, y + 6);
        double fac = err > 0. ? std::min(4., std::max(0.2, 0.9 * std::pow(err, -TB.expo))) : 4.;
        if (ic.safe_step) {
            if (hd > 0.) fac = std::min(fac, 0.9 * std::pow(ic.herm_tol / hd, 0.25));
            if (just_rejected) fac = std::min(fac, 1.);
        }
        just_rejected = false;
        if (!last) h = std::min(ic.hmax, std::fabs(hs) * fac);
    }
    if (out.fate == ALIVE) {
        out.fate_t = t;
        out.site[0] = out.site[1] = out.site[2] = std::nan("");
    } else if (out.fate == FAILED) {
        out.fate_t = t;
        out.site[0] = out.site[1] = out.site[2] = std::nan("");
    }
    out.n_eval = nev;
#ifdef _OPENMP
    out.cpu_s = omp_get_wtime() - w0;
#endif
}
}  // namespace

std::vector<ParticleOut> integrate_particles(const ForceModel& fm,
        const std::vector<double>& t0, const std::vector<double>& y0,
        const std::vector<double>& t1, const std::vector<double>& cram,
        const IntegConfig& ic) {
    size_t n = t0.size();
    if (y0.size() != 6*n || t1.size() != n || cram.size() != n)
        throw std::invalid_argument("integrate_particles: sizes of t0 (n), y0 (n x 6), t1 (n), cram (n) disagree");
    double lo = fm.tmin(), hi = fm.tmax();
    for (size_t i = 0; i < n; i++) {
        if (std::min(t0[i], t1[i]) < lo || std::max(t0[i], t1[i]) > hi) throw std::invalid_argument("integrate_particles: particle span outside the tabulated binary/Sun span");
    }
    std::vector<ParticleOut> out(n);
#ifdef _OPENMP
    if (ic.threads > 0) omp_set_num_threads(ic.threads);
#endif
    #pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < (long)n; i++)
        integrate_one(fm, t0[i], &y0[6*i], t1[i], cram[i], ic, out[i]);
    return out;
}

std::vector<ParticleOut> integrate_particles_span(const ForceModel& fm,
        const std::vector<double>& t0, const std::vector<double>& y0,
        const std::vector<double>& tstart, const std::vector<double>& tend,
        const std::vector<double>& cram, const IntegConfig& ic) {
    size_t n = t0.size();
    if (y0.size() != 6*n || tstart.size() != n || tend.size() != n || cram.size() != n)
        throw std::invalid_argument("integrate_particles_span: sizes of t0, y0 (n x 6), tstart, tend, cram disagree");
    double lo = fm.tmin(), hi = fm.tmax();
    for (size_t i = 0; i < n; i++) {
        if (!(tstart[i] <= t0[i] && t0[i] <= tend[i])) throw std::invalid_argument("integrate_particles_span: need tstart <= t0 <= tend");
        if (tstart[i] < lo || tend[i] > hi) throw std::invalid_argument("integrate_particles_span: particle span outside the tabulated binary/Sun span");
    }
    std::vector<ParticleOut> out(n);
#ifdef _OPENMP
    if (ic.threads > 0) omp_set_num_threads(ic.threads);
#endif
    #pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < (long)n; i++) {
        ParticleOut bw, fw;
        integrate_one(fm, t0[i], &y0[6*i], tstart[i], cram[i], ic, bw);
        ParticleOut& o = out[i];
        o.origin = bw.fate; o.origin_t = bw.fate_t;
        for (int k = 0; k < 3; k++) o.origin_site[k] = bw.site[k];
        // backward samples, reversed (the shared start sample once)
        size_t nb = bw.t.size();
        for (size_t j = nb; j-- > 0;) { o.t.push_back(bw.t[j]); o.y.insert(o.y.end(), &bw.y[6*j], &bw.y[6*j] + 6); }
        if (bw.fate == FAILED) {                // starts inside a body: nothing forward either
            o.fate = FAILED; o.fate_t = t0[i];
            o.site[0] = o.site[1] = o.site[2] = std::nan("");
        } else {
            integrate_one(fm, t0[i], &y0[6*i], tend[i], cram[i], ic, fw);
            o.t.insert(o.t.end(), fw.t.begin() + 1, fw.t.end());
            o.y.insert(o.y.end(), fw.y.begin() + 6, fw.y.end());
            o.fate = fw.fate; o.fate_t = fw.fate_t;
            for (int k = 0; k < 3; k++) o.site[k] = fw.site[k];
        }
        o.n_steps = bw.n_steps + fw.n_steps; o.n_reject = bw.n_reject + fw.n_reject; o.n_reject_herm = bw.n_reject_herm + fw.n_reject_herm;
        o.n_eval = bw.n_eval + fw.n_eval; o.cpu_s = bw.cpu_s + fw.cpu_s;
    }
    return out;
}

}  // namespace f2bp
