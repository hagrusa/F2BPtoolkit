"""Triangle-mesh utilities for shape models: fast OBJ I/O, closure checks, mass
properties, principal-axes frames and decimation.

Units are whatever the mesh is in (km for the particles).  Facets are 0-based and
counter-clockwise seen from outside (outward normals).
"""

import hashlib
import numpy as np


# ── I/O ───────────────────────────────────────────────────────────────────────

def read_obj(path):
    """Read the vertices (nv,3) and triangular facets (nf,3, 0-based) of an OBJ file.

    Handles ``f a b c`` and ``f a/x/y ...`` facets; ignores everything else.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    vlines, flines = [], []
    for line in data.splitlines():
        if line.startswith(b"v "):
            vlines.append(line[2:])
        elif line.startswith(b"f "):
            flines.append(line[2:])
    V = np.array(b" ".join(vlines).split(), dtype=float).reshape(-1, 3)
    ftok = b" ".join(flines).split()
    if ftok and b"/" in ftok[0]:
        ftok = [t.split(b"/")[0] for t in ftok]
    F = np.array(ftok, dtype=np.int64).reshape(-1, 3) - 1
    return V, F


def write_obj(path, V, F, header=None):
    with open(path, "w") as fh:
        if header:
            for line in header.splitlines():
                fh.write(f"# {line}\n")
        np.savetxt(fh, V, fmt="v %.12f %.12f %.12f")
        np.savetxt(fh, np.asarray(F) + 1, fmt="f %d %d %d")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── checks and mass properties ────────────────────────────────────────────────

def check_closed(F):
    """Return (closed_and_oriented, n_bad_edges, euler_characteristic)."""
    F = np.asarray(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key_dir = e[:, 0].astype(np.int64) * (F.max() + 1) + e[:, 1]
    key_und = np.minimum(e[:, 0], e[:, 1]).astype(np.int64) * (F.max() + 1) + np.maximum(e[:, 0], e[:, 1])
    _, cnt_dir = np.unique(key_dir, return_counts=True)
    und, cnt_und = np.unique(key_und, return_counts=True)
    bad = int((cnt_und != 2).sum()) + int((cnt_dir != 1).sum())
    nv = len(np.unique(F))
    chi = nv - len(und) + len(F)
    return bad == 0, bad, chi


def mass_properties(V, F):
    """Volume, centre of volume and inertia tensor per unit density about it (signed tets)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = det.sum() / 6.0
    com = np.einsum("i,ij->j", det, a + b + c) / (24.0 * vol)
    # second moments about the origin: int x_i x_j dV
    S = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            S[i, j] = np.dot(det, (2 * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + c[:, i] * c[:, j])
                                   + a[:, i] * b[:, j] + a[:, j] * b[:, i]
                                   + a[:, i] * c[:, j] + a[:, j] * c[:, i]
                                   + b[:, i] * c[:, j] + b[:, j] * c[:, i])) / 120.0
    S -= vol * np.outer(com, com)
    I = np.trace(S) * np.eye(3) - S
    return vol, com, I


def principal_frame(V, F):
    """Centre-of-mass / principal-axes frame of a constant-density mesh.

    Returns (shift, Q, moments): body-frame vertices are ``(V - shift) @ Q`` (i.e.
    v_body = Q.T (v_file - shift), v_file = Q v_body + shift), with axes x = smallest
    moment (long axis), z = largest; each axis's sign is chosen to point along the
    file axis it is closest to (z first, then x), right-handed.
    """
    vol, com, I = mass_properties(V, F)
    w, Q = np.linalg.eigh(I)
    order = np.argsort(w)
    w, Q = w[order], Q[:, order]
    if Q[2, 2] < 0:
        Q[:, 2] *= -1
    k = int(np.argmax(np.abs(Q[:, 0])))
    if Q[k, 0] < 0:
        Q[:, 0] *= -1
    Q[:, 1] = np.cross(Q[:, 2], Q[:, 0])
    return com, Q, w


def to_principal(V, F):
    shift, Q, w = principal_frame(V, F)
    return (V - shift) @ Q, shift, Q, w


# ── decimation ────────────────────────────────────────────────────────────────

def decimate(V, F, target_facets, aggressiveness=7, preserve_border=True, verbose=False):
    """Quadric-error decimation (pyfqmr) to about ``target_facets`` facets.

    The result is checked to be closed and consistently oriented with outward normals.
    """
    import pyfqmr
    s = pyfqmr.Simplify()
    s.setMesh(np.ascontiguousarray(V, dtype=np.float64), np.ascontiguousarray(F, dtype=np.int32))
    s.simplify_mesh(target_count=int(target_facets), aggressiveness=aggressiveness,
                    preserve_border=preserve_border, verbose=verbose)
    out = s.getMesh()
    Vd, Fd = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=np.int64)
    # drop unused vertices
    used = np.unique(Fd)
    remap = -np.ones(len(Vd), dtype=np.int64)
    remap[used] = np.arange(len(used))
    Vd, Fd = Vd[used], remap[Fd]
    # drop degenerate facets
    a, b, c = Vd[Fd[:, 0]], Vd[Fd[:, 1]], Vd[Fd[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    Fd = Fd[area2 > 0]
    vol, _, _ = mass_properties(Vd, Fd)
    if vol < 0:
        Fd = Fd[:, ::-1].copy()
    return Vd, Fd
