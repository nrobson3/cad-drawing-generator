"""Hidden-line orthographic / axonometric renderer for tube + slab models.

Outline candidates:
  tube  -> boundary of (projected centreline buffered by r)  [exact tube silhouette]
  slab  -> top outline, bottom outline, projected convex hull
  mark  -> the polyline itself
Each candidate is resampled finely; every sample is ray-tested against all
capsules (tube segments) and slab triangles. Hidden samples are dropped.
"""
import numpy as np
from shapely.geometry import LineString, Point, MultiPoint, Polygon
from shapely.ops import unary_union

STEP = 0.004          # sample spacing along outlines (model inches)
EPS_D = 0.006         # depth tolerance
RHO_K = 0.97          # a capsule only occludes inside 97 % of its radius
CELL = 0.35

VIEWS = {
    'front':  ((0, -1, 0), (0, 0, 1)),
    'back':   ((0, 1, 0), (0, 0, 1)),
    'top':    ((0, 0, 1), (0, 1, 0)),
    'bottom': ((0, 0, -1), (0, -1, 0)),
    'left':   ((-1, 0, 0), (0, 0, 1)),
    'right':  ((1, 0, 0), (0, 0, 1)),
    'persp':  ((-0.70, -1.0, 0.62), (0, 0, 1)),
}


def basis(name):
    c, up = VIEWS[name]
    c = np.array(c, float); c /= np.linalg.norm(c)
    fwd = -c
    right = np.cross(fwd, np.array(up, float)); right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    return right, upv, fwd


def proj(P, B):
    right, upv, fwd = B
    P = np.atleast_2d(P)
    return np.c_[P @ right, P @ upv], P @ fwd


def resample(xy, d, closed, step=STEP):
    if closed:
        xy = np.vstack([xy, xy[:1]]); d = np.r_[d, d[:1]]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 1e-9:
        return xy[:1], d[:1]
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])], np.interp(t, s, d)


class Scene:
    def __init__(self, tubes, slabs, marks, hulls=()):
        self.tubes, self.slabs, self.marks = tubes, slabs, marks
        self.hulls = [dict(h, **hull3d(h['pts'])) for h in hulls]

    # ---------- occluders ----------
    def _occluders(self, B):
        caps = []   # (ax, ay, bx, by, da, db, r, open0, open1, e0x, e0y, n0x, n0y, e1x, e1y, n1x, n1y)
        for t in self.tubes:
            xy, d = proj(t['pl'], B)
            n = len(xy)
            # flat-cut ends: nothing past the end plane belongs to this tube (half-planes in 2D)
            ends = []
            for e, nb in ((0, 1), (n - 1, n - 2)):
                tan3 = t['pl'][e] - t['pl'][nb]
                tan3 = tan3 / max(np.linalg.norm(tan3), 1e-12)
                out2 = np.array([tan3 @ B[0], tan3 @ B[1]])
                if t.get('cap') == 'round' or np.linalg.norm(out2) < 0.5:
                    out2 = np.zeros(2)            # end-on or round: no cut
                ends += [xy[e, 0], xy[e, 1], out2[0], out2[1]]
            # the end cut only applies to segments close to that end (a curved tube can wrap
            # back across the end plane further along)
            s3 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t['pl'], axis=0), axis=1))]
            reach = 2.5 * t['r']
            for i in range(n - 1):
                near0 = s3[i] < reach
                near1 = s3[-1] - s3[i + 1] < reach
                caps.append((xy[i, 0], xy[i, 1], xy[i + 1, 0], xy[i + 1, 1], d[i], d[i + 1], t['r'],
                             near0, near1, *ends))
        caps = np.array(caps, float) if caps else np.zeros((0, 17))
        tri2 = [self._slab_tris(s, B) for s in self.slabs] + [self._hull_tris(h, B) for h in self.hulls]
        tri2 = np.vstack(tri2) if tri2 else np.zeros((0, 9))
        return caps, tri2

    @staticmethod
    def _hull_tris(h, B):
        P = h['pts']
        out = []
        for a, b, c in h['tris']:
            xy, d = proj(P[[a, b, c]], B)
            out.append(np.r_[xy.ravel(), d])
        return np.array(out)

    @staticmethod
    def _slab_tris(s, B):
        poly = s['poly']
        top = np.c_[poly, np.full(len(poly), s['z1'])]
        bot = np.c_[poly, np.full(len(poly), s['z0'])]
        cen_t = np.r_[poly.mean(0), s['z1']]
        cen_b = np.r_[poly.mean(0), s['z0']]
        m = len(poly)
        tris = []
        for i in range(m):
            j = (i + 1) % m
            tris += [(cen_t, top[i], top[j]), (cen_b, bot[i], bot[j]),
                     (top[i], top[j], bot[j]), (top[i], bot[j], bot[i])]
        out = []
        for a, b, c in tris:
            xy, d = proj(np.array([a, b, c]), B)
            out.append(np.r_[xy.ravel(), d])
        return np.array(out)

    def _grid(self, caps, tri2):
        g = {}
        def add(key, kind, i):
            g.setdefault(key, []).append((kind, i))
        for i, c in enumerate(caps):
            r = c[6]
            x0, x1 = min(c[0], c[2]) - r, max(c[0], c[2]) + r
            y0, y1 = min(c[1], c[3]) - r, max(c[1], c[3]) + r
            for gx in range(int(np.floor(x0 / CELL)), int(np.floor(x1 / CELL)) + 1):
                for gy in range(int(np.floor(y0 / CELL)), int(np.floor(y1 / CELL)) + 1):
                    add((gx, gy), 0, i)
        for i, t in enumerate(tri2):
            xs, ys = t[0:6:2], t[1:6:2]
            for gx in range(int(np.floor(xs.min() / CELL)), int(np.floor(xs.max() / CELL)) + 1):
                for gy in range(int(np.floor(ys.min() / CELL)), int(np.floor(ys.max() / CELL)) + 1):
                    add((gx, gy), 1, i)
        return g

    @staticmethod
    def _front_caps(P, C):
        """front-surface depth of each capsule (cols) at each point (rows); inf if no hit."""
        ax, ay, bx, by, da, db, r, o0, o1, e0x, e0y, n0x, n0y, e1x, e1y, n1x, n1y =             [C[:, k][None, :] for k in range(17)]
        px, py = P[:, :1], P[:, 1:2]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        t = np.where(L2 > 1e-14, ((px - ax) * vx + (py - ay) * vy) / np.where(L2 > 1e-14, L2, 1), 0.0)
        # open ends: a chain's free end is a flat cut, not a hemisphere
        valid = np.ones_like(t, dtype=bool)
        beyond0 = ((px - e0x) * n0x + (py - e0y) * n0y > 1e-9) & (o0 > 0)
        beyond1 = ((px - e1x) * n1x + (py - e1y) * n1y > 1e-9) & (o1 > 0)
        valid &= ~beyond0 & ~beyond1
        tc = np.clip(t, 0, 1)
        qx, qy = ax + tc * vx, ay + tc * vy
        rho2 = (px - qx) ** 2 + (py - qy) ** 2
        rr = (RHO_K * r) ** 2
        hit = valid & (rho2 < rr)
        dc = da + tc * (db - da) - np.sqrt(np.clip(r * r - rho2, 0, None))
        return np.where(hit, dc, np.inf)

    @staticmethod
    def _front_tris(P, Tm):
        x1, y1, x2, y2, x3, y3, d1, d2, d3 = [Tm[:, k][None, :] for k in range(9)]
        px, py = P[:, :1], P[:, 1:2]
        den = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        ok = np.abs(den) > 1e-14
        den = np.where(ok, den, 1)
        l1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / den
        l2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / den
        l3 = 1 - l1 - l2
        e = -1e-9
        hit = ok & (l1 > e) & (l2 > e) & (l3 > e)
        return np.where(hit, l1 * d1 + l2 * d2 + l3 * d3, np.inf)

    def _front_depth(self, P, caps, tri2, grid):
        out = np.full(len(P), np.inf)
        keys = np.floor(P / CELL).astype(int)
        order = {}
        for i, k in enumerate(map(tuple, keys)):
            order.setdefault(k, []).append(i)
        for k, idx in order.items():
            items = grid.get(k, [])
            if not items:
                continue
            idx = np.array(idx)
            pts = P[idx]
            ci = [i for kind, i in items if kind == 0]
            ti = [i for kind, i in items if kind == 1]
            best = np.full(len(idx), np.inf)
            if ci:
                best = np.minimum(best, self._front_caps(pts, caps[ci]).min(1))
            if ti:
                best = np.minimum(best, self._front_tris(pts, tri2[ti]).min(1))
            out[idx] = best
        return out

    # ---------- candidates ----------
    def _candidates(self, B):
        fwd = B[2]
        cands = []   # (xy, depth, closed)
        for t in self.tubes:
            pl = t['pl']
            xy, d = proj(pl, B)
            r = t['r']
            if np.linalg.norm(xy.max(0) - xy.min(0)) < 1e-6:
                shape = Point(xy[0]).buffer(r, quad_segs=24)
            else:
                # drop duplicate 2D points so shapely keeps the line valid
                keep = [0]
                for i in range(1, len(xy)):
                    if np.linalg.norm(xy[i] - xy[keep[-1]]) > 1e-7:
                        keep.append(i)
                xy2 = xy[keep]
                shape = LineString(xy2).buffer(r, quad_segs=24, cap_style='flat') if len(xy2) > 1 \
                    else Point(xy2[0]).buffer(r, quad_segs=24)
                # round silhouette where the tube end points along the view (end-on wire)
                for end, nb in ((0, 1), (-1, -2)):
                    tan = pl[end] - pl[nb]
                    tan /= np.linalg.norm(tan)
                    if abs(tan @ fwd) > 0.5:
                        shape = shape.union(Point(xy[end]).buffer(r, quad_segs=24))
            # depth of silhouette points: nearest-front centreline point within reach
            dense_xy, dense_d = resample(xy, d, False, step=0.01)
            polys = [shape] if shape.geom_type == 'Polygon' else list(shape.geoms)
            for poly in polys:
                for ring in [poly.exterior, *poly.interiors]:
                    rxy = np.array(ring.coords)
                    rxy, _ = resample(rxy, np.zeros(len(rxy)), False)
                    dd = np.full(len(rxy), np.inf)
                    for i0 in range(0, len(rxy), 2000):
                        blk = rxy[i0:i0 + 2000]
                        dist2 = ((blk[:, None, :] - dense_xy[None, :, :]) ** 2).sum(-1)
                        # the generating centreline point is the nearest one (silhouette sits
                        # exactly r from it); other nearby parts of the same wire must not lend
                        # their depth
                        dmin = dist2.min(1, keepdims=True)
                        near = (dist2 < (r * 1.08) ** 2) & (np.sqrt(dist2) <= np.sqrt(dmin) + 0.02 * r)
                        dep = np.where(near, dense_d[None, :], np.inf).min(1)
                        dd[i0:i0 + 2000] = dep
                    dd[~np.isfinite(dd)] = dd[np.isfinite(dd)].max()
                    # drop the buffer's straight cap chords: a flat-cut end is drawn as its
                    # true end-face ellipse instead (added below)
                    if t.get('cap') != 'round':
                        for e, nb in ((0, 1), (-1, -2)):
                            tan2 = xy[e] - xy[nb]
                            nt = np.linalg.norm(tan2)
                            tan3 = pl[e] - pl[nb]
                            tan3 = tan3 / np.linalg.norm(tan3)
                            if nt < 1e-9 or abs(tan3 @ fwd) > 0.5:
                                continue
                            tan2 = tan2 / nt
                            on_cap = (np.abs((rxy - xy[e]) @ tan2) < 2e-4) &                                      (np.linalg.norm(rxy - xy[e], axis=1) <= r * 1.001)
                            dd = np.where(on_cap, np.nan, dd)
                    cands.append((rxy, dd))
            if t.get('cap') != 'round':
                for e, nb in ((0, 1), (-1, -2)):
                    tan3 = pl[e] - pl[nb]
                    tan3 = tan3 / np.linalg.norm(tan3)
                    a = np.cross(tan3, [0, 0, 1.0])
                    if np.linalg.norm(a) < 1e-6:
                        a = np.cross(tan3, [1.0, 0, 0])
                    a /= np.linalg.norm(a)
                    b = np.cross(tan3, a)
                    th = np.linspace(0, 2 * np.pi, 97)
                    ring3 = pl[e] + r * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b)
                    exy, ed = proj(ring3, B)
                    exy, ed = resample(exy, ed, False)
                    cands.append((exy, ed))
        for s in self.slabs:
            poly = s['poly']
            for z in (s['z0'], s['z1']):
                P3 = np.c_[poly, np.full(len(poly), z)]
                xy, d = proj(P3, B)
                xy, d = resample(xy, d, True)
                cands.append((xy, d))
            P3 = np.r_[np.c_[poly, np.full(len(poly), s['z0'])], np.c_[poly, np.full(len(poly), s['z1'])]]
            xy, d = proj(P3, B)
            hull = MultiPoint(xy).convex_hull
            if hull.geom_type == 'Polygon':
                hxy = np.array(hull.exterior.coords)
                hxy, _ = resample(hxy, np.zeros(len(hxy)), False)
                c = np.array(hull.centroid.coords[0])
                cands.append((hxy, s, c))          # depth resolved by ray cast on this slab
        for h in self.hulls:
            P = h['pts']
            for i, j in h['creases']:
                xy, d = proj(np.array([P[i], P[j]]), B)
                xy, d = resample(xy, d, False)
                cands.append((xy, d))
            xy, _ = proj(P, B)
            hull = MultiPoint(xy).convex_hull
            if hull.geom_type == 'Polygon':
                hxy = np.array(hull.exterior.coords)
                hxy, _ = resample(hxy, np.zeros(len(hxy)), False)
                cands.append((hxy, h, np.array(hull.centroid.coords[0])))
        for mk in self.marks:
            xy, d = proj(mk, B)
            xy, d = resample(xy, d, True)
            cands.append((xy, d))
        return cands

    def render(self, name):
        B = basis(name)
        caps, tri2 = self._occluders(B)
        grid = self._grid(caps, tri2)
        lines = []
        for cand in self._candidates(B):
            xy = cand[0]
            if len(cand) == 3:     # hull silhouette: depth from a ray slightly inside
                c = cand[2]
                inward = c - xy
                n = np.linalg.norm(inward, axis=1, keepdims=True)
                probe = xy + inward / np.where(n > 0, n, 1) * 2e-4
                own = self._hull_tris(cand[1], B) if 'tris' in cand[1] else self._slab_tris(cand[1], B)
                d = self._front_tris(probe, own).min(1)
            else:
                d = cand[1]
            front = self._front_depth(xy, caps, tri2, grid)
            vis = np.isfinite(d) & ~(front < d - EPS_D)
            # split into visible runs
            run = []
            for p, v in zip(xy, vis):
                if v:
                    run.append(p)
                else:
                    if len(run) > 1:
                        lines.append(np.array(run))
                    run = []
            if len(run) > 1:
                lines.append(np.array(run))
        return lines


def hull3d(P, crease_deg=25.0):
    """Brute-force convex hull of a small point set. Returns triangles (outward) and the
    crease edges: hull-polygon edges whose two faces meet at more than crease_deg."""
    P = np.asarray(P, float)
    n = len(P)
    scale = np.ptp(P, axis=0).max()
    eps = 1e-7 * max(scale, 1e-9)
    planes = {}
    idx = np.array([(i, j, k) for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)])
    A, Bp, C = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
    N = np.cross(Bp - A, C - A)
    L = np.linalg.norm(N, axis=1)
    ok = L > 1e-10 * max(scale, 1e-9) ** 2
    idx, A, N, L = idx[ok], A[ok], N[ok], L[ok]
    N = N / L[:, None]
    dist = (P[None, :, :] - A[:, None, :]) @ np.ones(3)  # placeholder shape
    dist = np.einsum('tpk,tk->tp', P[None, :, :] - A[:, None, :], N)
    pos = (dist > eps).any(1)
    neg = (dist < -eps).any(1)
    face = ~(pos & neg)
    for t in np.where(face)[0]:
        nrm = N[t] if not pos[t] else -N[t]
        off = nrm @ A[t]
        key = (round(nrm[0], 5), round(nrm[1], 5), round(nrm[2], 5), round(off, 6))
        g = planes.setdefault(key, dict(n=nrm, pts=set()))
        g['pts'].update(idx[t].tolist())
    tris, edges = [], {}
    for key, g in planes.items():
        ids = sorted(g['pts'])
        nrm = g['n']
        # order the plane's points around their centroid
        c = P[ids].mean(0)
        u = P[ids[0]] - c
        if np.linalg.norm(u) < 1e-12:
            u = P[ids[1]] - c
        u /= np.linalg.norm(u)
        v = np.cross(nrm, u)
        ang = np.arctan2((P[ids] - c) @ v, (P[ids] - c) @ u)
        ring = [ids[i] for i in np.argsort(ang)]
        # drop collinear interior points of the ring
        for a in range(1, len(ring) - 1):
            tris.append((ring[0], ring[a], ring[a + 1]))
        for a in range(len(ring)):
            e = tuple(sorted((ring[a], ring[(a + 1) % len(ring)])))
            edges.setdefault(e, []).append(nrm)
    creases = []
    for e, ns in edges.items():
        if len(ns) >= 2:
            cosang = np.clip(ns[0] @ ns[1], -1, 1)
            if np.degrees(np.arccos(cosang)) > crease_deg:
                creases.append(e)
        else:
            creases.append(e)
    return dict(tris=tris, creases=creases)


def simplify(lines, tol=0.0008):
    out = []
    for l in lines:
        ls = LineString(l).simplify(tol)
        if ls.length > 0.003:
            out.append(np.array(ls.coords))
    return out
