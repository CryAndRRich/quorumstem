"""StemFrame: the axis x(z), y(z) and the bark radius r(z) of a stem on slabs of 5 cm. Pass A tracks circles up and down
the stem with RANSAC, from the best start near breast height. The axis is a smooth curve through the reliable centres of
pass A; it is pulled weakly to a straight line in dense clouds and strongly to the coarse axis in sparse ones. Pass B
measures the bark radius around this axis as the most frequent point distance, because branches and needles only lie
outside the bark. Above the crown base, where most slabs are no longer reliable, a taper r = a (H - z)^p fitted below it
replaces the measurements. Above 1.3 m the radius cannot grow by more than mono_allow."""
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, uniform_filter
from scipy.sparse.linalg import spsolve

from cloud import axis_at, robust_poly
from config import FRAME


def whittaker(v, w, lam, prior=None, w0=0.0, iters=4):
    """Smooth a series: minimise sum w (x - v)^2 + w0 (x - prior)^2 + lam |D2 x|^2, with Huber weights on the first
    term."""
    n = len(v)
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    pen = lam * (d2.T @ d2)
    w = w / max(w[w > 0].mean(), 1e-12) if (w > 0).any() else w
    v = np.where(w > 0, v, 0.0)
    prior = np.zeros(n) if prior is None else prior
    rw = np.ones(n)
    for _ in range(iters):
        ww = w * rw
        x = spsolve((sparse.diags(ww + w0) + pen).tocsc(), ww * v + w0 * prior)
        res = np.abs(v - x)[w > 0]
        if len(res) == 0:
            break
        s = 1.4826 * np.median(res) + 1e-4
        rw = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(v - x), 1e-9))
    return x


def ring_mode(d, r0):
    """Return the bark radius as the most frequent distance of the points from the axis. A mean would be too large,
    because branches and needles only lie outside the bark."""
    f = FRAME
    bw = max(f["mode_bw"], f["mode_bw_rel"] * r0)
    edges = np.arange(d.min(), d.max() + 2 * f["mode_bin"], f["mode_bin"])
    h = gaussian_filter1d(np.histogram(d, edges)[0].astype(float), bw / f["mode_bin"], mode="constant")
    return float(edges[int(h.argmax())] + f["mode_bin"] / 2)


def ransac(q, rng, rlo, rhi, shift):
    """Find the best circle through the points q (n, 2), given relative to the expected centre. The radius is limited to
    rlo..rhi and the centre to `shift`. Returns (cx, cy, r, number of inliers, covered sectors out of 12) or None."""
    f = FRAME
    sparse_slab = len(q) < f["sparse_n"]
    t = rng.integers(0, len(q), (f["iters"], 3))
    a, b, c = q[t[:, 0]], q[t[:, 1]], q[t[:, 2]]
    d = 2 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1]) + c[:, 0] * (a[:, 1] - b[:, 1]))
    ok = np.abs(d) > 1e-12
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    sa, sb, sc = (a ** 2).sum(1), (b ** 2).sum(1), (c ** 2).sum(1)
    ux = (sa * (b[:, 1] - c[:, 1]) + sb * (c[:, 1] - a[:, 1]) + sc * (a[:, 1] - b[:, 1])) / d
    uy = (sa * (c[:, 0] - b[:, 0]) + sb * (a[:, 0] - c[:, 0]) + sc * (b[:, 0] - a[:, 0])) / d
    r = np.hypot(a[:, 0] - ux, a[:, 1] - uy)
    good = (r >= rlo) & (r <= rhi) & (np.hypot(ux, uy) <= shift)
    if not good.any():
        return None
    ux, uy, r = ux[good], uy[good], r[good]
    tol = np.clip(r * f["tol_rel"][sparse_slab], *f["tol_abs"][sparse_slab])
    dist = np.abs(np.hypot(q[None, :, 0] - ux[:, None], q[None, :, 1] - uy[:, None]) - r[:, None])
    k = int((dist < tol[:, None]).sum(1).argmax())
    inl = q[dist[k] < tol[k]]
    if len(inl) < max(f["min_inl"], f["min_frac"] * len(q)):
        return None
    sec = len(np.unique((np.arctan2(inl[:, 1] - uy[k], inl[:, 0] - ux[k]) + np.pi) // (2 * np.pi / 12)))
    if sec < f["min_sec"]:
        return None
    return ux[k], uy[k], r[k], len(inl), sec


def fit_frame(p, coef, dense, rng):
    """Fit the stem frame to the points p (n, 3). coef is the coarse axis; dense is True for terrestrial clouds. The
    start is the best supported of three candidates: the coarse axis, the densest cell near the ground and the tree top.
    Returns arrays per slab (z, x, y, r, number of points, coverage) and the crown base."""
    f = FRAME
    order = np.argsort(p[:, 2], kind="stable")
    ps = p[order]
    zs_all = ps[:, 2]
    top = float(zs_all[-1])
    zs = np.arange(max(float(zs_all[0]), 0.0) + f["slab"] / 2, top, f["slab"])
    m = len(zs)
    coarse = axis_at(coef, zs)

    def slab(i, centre, reach):
        """Return the points of slab i within `reach` of the centre. In sparse clouds the slab is widened until it holds
        n_min points."""
        half = f["slab"] / 2
        while True:
            i0, i1 = np.searchsorted(zs_all, [zs[i] - half, zs[i] + half])
            q = ps[i0:i1, :2] - centre
            q = q[(q ** 2).sum(1) < reach ** 2]
            if len(q) >= f["n_min"] or half >= f["max_half"]:
                return q
            half += f["slab"] / 2

    def circle(i, centre, reach, rlo, rhi, shift):
        q = slab(i, centre, reach)
        if len(q) < f["n_min"]:
            return None
        if len(q) > f["n_fit"]:
            q = q[rng.choice(len(q), f["n_fit"], replace=False)]
        return ransac(q, rng, rlo, rhi, shift)

    ca = np.zeros((m, 2))
    ra, wa, sa = np.zeros(m), np.zeros(m), np.zeros(m)

    def accept(i, centre, fit):
        ca[i] = centre + fit[:2]
        ra[i] = fit[2]
        wa[i] = fit[4] / 12 * np.sqrt(fit[3])
        sa[i] = fit[4]

    window = np.nonzero((zs >= zs[0] + f["start"][0]) & (zs <= zs[0] + f["start"][1]))[0]
    band = ps[np.searchsorted(zs_all, zs[0] + f["hint_band"][0]):np.searchsorted(zs_all, zs[0] + f["hint_band"][1]), :2]
    hints = [None, ps[zs_all > top - 0.3, :2].mean(0)]
    if len(band) >= f["n_min"]:
        lo = band.min(0)
        cell = ((band - lo) / f["hint_cell"]).astype(int)
        h = uniform_filter(np.bincount(cell[:, 0] * (cell[:, 1].max() + 1) + cell[:, 1],
                                       minlength=(cell[:, 0].max() + 1) * (cell[:, 1].max() + 1))
                           .reshape(cell[:, 0].max() + 1, -1).astype(float), 3, mode="constant")
        hints.append(lo + (np.array(np.unravel_index(h.argmax(), h.shape)) + 0.5) * f["hint_cell"])
    best, best_score = None, 0.0
    for hint in hints:
        fits = [(i, c, circle(i, c, f["reach"], f["rmin"], f["rmax"], f["shift"]))
                for i in window[::f["hint_every"]] for c in [coarse[i] if hint is None else hint]]
        fits = [(i, c, fit) for i, c, fit in fits if fit is not None]
        score = sum(fit[4] * np.sqrt(fit[3]) for _, _, fit in fits)
        if score > best_score:
            best_score, best = score, max(fits, key=lambda x: x[2][4] * np.sqrt(x[2][3]))
    if best is not None:
        i0, c0, fit = best
        accept(i0, c0, fit)
        for step, grow in ((1, f["grow_up"]), (-1, f["grow_down"])):
            c, r, miss = ca[i0].copy(), ra[i0], 0
            i = i0 + step
            while 0 <= i < m and miss < f["max_miss"]:
                fit = circle(i, c, r + f["reach_pad"], f["shrink"] * r, grow * r + 0.005, 0.03 + 0.4 * r)
                if fit is None:
                    miss += 1
                else:
                    accept(i, c, fit)
                    c, r, miss = ca[i].copy(), 0.7 * r + 0.3 * ra[i], 0
                i += step
    idx = np.arange(m)

    def cone(r, last):
        """Replace the radius above slab `last` by a cone that ends at the tree top."""
        r = r.copy()
        r[idx > last] = r[last] * np.clip((top - zs[idx > last]) / max(top - zs[last], 1e-3), 0.02, 1.0)
        return r

    if (wa > 0).sum() < 3:
        axis, rprior, last_a = coarse, np.full(m, f["r_default"]), m - 1
    else:
        last_a = int(np.nonzero(wa)[0][-1])
        rel = sa >= f["rel_sec"]
        wx = wa * (1 + f["rel_boost"] * rel)
        if dense and (wa > 0).sum() >= f["ref_min"]:
            k = wa > 0
            ref, w0 = axis_at(robust_poly(zs[k], ca[k], wx[k], 1), zs), f["w_coarse"]
        else:
            ref, w0 = coarse, f["w_coarse_sparse"]
        axis = np.stack([whittaker(ca[:, j], wx, f["lam_axis"], ref[:, j], w0) for j in (0, 1)], 1)
        dev = axis - ref
        axis = ref + dev * np.minimum(1.0, f["max_dev"] / np.maximum(np.hypot(*dev.T), 1e-9))[:, None]
        rprior = cone(np.clip(whittaker(ra, wa, f["lam_r"], np.full(m, np.median(ra[wa > 0])), f["w_coarse"]),
                              f["rmin"], f["rmax"]), last_a)
    rb, nb, cb = np.zeros(m), np.zeros(m), np.zeros(m)
    for i in range(min(m, last_a + f["pass_b_extra"] + 1)):
        q = slab(i, axis[i], 1.6 * rprior[i] + 0.03)
        if len(q) < f["min_inl"]:
            continue
        d = np.hypot(q[:, 0], q[:, 1])
        ring = (d > 0.6 * rprior[i] - 0.01) & (d < 1.4 * rprior[i] + 0.02)
        if ring.sum() < f["min_inl"]:
            continue
        loc = ring_mode(d[ring], rprior[i])
        near = ring & (np.abs(d - loc) < max(f["mode_tol"], f["mode_rel"] * loc))
        loc = float(d[near].mean()) if near.any() else loc
        rb[i], nb[i] = loc, near.sum()
        cb[i] = len(np.unique((np.arctan2(q[near, 1], q[near, 0]) + np.pi) // (2 * np.pi / 12))) / 12
    wb = np.where(cb >= f["min_sec"] / 12, cb * np.sqrt(nb), 0.0)
    ok = wb > 0
    crown = top
    if ok.sum() >= 3:
        r = np.clip(whittaker(rb, wb, f["lam_r"], rprior, f["w_coarse"]), f["rmin"], f["rmax"])
        good = ok & (cb >= f["rel_sec"] / 12) & (np.abs(rb - r) < f["rel_dev"] * r + 0.005)
        win = int(round(1.0 / f["slab"]))
        frac = np.convolve(good, np.ones(win), "full")[:m] / win
        base = np.nonzero(frac >= 0.5)[0]
        fit_rows = good & (zs >= f["mono_from"])
        if len(base):
            crown = float(zs[base[-1]])
            fit_rows &= zs <= crown
        if fit_rows.sum() >= f["taper_min"] and crown < top - 0.5:
            lx, ly = np.log(top - zs[fit_rows]), np.log(r[fit_rows])
            w = wb[fit_rows]
            pw = float(np.clip(np.polyfit(lx, ly, 1, w=np.sqrt(w))[0], *f["taper_p"]))
            la = np.average(ly - pw * lx, weights=w)
            model = np.exp(la) * np.clip(top - zs, 1e-3, None) ** pw
            ic = int(np.searchsorted(zs, crown))
            r = np.where(zs > crown, model * r[ic] / model[ic], r)
        else:
            r = cone(r, int(np.nonzero(ok)[0][-1]))
    else:
        r = rprior
    mono = np.nonzero(zs > f["mono_from"])[0]
    if len(mono):
        r[mono] = np.minimum(r[mono], np.minimum.accumulate(r[mono]) + f["mono_allow"])
    return {"z": zs, "x": axis[:, 0], "y": axis[:, 1], "r": r, "n": nb, "cov": cb, "crown": crown}
