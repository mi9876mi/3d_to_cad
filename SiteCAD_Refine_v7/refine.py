"""Refine VLM equipment proposals on the Local metric height rasters (v7).

Geometry is always derived from measured elevations. Image edges only break
ties between supported fits. The original proposal is the explicit fallback.
"""
from pathlib import Path
import cv2 as cv
import numpy as np
from image_io import load_image, save_image
from tray_refine import fit_tray, geometry as tray_geometry, _iou as _convex_iou
from layout import read, contour_box, overlap, close_depth_gaps
from surface_edges import axes, outlines, measured_edges, step_surface, length_only, yaw

UNITS = {"CAB", "BOX", "AC"}
DECKS = {"BASE", "BASE_EST", "EST", "PAD", "STEP", "COVER"}
TARGETS = UNITS | DECKS | {"BANK", "ROOM", "TRAY"}


def dimensions(p):
    return sorted(cv.minAreaRect(np.float32(p))[1], reverse=True)


def _area(p):
    return abs(cv.contourArea(np.float32(p)))


def _mask(shape, p):
    return cv.fillConvexPoly(np.zeros(shape, np.uint8), np.int32(np.rint(p)), 1).astype(bool)


def _sample(img, pts):
    x, y = np.rint(pts).astype(int).T
    ok = (x >= 0) & (y >= 0) & (x < img.shape[1]) & (y < img.shape[0])
    values = np.full(len(x), np.nan)
    values[ok] = img[y[ok], x[ok]]
    return values


# Special cases use metric limits and additional evidence. No tolerance is
# applied to final CAD coordinates, including when replaying a saved proposal.
WALL_TOL_M = 0.05
PARTIAL_MIN = 0.35


def _wall_inset(fit, raw, wh, *, diagnostic=None):
    """Fit a rectangular end against one wall, independently of the model label.

    The *measured* wall contact is what matters. The original model box
    identifies the target, but its distance from the fence is not a survey.
    """
    fit = np.asarray(fit, float)
    raw = np.asarray(raw, float)
    wh = np.asarray(wh, float)
    info = diagnostic if diagnostic is not None else {}

    def refuse(why):
        info["wall_reason"] = why
        return None, None

    over = np.r_[-fit.min(0), fit.max(0) - wh]
    outside = np.flatnonzero(over > 1e-9)
    touching = not len(outside)
    if touching:
        outside = np.flatnonzero(over >= -1e-9)
        if len(outside) != 1:
            return np.clip(fit, 0, wh), None
    if len(outside) != 1:
        return refuse("候选跨越多面围墙")
    if over.max() > WALL_TOL_M + 1e-9:
        return refuse("越界 %.2f cm，超过 %.0f cm 收边上限" % (100 * over.max(), 100 * WALL_TOL_M))
    wall = int(outside[0])
    axis, sign = wall % 2, 1 if wall < 2 else -1
    boundary = 0.0 if sign == 1 else wh[axis]
    a = int(np.argmin(sign * (fit[:, axis] + np.roll(fit[:, axis], -1))))
    b = (a + 1) % 4
    near = [a, b]
    far = [(a - 1) % 4, (b + 1) % 4]
    normal = fit[far[0]] - fit[a]
    projected = sign * normal[axis]
    if touching and max(abs(fit[near, axis] - boundary)) > 1e-8:
        # Just one inside corner meets the wall. No change is needed.
        return np.clip(fit, 0, wh), None
    if projected < 1e-6 or projected < np.cos(np.radians(6)) * np.linalg.norm(normal):
        return refuse("候选斜穿墙线，无法按贴墙边校正")
    depth = max(0.0, float(over[wall]))
    if depth / projected > 0.10 + 1e-9:
        return refuse("收边将损失超过 10% 的进深")
    # Axis-constrained least squares for a near-parallel contact. Both
    # wall-side vertices coincide with the wall. Do not skew the rectangle.
    snapped = fit.copy()
    snapped[near, axis] = boundary
    snapped[far, axis] = fit[far, axis].mean()
    for i, j in zip(near, far):
        snapped[[i, j], 1 - axis] = fit[[i, j], 1 - axis].mean()
    can_align = (
        np.max(abs(fit[near, axis] - boundary)) <= WALL_TOL_M + 1e-9
        and np.max(abs(snapped - fit)) <= WALL_TOL_M + 1e-9
        and np.all(snapped >= -1e-9)
        and np.all(snapped <= wh + 1e-9)
    )
    if can_align:
        result = snapped
    else:
        # Preserve the measured direction for a more oblique end.
        result = fit.copy()
        result[near] += normal * (depth / projected)
    if np.any(result < -1e-9) or np.any(result > wh + 1e-9):
        return refuse("校正后轮廓仍在墙外")
    result = np.clip(result, 0, wh)
    iou = _convex_iou(raw, result)
    covered = _coverage(iou, _area(raw), _area(result))
    info.update(wall_iou=iou, wall_coverage=covered)
    # A two-axis offset can lower IoU even when the proposed centre is
    # in the central half of the measured surface. Check both dimensions
    # separately. A much larger box requires real overlap, not proximity.
    relative_shift = np.abs(raw.mean(0) - result.mean(0)) / np.maximum(np.ptp(result, axis=0), 1e-8)
    info["relative_center_shift"] = relative_shift
    if iou < 0.235 or (iou < 0.48 and covered < 0.70 and np.max(relative_shift) > 0.25):
        return refuse("贴墙候选与提议框覆盖不足（IoU %.3f，较小框覆盖 %.1f%%）" % (iou, 100 * covered))
    return (
        result,
        dict(
            wall=("左", "下", "右", "上")[wall],
            edge=a,
            overrun_m=depth,
            original_xy=fit,
            raw_gap_m=float(min((raw[:, axis] - boundary) * sign)),
            full_contact=bool(can_align),
            corrected_iou=iou,
            smaller_coverage=covered,
        ),
    )


def _slab_rim(H, p, coeff):
    """Test visible border strips separately from the obstructed interior."""
    center = p.mean(0)
    y, x = np.nonzero(_mask(H.shape, p))
    expected = (np.column_stack([x, y]) - center) * 0.01
    residual = H[y, x] - (expected * coeff[:2]).sum(1) - coeff[2]
    # A ring enclosing measured lower ground is not an occluded slab.
    below = float(np.mean(residual < -0.067))
    support = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        normal = (a + b) * 0.5 - center
        normal /= max(np.linalg.norm(normal), 1e-9)
        edge = a + (b - a) * np.linspace(0.06, 0.94, 40)[:, None]
        coords = edge[None] - np.array([2, 4, 7, 10, 13])[:, None, None] * normal
        vals = _sample(H, coords.reshape(-1, 2)).reshape(5, -1)
        pred = ((coords - center) * coeff[:2]).sum(-1) * 0.01 + coeff[2]
        support.append(float(np.mean((np.abs(vals - pred) < 0.067).sum(0) >= 2)))
    return np.asarray(support), below


def _tower_reference(tower, winner):
    """Use a circular pole's centre, never samples on its rim as individual legs."""
    points = np.asarray(tower["xy"], dtype=float)
    poly = np.float32(winner["xy"])
    base_center = poly.mean(0).astype(float)
    short = min(winner["size_m"])
    pole = tower.get("kind") == "monopole" or len(points) > 4
    axis = points.mean(0)
    dist = float(np.linalg.norm(axis - base_center))
    clearance = float(cv.pointPolygonTest(poly, tuple(map(float, axis)), True))
    limit = min(0.10, 0.14 * short)
    whole = winner["proposal_iou"] >= 0.70 and short >= 1.0
    whole_limit = min(0.22, 0.12 * short)
    check = dict(
        mode="monopole" if pole else "legs",
        center_distance_m=dist,
        center_clearance_m=clearance,
        center_limit_m=whole_limit if whole else limit,
        candidate_xy=winner["xy"],
        proposal_iou=winner["proposal_iou"],
        inside=winner["inside"],
    )
    if pole:
        # The measured pole envelope can include a flange, cables or brackets.
        # Only the axis is the support point. Keep the measured pad edges.
        if clearance < 0.25 * short or dist > check["center_limit_m"]:
            return None, check
        return ("塔心" if dist <= limit else "单管塔塔心"), check
    nearest = float(np.min(np.linalg.norm(points - base_center, axis=1)))
    check["nearest_vertex_m"] = nearest
    if nearest <= limit:
        return "塔脚", check
    if whole and dist <= whole_limit and len(points) >= 3:
        if all(cv.pointPolygonTest(poly, tuple(map(float, leg)), True) >= 0.04 for leg in points):
            return "多塔脚共用基础", check
    return None, check


def _footing_anchor(tower, winner):
    return _tower_reference(tower, winner)[0]


def _plane(H, p, level, low, partial=False):
    """RANSAC in metres. Use independent, measured pixels for the final score."""
    y, x = np.nonzero(_mask(H.shape, p))
    if len(x) < 90:
        return None
    values = H[y, x]
    near = np.isfinite(values) & (np.abs(values - level) < (0.11 if low else 0.18))
    if near.sum() < max(75, 0.34 * len(values)):
        return None
    q = np.column_stack([x, y]) - p.mean(0)
    A = np.column_stack([q * 0.01, np.ones(len(q))])
    idx = np.flatnonzero(near)
    rng = np.random.default_rng(312)
    if len(idx) > 1050:
        idx = rng.choice(idx, 1050, replace=False)
    samples = rng.choice(idx, size=(32, 3))
    good = np.abs(np.linalg.det(A[samples])) > 0.002
    planes = [np.array([0.0, 0.0, level])]
    if good.any():
        sub = samples[good]
        coef = np.linalg.solve(A[sub], values[sub][..., None])[..., 0]
        planes.extend(coef[np.linalg.norm(coef[:, :2], axis=1) < (0.16 if low else 0.32)])
    tol = 0.038 if low else 0.062
    err = np.abs(A[idx] @ np.asarray(planes).T - values[idx, None])
    model = planes[int(np.argmin(np.minimum(err, tol).sum(0)))]
    keep = idx[np.abs(A[idx] @ model - values[idx]) < tol]
    if len(keep) < 0.5 * len(idx):
        return None
    coeff = np.linalg.lstsq(A[keep], values[keep], rcond=None)[0]
    if np.linalg.norm(coeff[:2]) > (0.17 if low else 0.34):
        return None
    residual = np.abs((A * coeff).sum(1) - values)
    inside = np.mean(residual < (0.067 if low else 0.105))
    minimum = (PARTIAL_MIN if partial else 0.39) if low else 0.56
    if inside < minimum:
        return None
    return coeff, float(inside)


def _sides(H, texture, p, coeff, low, bank_cut=None):
    """Require repeated supported sides. Neither holes nor shadows are drops."""
    hits = []
    drops = []
    texture_votes = []
    center = p.mean(0)
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        n = (a + b) * 0.5 - center
        n /= max(1e-8, np.linalg.norm(n))
        t = np.linspace(0.1, 0.9, 38)
        edge = a + (b - a) * t[:, None]
        # Samples across the face, with several offsets for smoothed mesh edges.
        offsets = np.array([-7.0, -4.0, -2.0, 2.0, 4.0, 7.0, 11.0, 16.0])
        coords = edge[None] + offsets[:, None, None] * n
        z = _sample(H, coords.reshape(-1, 2)).reshape(len(offsets), -1)
        predicted = ((coords - center) * coeff[:2]).sum(-1) * 0.01 + coeff[2]
        dz = z - predicted
        supported = (np.abs(dz[:3]) < (0.067 if low else 0.11)).any(0)
        outside = dz[3:]
        delta = 0.048 if low else 0.13
        drop = ((outside < -delta) & np.isfinite(outside)).sum(0) >= 2
        barrier = ((outside > delta) & np.isfinite(outside)).sum(0) >= 2
        if bank_cut is not None:
            # A stepped lid need not belong to the dominant plane, but the
            # *outer* edge of a connected row must fall below the same cut.
            supported = (z[:3] > bank_cut).any(0)
            drop = (z[3:] < bank_cut).sum(0) >= 2
            barrier = np.zeros_like(drop)
        # An adjacent taller cabinet can explain one edge, never all four.
        hits.append(float(np.mean(supported & (drop | barrier))))
        drops.append(float(np.mean(supported & drop)))
        signals = _sample(texture, (edge[None] + np.arange(-4, 5)[:, None, None] * n).reshape(-1, 2))
        texture_votes.append(
            float(np.mean((signals.reshape(9, -1) > 0).any(0) & supported & (drop | barrier)))
        )
    return np.asarray(hits), np.asarray(drops), np.asarray(texture_votes)


def _levels(z, mask, low):
    """Independent modes inside the proposal, including small roofs on a slab."""
    a = z[mask & np.isfinite(z)]
    if len(a) < 70:
        return []
    bins = np.arange(-0.02, 4.55, 0.02)
    mass = np.histogram(a, bins)[0].astype(float)
    mass = np.convolve(mass, [1, 2, 3, 2, 1], mode="same")
    modes = []
    for _ in range(5):
        i = mass.argmax()
        if mass[i] < max(100, 0.07 * len(a)):
            break
        v = bins[i] + 0.01
        cluster = a[np.abs(a - v) < (0.052 if low else 0.09)]
        if len(cluster) >= 55:
            modes.append(float(np.median(cluster)))
        mass[np.abs(bins[:-1] - bins[i]) < (0.10 if low else 0.17)] = 0
    return modes


def _contours(z, rough, kind, retry=False):
    """Fit rotated rectangles to the interior plane and recover eroded margins."""
    low = kind in DECKS
    if low:
        lower = 0.025
    elif kind == "CAB":
        lower = 0.42
    else:
        lower = 0.22
    valid = (z > lower) & (z < (1.36 if low else 4.3))
    core = _mask(z.shape, rough) & valid
    levels = _levels(z, core, low)
    if retry:
        # A large proposal can be dominated by ground or a lower deck.
        # Add the highest modes without using elevations outside the proposal.
        if core.any():
            upper = core & (z >= np.percentile(z[core], 77))
            for level in _levels(z, upper, low):
                if all(abs(level - v) > (0.05 if low else 0.09) for v in levels):
                    levels.append(level)
    if not levels:
        return
    compact = kind in ("AC", "BOX", "STEP", "COVER")
    # Different supports for small boxes, normal cabinets and occluded tops.
    scales = [(3, 11), (1, 7), (0, 7)] if compact else [(4, 19), (2, 11), (0, 9)]
    if retry and kind == "BANK":
        # Opening can sever a narrow connection near a wall.
        scales.append((0, 1))
    for margin, opening in scales:
        k = np.ones((2 * margin + 1,) * 2, np.uint8)
        flat = valid & (cv.dilate(z, k) - cv.erode(z, k) < (0.085 if low else 0.12))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (opening, opening))
        for level in levels:
            tolerance = 0.065 if low else 0.106
            surface = flat & (np.abs(z - level) < tolerance)
            if np.count_nonzero(surface & core) < 60:
                continue
            clean = cv.morphologyEx(np.uint8(surface), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            clean = cv.morphologyEx(clean, cv.MORPH_OPEN, kernel)
            # RETR_LIST also finds a roof encircled by a similarly tall surface.
            for c in cv.findContours(clean, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
                x, y, w, h = cv.boundingRect(c)
                if min(w, h) < 8 or cv.contourArea(c) < 80:
                    continue
                if x <= 0 or y <= 0 or x + w >= z.shape[1] or y + h >= z.shape[0]:
                    continue
                if not core[y : y + h, x : x + w].any():
                    continue
                p = contour_box(c, margin)
                if _area(p) > 0:
                    yield p, level, margin


# Only retry classes whose footprint is defined by an equipment top or a slab.
# Footings still need tower-leg registration. Steps and covers stay conservative.
SLABS = {"BASE", "BASE_EST"}
UPPER = UNITS | {"BANK", "ROOM"}
RETRY = UPPER | SLABS


def _coverage(iou, a, b):
    """Fraction of the smaller polygon covered, robust to oversized proposals."""
    return min(1.0, iou * (a + b) / max(1.0e-8, (1.0 + iou) * min(a, b)))


def _retry_limit(kind, dims):
    # Allow larger displacement along the length of a long row, but never
    # search the entire station. A separate overlap requirement applies.
    cap = 0.85 if kind in UNITS else 1.40
    return float(np.clip(0.18 + 0.30 * dims[0] + 0.16 * dims[1], 0.45, cap))


def _bank_envelopes(H, rough, levels):
    """A connected, raised rectangular footprint can span stepped bank lids."""
    core = _mask(H.shape, rough)
    for level in levels:
        cut = max(0.70, 0.55 * level)
        if cut >= level - 0.12:
            continue
        elevated = np.uint8(H > cut)
        for c in cv.findContours(elevated, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
            x, y, w, h = cv.boundingRect(c)
            if min(w, h) < 12 or x < 1 or y < 1 or x + w >= H.shape[1] or y + h >= H.shape[0]:
                continue
            if not core[y : y + h, x : x + w].any() or cv.contourArea(c) < 0.78 * np.prod(
                cv.minAreaRect(c)[1]
            ):
                continue
            p = contour_box(c)
            mask = _mask(H.shape, p)
            if (mask & core).sum() < 75 or np.mean(elevated[mask]) < 0.88:
                continue
            yield p, level, 0


def _failure(stats):
    if not stats:
        return "没有与原框相交的闭合顶面"
    return "、".join(sorted(stats, key=stats.get, reverse=True)[:3])


class Refiner:
    def __init__(self, work, frame, photo_root=None):
        self.work = Path(work)
        self.frame = frame
        self.root = Path(photo_root) if photo_root else None
        self.wh = np.array([frame["width_m"], frame["height_m"]])
        self.origin = np.asarray(frame["uv_at_pixel_0"]) - frame["cad_origin_uv"]
        self.step = np.asarray(frame["metres_per_pixel"], float)
        self._maps = {}
        self._photos = None

    def pixels(self, p):
        return (np.asarray(p) - self.origin) / self.step

    def _load(self, key):
        if key not in self._maps:
            path = self.work / key
            if not path.is_file():
                self._maps[key] = None
            elif path.suffix == ".npy":
                self._maps[key] = np.load(path, mmap_mode="r", allow_pickle=False)
            else:
                self._maps[key] = load_image(path)
        return self._maps[key]

    def _region(self, kind, xy, expanded=False):
        low = kind in DECKS
        field = self._load("low_height.npy") if low else None
        source = "low_height.npy" if field is not None else "height.npy"
        field = self._load(source)
        if field is None or field.ndim != 2:
            return None
        rgb = self._load("low.png" if source == "low_height.npy" else "top.png")
        if rgb is None or rgb.shape[:2] != field.shape:
            return None
        px = self.pixels(xy)
        pad = int(np.clip(25 + 0.27 * max(np.ptp(px, axis=0)), 42, 110))
        if expanded:
            pad = max(pad, int(100 * _retry_limit(kind, dimensions(xy))) + 38)
        start = np.maximum(0, np.floor(px.min(0)).astype(int) - pad)
        stop = np.minimum(field.shape[::-1], np.ceil(px.max(0)).astype(int) + pad + 1)
        if min(stop - start) < 15 or np.prod(stop - start) > 2500000:
            return None
        sl = np.s_[start[1] : stop[1], start[0] : stop[0]]
        H = np.array(field[sl], dtype=np.float32)
        H[~np.isfinite(H)] = np.nan
        z = cv.medianBlur(np.nan_to_num(close_depth_gaps(H), nan=-10.0), 5)
        gray = cv.cvtColor(rgb[sl], cv.COLOR_BGR2GRAY)
        edge = cv.Canny(cv.GaussianBlur(gray, (5, 5), 1.1), 36, 94)
        return H, z, edge, px - start, start, source

    def _candidate(
        self, kind, rough, xy, params, region, retry=False, rejects=None, envelope=False, trace=None
    ):
        def reject(reason):
            if rejects is not None:
                rejects[reason] = rejects.get(reason, 0) + 1
            if trace is not None and min(dims) >= 0.085 and max(dims) <= 9 * min(dims):
                similarity = float(overlap(xy, fit))
                if similarity > trace.get("proposal_iou", 0.0):
                    trace.update(
                        reason=reason,
                        proposal_iou=similarity,
                        size_m=dims,
                        size_ratio=dims / raw_dims,
                        center_shift_m=float(np.linalg.norm(fit.mean(0) - xy.mean(0))),
                        level_m=float(level),
                        xy=fit,
                        constraints=diagnostic.copy(),
                    )
            return None

        p, level, margin = params
        H, _, edge, _, start, source = region
        low = kind in DECKS
        fit = (p + start) * self.step + self.origin
        dims = np.array(dimensions(fit))
        raw_dims = np.array(dimensions(xy))
        diagnostic = {}
        inset = None
        if np.any(fit <= 1e-9) or np.any(fit >= self.wh - 1e-9):
            diagnostic["overrun_m"] = np.maximum(0, np.r_[-fit.min(0), fit.max(0) - self.wh])
            adjusted, inset = _wall_inset(fit, xy, self.wh, diagnostic=diagnostic)
            if adjusted is None:
                return reject(diagnostic["wall_reason"])
            fit = adjusted
            p = self.pixels(fit) - start
            dims = np.array(dimensions(fit))
            if inset:
                diagnostic["wall_adjustment"] = inset
        if min(dims) < 0.085 or max(dims) / min(dims) > 9:
            return reject("顶面过小或过细")
        ratio = dims / raw_dims
        iou = inset["corrected_iou"] if inset else overlap(xy, fit)
        # Neither a ROOM/CAB mix-up nor a BANK label should determine
        # whether we can use a well-localised, independently measured lid.
        # An untrimmed BANK may have several lids. Keep its existing
        # whole-row search rather than accepting a partial lid too early.
        strong_match = kind in UPPER and (inset is not None or (iou >= 0.60 and kind != "BANK"))
        if not strong_match and kind in UNITS and (dims[0] > 2.5 or dims[0] / dims[1] > 5.5):
            return reject("单机尺寸异常")
        if kind in {"EST", "PAD"} and max(dims) > 1.35 * min(dims):
            return reject("塔基长宽比异常")
        shift = np.linalg.norm(fit.mean(0) - xy.mean(0))
        if retry:
            min_ratio = 0.24
            limit = _retry_limit(kind, raw_dims)
        else:
            min_ratio = 0.72 if kind == "BANK" else (0.37 if kind == "AC" else 0.46)
            limit = np.clip(0.35 * raw_dims[1] + 0.095, 0.17, 0.46 if kind in UNITS else 0.65)
            if strong_match:
                min_ratio = 0.46
                limit = max(limit, min(0.60, 0.25 * max(raw_dims)))
            elif kind == "BANK":
                limit = min(limit, 0.20)
        # A long bank clipped by the fence may be too narrow as well as too long.
        width_limit = 2.0 if retry and kind == "BANK" and raw_dims[0] > 6 * raw_dims[1] else 1.72
        if min(ratio) < min_ratio or ratio[0] > 1.72 or ratio[1] > width_limit:
            return reject("尺寸比例超限")
        if shift > limit:
            return reject("中心偏移超限")
        coverage = _coverage(iou, _area(fit), _area(xy))
        if retry:
            if iou < 0.075 or coverage < 0.32 or (iou < 0.12 and coverage < 0.70):
                return reject("重叠覆盖不足")
        else:
            if iou < 0.235:
                return reject("交并比不足")
            if (
                cv.pointPolygonTest(np.float32(rough), tuple(p.mean(0)), True) < -3
                or cv.pointPolygonTest(np.float32(p), tuple(rough.mean(0)), True) < -3
            ):
                return reject("中心不在对方框内")
        # Only a close, already well-localised low slab may enter the
        # 35–39% interval. Slope, point-count and RANSAC tests are unchanged.
        eligible = (
            kind in SLABS | {"PAD", "EST"}
            and not retry
            and iou >= 0.70
            and min(dims) >= 0.50
            and shift <= min(0.20, 0.18 * min(dims))
        )
        plane = _plane(H, p, level, low, partial=eligible)
        if plane is None:
            return reject("有效平面不足")
        coeff, fill = plane
        partial = eligible and fill < 0.39
        if partial or inset:
            diagnostic["inside"] = fill
        cut = max(0.70, 0.55 * level) if envelope else None
        hits, drops, texture = _sides(H, edge, p, coeff, low, cut)
        if partial or inset:
            diagnostic.update(side_support=hits, edge_drop=drops)
        measured = np.ones(4, dtype=bool)
        if inset:
            # Do not use the wall itself as a measured equipment edge.
            measured[inset["edge"]] = False
            if min(hits[measured]) < 0.30 or hits[measured].mean() < 0.56:
                return reject(
                    "贴墙候选其余三边支持不足（最低 %.0f%%，平均 %.0f%%）"
                    % (100 * min(hits[measured]), 100 * hits[measured].mean())
                )
            if (drops[measured] > 0.24).sum() < 2:
                return reject("贴墙候选其余三边中，实测落差不足两边")
        if partial:
            rim, lower = _slab_rim(H, p, coeff)
            diagnostic.update(rim_support=rim, lower_fraction=lower)
            if lower > 0.20:
                return reject("台面内部有大面积实测低面")
            if (rim >= 0.40).sum() < 3 or rim.mean() < 0.48 or hits.mean() < 0.48:
                return reject("低覆盖台面的外圈支持不足")
        # Score the observable edges only. A fence is neither a missing
        # equipment edge nor positive evidence for the equipment.
        side_score = hits[measured].mean()
        if (
            (hits[measured] > 0.29).sum() < 3
            or side_score < 0.40
            or (drops[measured] > 0.24).sum() < 2
        ):
            return reject("边界落差不足")
        if not (partial or inset) and (hits < 0.12).any() and (fill < 0.72 or hits.mean() < 0.56):
            return reject("缺边且顶面支持不足")
        support = (
            0.43 * side_score
            + 0.20 * drops[measured].mean()
            + 0.29 * fill
            + 0.08 * texture[measured].mean()
        )
        score = 0.74 * support + 0.15 * iou + 0.11 * (1 - shift / limit)
        if support < 0.49 or score < 0.49:
            return reject("综合得分不足")
        if retry:
            if kind == "BANK" and not envelope and not inset:
                # A change in roof height inside a bank is not its outer edge.
                # Keep a wall-side barrier but require a drop on both short ends.
                lens = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
                if max(lens) > 1.5 * min(lens) and np.min(drops[lens < 1.1 * min(lens)]) < 0.23:
                    return reject("设备组端部仍有连续高面")
            # A weak geometric prior calls for stronger *measured* evidence.
            if side_score < 0.51 or support < 0.57 or fill < (0.46 if low else 0.62):
                return reject("扩大搜索后顶面或边界支持不足")
            if (coverage < 0.55 or iou < 0.15) and (
                support < 0.65 or (drops[measured] > 0.28).sum() < 3
            ):
                return reject("低重叠候选缺少强边界")
            score = 0.68 * support + 0.12 * iou + 0.12 * coverage + 0.08 * (1 - shift / limit)
        return dict(
            xy=fit,
            size_m=dims,
            score=float(score),
            support=float(support),
            top_m=float(coeff[2]),
            plane_slope=coeff[:2],
            inside=float(fill),
            side_support=hits,
            edge_drop=drops,
            texture_support=texture,
            center_shift_m=float(shift),
            shift_limit_m=float(limit),
            size_ratio=ratio,
            proposal_iou=float(iou),
            smaller_coverage=float(coverage),
            source=source,
            core_margin_px=margin,
            **({"wall_adjustment": inset} if inset else {}),
            **(
                {"partial_plane": True, "rim_support": rim, "lower_fraction": lower}
                if partial
                else {}
            ),
        )

    def _retry(self, kind, xy, region, log):
        H, z, _, rough, _, _ = region
        candidates = []
        rejects = log["retry_rejections"] = {}
        trace = log["most_overlapping_rejection"] = {}
        for params in _contours(z, rough, kind, retry=True):
            c = self._candidate(kind, rough, xy, params, region, True, rejects, trace=trace)
            if c is not None:
                candidates.append(c)
        if kind == "BANK":
            levels = _levels(z, _mask(z.shape, rough) & (z > 0.8) & (z < 4.3), False)
            envelopes = []
            for params in _bank_envelopes(H, rough, levels):
                c = self._candidate(
                    kind, rough, xy, params, region, True, rejects, envelope=True, trace=trace
                )
                if c is not None:
                    c["bank_envelope"] = True
                    envelopes.append(c)
            # Prefer a verified connected envelope over just one section of
            # that same row, provided the proposal covers the extension too.
            for e in envelopes:

                def lid(c):
                    iou = overlap(c["xy"], e["xy"])
                    a, b = _area(c["xy"]), _area(e["xy"])
                    return (
                        a < 0.89 * b
                        and _coverage(iou, a, b) > 0.90
                        and e["proposal_iou"] >= c["proposal_iou"] * 0.96
                    )

                candidates = [c for c in candidates if not lid(c)]
            candidates.extend(envelopes)
        if kind in UNITS | {"BANK"}:
            # A cabinet on a low, wider slab produces two nested rectangles.
            # Suppress the support only when a distinct upper roof is measured
            # and the shoulder of the lower surface surrounds it on all sides.
            def is_platform(lower):
                if lower["top_m"] > 1.30:
                    return False
                for upper in candidates:
                    if upper["top_m"] < max(1.05, lower["top_m"] + 0.55):
                        continue
                    if upper["inside"] < 0.65 or upper["support"] < 0.65:
                        continue
                    if not np.all(upper["size_m"] + 0.1 < lower["size_m"]):
                        continue
                    contour = np.float32(lower["xy"])
                    if (
                        min(cv.pointPolygonTest(contour, tuple(pt), True) for pt in upper["xy"])
                        > 0.04
                    ):
                        return True
                return False

            filtered = [c for c in candidates if not is_platform(c)]
            if len(filtered) < len(candidates):
                log["excluded_platform_candidates"] = len(candidates) - len(filtered)
            candidates = filtered
        return candidates

    def _long_candidates(self, kind, xy, region, log):
        """Look for long sides and ends even if a weaker contour already passed."""
        H, z, _, rough, start, source = region
        if kind not in SLABS | {"STEP", "COVER"}:
            return []
        _, _, length, width = axes(rough)
        if length < 85 or width < 14 or length < 2.15 * width:
            return []
        stats = log["section_search"] = dict(tested=0, rejected={})
        log["raw_angle_deg"] = log["final_angle_deg"] = yaw(xy)

        def reject(why):
            tally = stats["rejected"]
            tally[why] = tally.get(why, 0) + 1

        levels = _levels(z, _mask(z.shape, rough) & (z > 0.04) & (z < 1.36), True)
        candidates = []
        for p, level, detail in outlines(z, rough, levels, kind == "STEP"):
            stats["tested"] += 1
            hits, drops = measured_edges(H, p)
            detail.update(edge_support=hits, edge_drop=drops)
            # Require independent evidence for the end positions, not just
            # the last pixels of an interrupted height map.
            if min(hits[1::2]) < 0.31 or hits[1::2].mean() < 0.45:
                reject("端点实测高差不足")
                continue
            narrow = kind == "STEP" and detail["width_ratio"] < 0.65
            if level is not None and not narrow:
                c = self._candidate(kind, rough, xy, (p, level, 0), region, rejects=stats["rejected"])
                if c is None:
                    continue
                detail["mode"] = "plane"
            else:
                # Treads do not share a plane. Validate them across and along
                # the flight, then require two independently measured ends.
                survey = step_surface(H, p)
                if survey is None and not narrow:
                    # Do not explain away a contradictory cross-section with
                    # one well-behaved strip from the same connected area.
                    stats["inconsistent_profile"] = True
                if (
                    survey is None
                    or min(hits[::2]) < 0.32
                    or hits.mean() < 0.54
                    or (drops > 0.30).sum() < 2
                ):
                    reject("踏步高度、连续性或外边支持不足")
                    continue
                height, fill, rise = survey
                detail.update(height_range_m=rise, mode="length_only" if narrow else "steps")
                measured = (p + start) * self.step + self.origin
                if narrow:
                    # Require the tread to lie within the proposal and to have
                    # two real ends. Do not extrapolate across gaps or walls.
                    covered = _coverage(_convex_iou(measured, xy), _area(measured), _area(xy))
                    if (
                        covered < 0.54
                        or min(hits[1::2]) < 0.50
                        or abs(detail["angle_change_deg"]) > 8
                        or max(detail["end_change_m"]) < 0.035
                    ):
                        reject("窄踏步与原框重叠或端部证据不足")
                        continue
                    detail.update(
                        measured_xy=measured,
                        applied_extensions_m=np.maximum(detail["end_change_m"], 0),
                    )
                    p = length_only(p, rough)
                fit = (p + start) * self.step + self.origin
                # Wall contacts still use the existing wall-aware planar fit.
                iou = _convex_iou(xy, fit)
                dims = np.array(dimensions(fit))
                shift = float(np.linalg.norm(fit.mean(0) - xy.mean(0)))
                limit = min(0.55, 0.15 + 0.32 * width / 100)
                if (
                    np.any(fit < 0)
                    or np.any(fit > self.wh)
                    or iou < 0.43
                    or shift > limit
                    or min(dims) < 0.12
                    or max(dims) > 12 * min(dims)
                ):
                    reject("踏步越界、偏移或覆盖超限")
                    continue
                support = 0.50 * hits.mean() + 0.30 * fill + 0.20 * drops.mean()
                c = dict(
                    xy=fit,
                    size_m=dims,
                    top_m=height,
                    inside=fill,
                    support=float(support),
                    score=float(0.75 * support + 0.25 * iou),
                    center_shift_m=shift,
                    shift_limit_m=limit,
                    proposal_iou=iou,
                    source=source,
                    smaller_coverage=_coverage(iou, _area(fit), _area(xy)),
                    size_ratio=dims / dimensions(xy),
                )
            c["sections"] = detail
            candidates.append(c)
        stats["accepted"] = len(candidates)
        return candidates

    def fit(self, kind, xy, items, old=None):
        """Return a polygon and an audit record, with no mutation of the scene."""
        xy = np.asarray(xy, float)
        if kind == "TRAY":
            return fit_tray(self, xy, items, old, wall_inset=_wall_inset)

        poly, log = self._fit_surface(kind, xy, items, old)
        # Preserve successful fits, neighbour/ambiguity safeguards and tower
        # checks. Only an empty geometric search can trigger the other height
        # map. Do not change a user's class, ID, or name during this check.
        if not log.get("no_surface") or kind not in UPPER | SLABS | {"PAD", "EST"}:
            return poly, log
        low = kind in UPPER
        other = "BASE" if low else "ROOM"
        height = self._load("height.npy")
        if height is None or height.ndim != 2:
            return poly, log
        px = self.pixels(xy)
        x, y = np.maximum(0, np.floor(px.min(0)).astype(int))
        x1, y1 = np.minimum(height.shape[::-1], np.ceil(px.max(0)).astype(int) + 1)
        if x1 <= x or y1 <= y:
            return poly, log
        crop = height[y:y1, x:x1]
        values = crop[_mask(crop.shape, px - [x, y]) & np.isfinite(crop)]
        # A slab underneath a visible cabinet is not a second choice for
        # its footprint. Conversely require a clear upper surface to override
        # a low-object hint, not a small piece of the tower above a pad.
        if len(values) < 75:
            return poly, log
        tall = np.mean(values > 1.35)
        if low and (tall > 0.20 or np.mean((values > 0.025) & (values < 1.36)) < 0.25):
            return poly, log
        if not low and tall < 0.48:
            return poly, log
        candidate, check = self._fit_surface(other, xy, items, old, alternate=True)
        log["other_surface_check"] = dict(
            source="low_height" if low else "height", reason=check["reason"], status=check["status"]
        )
        if check["status"] not in {"aligned", "refined"}:
            return poly, log
        if check["proposal_iou"] < 0.65 or check["support"] < 0.55:
            log["other_surface_check"]["reason"] = "跨高度层候选的重合度或实测支持不足"
            return poly, log
        if not low and check.get("top_m", 0) <= 1.35:
            return poly, log
        for item in items:
            if item is old or item["layer"] not in UPPER | DECKS:
                continue
            if overlap(candidate, item["xy"]) > 0.52:
                log["other_surface_check"]["reason"] = "跨高度层候选与已有设备重合"
                return poly, log
        check.update(
            kind=kind,
            geometry_source="lower_surface" if low else "upper_surface",
            primary_reason=log["reason"],
            reason=("低层台面" if low else "上层顶面") + "复核通过，" + check["reason"],
        )
        return candidate, check

    def _fit_surface(self, kind, xy, items, old=None, alternate=False):
        log = dict(kind=kind, raw_xy=xy.tolist(), raw_size_m=dimensions(xy), status="fallback")

        def retain(reason):
            log.update(
                reason=reason, final_xy=xy.tolist(), size_m=log["raw_size_m"], center_shift_m=0.0
            )
            return xy, log

        if kind not in TARGETS:
            return retain("该类别不使用设备平面拟合")
        if min(log["raw_size_m"]) < 0.001:
            return retain("原框尺寸无效")
        log["search"] = "standard"
        region = self._region(kind, xy)
        if region is None:
            return retain("缺少对应的高度或纹理栅格，或搜索区域过大")
        H, z, _, rough, _, _ = region
        if np.count_nonzero(np.isfinite(H) & _mask(H.shape, rough)) < 75:
            log["no_surface"] = True
            return retain("框内有效高度点不足")
        candidates = []
        rejects = log["first_rejections"] = {}
        nearest = {}
        for params in _contours(z, rough, kind):
            c = self._candidate(kind, rough, xy, params, region, rejects=rejects, trace=nearest)
            if c is not None:
                candidates.append(c)
        measured = self._long_candidates(kind, xy, region, log)
        if kind == "STEP" and "section_search" in log:
            # A coherent staircase with common ends outranks individual treads.
            # A single narrow tread never justifies shrinking the whole stair.
            whole = [c for c in measured if c["sections"]["mode"] == "steps"]
            if whole:
                measured = whole
            else:
                strips = [c["sections"] for c in measured if c["sections"]["mode"] == "length_only"]
                if strips and log["section_search"].get("inconsistent_profile"):
                    return retain("整组踏步的高度变化不一致，保留原框")
                if len(strips) > 1 and (
                    np.ptp([s["end_change_m"] for s in strips], axis=0).max() > 0.09
                    or np.ptp([s["angle_change_deg"] for s in strips]) > 2.0
                ):
                    return retain("多条踏步的端点或方向不一致，保留原框")
            retained = []
            for c in candidates:
                if c["size_ratio"][1] < 0.65:
                    why = "单级踏步不能代替整个台阶"
                    rejects[why] = rejects.get(why, 0) + 1
                elif not any(
                    _coverage(_convex_iou(c["xy"], g["xy"]), _area(c["xy"]), _area(g["xy"])) > 0.84
                    and c["size_m"][1] < g["size_m"][1] * 0.85
                    for g in whole
                ):
                    retained.append(c)
            candidates = retained
        candidates.extend(measured)
        tower = next((o["xy"] for o in items if o["layer"] == "TOWER"), None)
        if kind == "CAB" and tower is not None and max(dimensions(xy)) < 2.1:
            # A cable or tray may split a cabinet top into two islands. Accept
            # only a measured higher band, never an intervening floor or void.
            from split_tops import join_tops

            k = np.ones((7, 7), np.uint8)
            flat = (z > 0.42) & (z < 4.25) & (cv.dilate(z, k) - cv.erode(z, k) < 0.12)
            origin = self.origin + region[4] * self.step
            bounds = np.array([[0, 0], [self.wh[0], 0], self.wh, [0, self.wh[1]]])
            for _, polygon, level, detail in join_tops(H, z, flat, origin, bounds, tower):
                if detail["higher_ratio"] < 0.55:
                    continue
                pts = (polygon - origin) / self.step
                c = self._candidate(kind, rough, xy, (pts, level, 0), region, rejects=rejects)
                if c is not None:
                    c["occlusion"] = detail
                    candidates.append(c)
        retry = not candidates and not alternate and kind in RETRY
        if retry:
            log.update(
                search="expanded",
                first_reason=_failure(rejects),
                retry_shift_limit_m=_retry_limit(kind, log["raw_size_m"]),
            )
            expanded = self._region(kind, xy, expanded=True)
            if expanded is not None:
                region = expanded
            rough = region[3]
            candidates = self._retry(kind, xy, region, log)
            if not candidates:
                sample = log.get("most_overlapping_rejection", {})
                cause = sample.get("reason") or _failure(log["retry_rejections"])
                if cause == "中心偏移超限":
                    cause += "（%.2f m，上限 %.2f m）" % (
                        sample["center_shift_m"],
                        log["retry_shift_limit_m"],
                    )
                elif cause == "尺寸比例超限":
                    cause += "（长 %.2f 倍，宽 %.2f 倍）" % tuple(sample["size_ratio"])
                elif cause == "重叠覆盖不足":
                    cause += "（IoU %.2f）" % sample["proposal_iou"]
                log["no_surface"] = True
                return retain("扩大搜索仍未通过，" + cause)
            log.pop("most_overlapping_rejection", None)
        if not candidates:
            if nearest:
                log["most_overlapping_rejection"] = nearest
            log["no_surface"] = True
            reason = "未精修，" + (nearest.get("reason") or _failure(rejects))
            section_errors = log.get("section_search", {}).get("rejected")
            if section_errors:
                reason += "。截面检查未通过，" + _failure(section_errors)
            return retain(reason)

        def rank(c):
            # A small preference for direct, independent end measurements
            # over percentile-based contours of the same continuous top.
            return c["score"] + (0.045 if "sections" in c else 0.0)

        candidates.sort(key=rank, reverse=True)
        winner = candidates[0]
        fit = winner["xy"]
        if kind in {"PAD", "EST"}:
            tower = next((o for o in items if o["layer"] == "TOWER"), None)
            if tower is not None:
                anchor, check = _tower_reference(tower, winner)
                log["tower_check"] = check
                if not anchor:
                    if check["mode"] == "monopole":
                        return retain(
                            "单管塔塔心与实测基础不匹配，中心偏距 %.1f cm" % (100 * check["center_distance_m"])
                        )
                    return retain("顶面偏离塔脚，可能只测到部分基础")
                winner["tower_anchor"] = anchor
            elif winner.get("partial_plane"):
                return retain("低覆盖塔基缺少塔脚位置校验")
        cautious = (
            retry
            or winner.get("partial_plane")
            or winner.get("wall_adjustment")
            or winner.get("sections")
        )
        # Do not skip a blocked winner and jump to the next cabinet instead.
        for item in items:
            if item is old:
                continue
            if cautious and kind in SLABS and item["layer"] in UNITS | {"ROOM", "BANK"}:
                if overlap(fit, item["xy"]) > 0.72:
                    return retain("平台候选与设备 " + item["code"] + " 轮廓重合，保留原框")
            if cautious and (
                (kind in UPPER and item["layer"] in UPPER)
                or (kind in SLABS and item["layer"] in SLABS)
            ):
                if overlap(fit, item["xy"]) > 0.52:
                    return retain("与已有对象 " + item["code"] + " 高度重合，保留原框")
            if item["layer"] != kind and not (kind in UNITS and item["layer"] in UNITS):
                continue
            other = np.asarray(item["xy"])
            if overlap(fit, other) > 0.42 or (
                overlap(xy, other) > 0.50 and overlap(fit, other) < 0.15
            ):
                return retain("邻近设备 " + item["code"] + " 已占用该位置，禁止吸附")
        for c in candidates[1:]:
            if retry and overlap(fit, c["xy"]) < 0.25 and c["smaller_coverage"] > 0.65:
                return retain("扩大搜索发现多个独立顶面，保留原框")
            if rank(winner) - rank(c) > (0.11 if retry else 0.085):
                continue
            if overlap(fit, c["xy"]) < 0.56:
                return retain("存在多个相近候选，无法唯一确定设备")
        if old is not None and kind in UNITS and old["layer"] in UNITS:
            previous = np.asarray(old["xy"])
            if overlap(previous, xy) > 0.2 and overlap(fit, previous) < 0.10:
                return retain("修正位置可能跳到相邻设备")
        wall_match = winner.get("wall_adjustment")
        section = winner.get("sections")
        # A two-degree turn on a two-metre object moves the corners by
        # centimetres even if center, dimensions and area IoU barely change.
        moved = False
        if section:
            corner_shift = np.linalg.norm(fit[:, None] - xy[None], axis=-1).min(1).max()
            rotation_shift = (
                section["length_m"] * abs(np.sin(np.radians(section["angle_change_deg"]))) / 2
            )
            moved = (
                corner_shift > 0.035 or rotation_shift > 0.021 or max(section["end_change_m"]) > 0.025
            )
        close_match = (
            not moved
            and (not wall_match or wall_match["raw_gap_m"] <= 0.005)
            and winner["proposal_iou"] > 0.91
            and winner["center_shift_m"] < 0.018
            and max(np.abs(winner["size_m"] - log["raw_size_m"])) < 0.035
        )
        if (
            not close_match
            and not moved
            and winner["proposal_iou"] > 0.80
            and not winner.get("wall_adjustment")
            and not winner.get("partial_plane")
        ):
            # Do not pull an already well-supported outline away for a tiny
            # score gain, particularly on compact lids and equipment by walls.
            current = self._candidate(kind, rough, xy, (rough, winner["top_m"], 0), region)
            close_match = (
                current is not None
                and current["support"] >= winner["support"] - 0.028
                and current["support"] > 0.75
            )
        if close_match:
            log.update(
                status="aligned",
                reason="原框与实测顶面吻合，保持不变",
                final_xy=xy.tolist(),
                size_m=log["raw_size_m"],
                center_shift_m=0.0,
                top_m=winner["top_m"],
                support=winner["support"],
                proposal_iou=winner["proposal_iou"],
            )
            return xy, log
        log.update({k: v for k, v in winner.items() if k != "xy"})
        reason = "扩大搜索后匹配顶面与边界" if retry else "局部顶面与边界支持"
        if winner.get("wall_adjustment"):
            adjustment = winner["wall_adjustment"]
            contact = "整边贴墙" if adjustment["full_contact"] else "保留方向收边"
            reason = "%s侧%s，越界修正 %.2f cm，实测顶面和其余三边通过" % (
                adjustment["wall"],
                contact,
                100 * adjustment["overrun_m"],
            )

        elif winner.get("partial_plane"):
            reason = "台面覆盖率 %.2f%%，外圈及边界落差通过" % (winner["inside"] * 100)
            if "tower_anchor" in winner:
                reason += "，" + winner["tower_anchor"] + "位置通过"
        elif section:
            reason = {
                "length_only": "只测到窄踏步，按实测端点延长，保留原宽，宽度待核",
                "steps": "踏步横截面与两端高差通过",
                "plane": "长边方向与两端独立测量通过",
            }[section["mode"]]
            reason += "，相对原框旋转 %+.2f°" % section["angle_change_deg"]
        if "section_search" in log:
            log["final_angle_deg"] = yaw(fit)
        log.update(status="refined", reason=reason, final_xy=fit.tolist())
        return fit, log

    def _camera_checks(self, log):
        """Independent photo edge checks, only on fresh inputs with photos enabled."""
        if (
            self.root is None
            or log["status"] == "fallback"
            or log.get("sections", {}).get("mode") == "length_only"
        ):
            return []
        from photogrammetry import Camera, spatial, reduced, paths
        from inspection import inside_image, rank_top, edge_observation

        if self._photos is None:
            self._photos = []
            path = self.work / "photo_registration.json"
            if path.is_file():
                allowed = {p.resolve() for p in paths(self.root)}
                for row in read(path).get("poses", []):
                    file = (self.root / row["file"]).resolve()
                    if file in allowed:
                        self._photos.append(
                            Camera(
                                row["id"],
                                file,
                                np.array(row["position"]),
                                np.array(row["rotation"]),
                                row["width"],
                                row["height"],
                                row["fx"],
                                row["fy"],
                                {},
                            )
                        )
        poly = np.array(log["final_xy"]) + self.frame["cad_origin_uv"]
        checks = []
        for cam in rank_top(self._photos, poly, self.frame, limit=5):
            height = log["top_m"]
            if inside_image(cam, spatial(poly, height, self.frame)) is None:
                continue
            try:
                image = reduced(cam.file, 2)
                observations = edge_observation(image, cam, None, self.frame, poly, height)
            except (cv.error, OSError, ValueError):
                continue
            checks.append(
                dict(
                    key=cam.key,
                    supported_edges=sum(o["supported"] for o in observations),
                    offsets_m=[o["offset_m"] if o["supported"] else None for o in observations],
                )
            )
            if len(checks) >= 3:
                break
        return checks

    def evidence(self, folder, record):
        """Save local before/after crops. Nothing here is sent to the service."""
        for index, d in enumerate(record["decisions"]):
            log = d.get("refinement")
            if not d["accepted"] or log is None:
                continue
            log["photo_checks"] = self._camera_checks(log)
            image = self._load("top.png")
            if image is None:
                continue
            raw = self.pixels(log["raw_xy"])
            final = self.pixels(log["final_xy"])
            pts = np.vstack([raw, final])
            pad = int(np.clip(0.32 * max(np.ptp(pts, axis=0)), 26, 94))
            a, b = np.maximum(0, np.floor(pts.min(0)).astype(int) - pad)
            x, y = np.minimum(image.shape[1::-1], np.ceil(pts.max(0)).astype(int) + pad)
            if x <= a or y <= b:
                continue
            scale = min(4.0, 640 / max(x - a, y - b))
            size = (max(1, round((x - a) * scale)), max(1, round((y - b) * scale)))
            crop = cv.resize(image[b:y, a:x], size, interpolation=cv.INTER_CUBIC)
            panels = []
            for p, ink, title in [
                (raw, (37, 170, 255), "VLM"),
                (
                    final,
                    (150, 231, 67),
                    {"refined": "FIT", "aligned": "MATCH", "fallback": "REVIEW"}[log["status"]],
                ),
            ]:
                panel = crop.copy()
                if title == "FIT" and log.get("sections", {}).get("mode") == "length_only":
                    title = "FIT-L"
                q = np.int32(np.rint((p - [a, b] + 0.5) * scale - 0.5))
                for color, width in [((27, 30, 32), 5), (ink, 2)]:
                    cv.polylines(panel, [q], True, color, width, cv.LINE_AA)
                if log["kind"] == "TRAY":
                    start, end = np.int32(np.rint([(q[0] + q[3]) * 0.5, (q[1] + q[2]) * 0.5]))
                    for color, w in (((27, 30, 32), 3), (ink, 1)):
                        cv.line(panel, tuple(start), tuple(end), color, w, cv.LINE_AA)
                        for point in (start, end):
                            cv.circle(panel, tuple(point), 4, color, w, cv.LINE_AA)
                    size_m = log["raw_size_m"] if title == "VLM" else log["size_m"]
                    title = ("INPUT" if title == "VLM" else title) + "  %.2f x %.2f m" % tuple(size_m)
                elif "final_angle_deg" in log:
                    prefix = "raw" if title == "VLM" else "final"
                    length, width = log["raw_size_m" if title == "VLM" else "size_m"]
                    angle = log[prefix + "_angle_deg"]
                    title += "  %.2f x %.2f m   %+.2f deg" % (length, width, angle)
                panel = cv.copyMakeBorder(panel, 32, 3, 3, 3, cv.BORDER_CONSTANT, value=(47, 36, 24))
                min_width = 480 if "final_angle_deg" in log else (340 if log["kind"] == "TRAY" else 0)
                if panel.shape[1] < min_width:
                    panel = cv.copyMakeBorder(
                        panel,
                        0,
                        0,
                        0,
                        min_width - panel.shape[1],
                        cv.BORDER_CONSTANT,
                        value=(47, 36, 24),
                    )
                cv.putText(
                    panel,
                    d["code"] + "   " + title,
                    (7, 23),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    ink,
                    1,
                    cv.LINE_AA,
                )
                panels.append(panel)
            name = f"refine_{index+1:02d}.png"
            save_image(folder / name, np.hstack(panels))
            log["preview"] = name


def retry_result(result, codes=None, output=None, trays=False):
    """Replay REVIEW items by default, or named VLM proposals including prior FITs."""
    from audit import verify, write_clean
    from cad_helpers import labels
    from draw import draw
    from features import export
    from layout import save
    from local_pipeline import fresh
    from review import write_overlay
    from scene import Scene

    src = Path(result).resolve()
    work = src / "initial" / "work"
    if not all(
        p.is_file()
        for p in (src / "features.json", src / "frame.json", work / "height.npy", work / "top.png")
    ):
        raise ValueError("请传入含 features.json、frame.json 和 initial/work 的上次单站输出目录")
    fr = read(src / "frame.json")
    scene = Scene(read(src / "features.json"), fr, 0.0)
    ref = Refiner(work, fr)
    selected = {v.strip().upper() for v in (codes or [])}
    pending = [
        o
        for o in scene.items
        if o["layer"] in TARGETS
        and (not selected or o["code"] in selected)
        and (
            (o["layer"] == "TRAY" and (trays or bool(selected)))
            or (not trays and o.get("refinement", {}).get("status") == "fallback")
            or (
                not trays
                and bool(selected)
                and o.get("refinement", {}).get("status") in {"aligned", "refined"}
            )
        )
    ]
    skipped = selected - {o["code"] for o in pending}
    if skipped:
        print("编号不存在或不符合本次复测条件，跳过", ", ".join(sorted(skipped)))
    if not pending:
        print("没有符合条件的对象，保留上次输出。")
        return None
    out = fresh(Path(output).resolve() if output else src.parent, src.name + "_refit")
    rows = []
    for item in pending:
        # For a named FIT, recover the VLM proposal before its first correction.
        # Never accumulate the last pass's drift or erase a good fit on failure.
        prev = item.get("refinement", {})
        rerun = (
            bool(selected)
            and item["layer"] != "TRAY"
            and prev.get("status") in {"aligned", "refined"}
        )
        raw = np.asarray(prev.get("raw_xy", item["xy"]) if rerun else item["xy"], float)
        p, log = ref.fit(item["layer"], raw, scene.items, old=item)
        if rerun and log["status"] == "fallback":
            log = dict(prev, replay_attempt=log, kept_previous=True)
            log["reason"] = "复测未通过，保留上次轮廓，" + log["replay_attempt"]["reason"]
        elif log["status"] == "refined" or (rerun and log["status"] == "aligned"):
            if not cv.isContourConvex(np.float32(p)) or min(dimensions(p)) < 0.08:
                raise ValueError("精修轮廓无效 " + item["code"])
            uv = p + scene.offset
            item.update(
                xy=p, uv=uv, mesh_xy=uv @ scene.rot, size=dimensions(p), basis="模型定位，离线三维顶面精修"
            )
        if log.get("sections", {}).get("mode") == "length_only":
            item["basis"] = "踏步端点精修，宽度待核"
        elif log["status"] == "aligned":
            item["basis"] = "模型定位，三维顶面吻合"
        if item["layer"] == "TRAY":
            if log["status"] == "refined":
                item.update(tray_geometry(p), basis="离线走线架双轨精修")
                if "centerline" in item:
                    item["centerline"] = item["axis"] + scene.offset
            elif log["status"] == "aligned":
                item["basis"] = "走线架双轨吻合"
        if "top_m" in log:
            item["top_m"] = log["top_m"]
        item["refinement"] = log
        rows.append(dict(code=item["code"], accepted=True, refinement=log))
        print(
            item["code"],
            item["layer"],
            log["status"],
            log["reason"],
            "中心移动 %.2f m" % log["center_shift_m"],
            flush=True,
        )
    ref.evidence(out, dict(decisions=rows))
    save(out / "refinement.json", [dict(code=r["code"], **r["refinement"]) for r in rows])
    labels(scene.items, *scene.wh)
    write_overlay(out, work, scene.items, fr)
    draw(out, work, scene.items, fr)
    export(out, scene.items, fr)
    write_clean(out / "geometry.dxf", scene.items, fr)
    verify(out, scene.items, fr)
    print("复测完成，结果保存在", out)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="离线复测设备框或走线架，使用已有高度图和纹理，不调用模型。")
    parser.add_argument("--result", type=Path, required=True, help="上次运行生成的单站目录，内含 initial/work")
    parser.add_argument("--trays", action="store_true", help="仅精修走线架，包含旧版未精修的 TRAY，可与 --codes 配合")
    parser.add_argument("--codes", nargs="+", help="仅复测指定编号，可重算已精修的模型提议框，例如 F4 S1。默认复测 REVIEW 对象")
    parser.add_argument("--out", type=Path, help="新结果的父目录，默认与原结果并列")
    args = parser.parse_args()
    try:
        retry_result(args.result, args.codes, args.out, args.trays)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
