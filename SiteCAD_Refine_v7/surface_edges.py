"""Fit long, low rectangular surfaces on SiteCAD Local's 1 cm height raster.

Do not force small yaw angles to zero. Estimate direction from many transverse
sections, then measure each end independently in the resulting local frame.
"""
import cv2 as cv
import numpy as np


def axes(p):
    rect = cv.boxPoints(cv.minAreaRect(np.float32(p))).astype(float)
    edges = np.diff(rect[:3], axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    u = edges[lengths.argmax()] / max(lengths.max(), 1e-8)
    if u[abs(u).argmax()] < 0:
        u = -u
    return rect.mean(0), u, float(lengths.max()), float(lengths.min())


def _across(u):
    return np.array([-u[1], u[0]])


def yaw(p):
    """Long-axis bearing in CAD degrees, modulo 180."""
    u = axes(p)[1]
    angle = (np.degrees(np.arctan2(u[1], u[0])) + 90) % 180 - 90
    return float(0 if abs(angle) < 1e-4 else angle)


def _sample(a, p, outside=0):
    x, y = np.moveaxis(np.rint(p).astype(int), -1, 0)
    valid = (x >= 0) & (x < a.shape[1]) & (y >= 0) & (y < a.shape[0])
    result = np.full(x.shape, outside, dtype=a.dtype)
    result[valid] = a[y[valid], x[valid]]
    return result


def _parallel(x, y, width):
    """Consensus of two independent intercepts and a common slope.

    y contains the first and last occupied pixel for each cross section.
    Capping errors keeps a spur or an obstructed stretch from defining yaw.
    """
    slopes = np.tan(np.radians(np.arange(-18, 18.01, 0.25)))
    intercepts = y[None] - slopes[:, None, None] * x[None, :, None]
    offsets = np.median(intercepts, axis=1)
    residual = np.abs(intercepts - offsets[:, None])
    best = np.minimum(residual, 4.0).mean((1, 2)).argmin()
    slope, sides = slopes[best], offsets[best]
    for radius in (4.0, 2.5):
        keep = np.abs(y - slope * x[:, None] - sides) <= radius
        if keep.sum(0).min() < 10:
            return
        i, j = np.nonzero(keep)
        # Separate intercepts keep a fragmented left/right edge from biasing yaw.
        A = np.column_stack([x[i], j == 0, j == 1])
        coeff = np.linalg.lstsq(A, y[i, j], rcond=None)[0]
        slope, sides = coeff[0], coeff[1:]
    if abs(slope) > np.tan(np.radians(18)) or np.diff(sides)[0] < max(12, 0.19 * width):
        return
    good = np.abs(y - slope * x[:, None] - sides) <= 3
    # Data near only one corner cannot support a parallel line.
    if good.mean(0).min() < 0.42 or min(np.ptp(x[m]) for m in good.T) < np.ptp(x) * 0.48:
        return
    return slope, sides / np.hypot(1, slope), good.sum(0)


def _end(points, side, length, width):
    """Vote with one endpoint per transverse bin, not one vote per hull pixel."""
    cross = points[:, 1]
    use = abs(cross) <= 0.43 * width
    bins = np.rint(cross[use]).astype(int)
    if not len(bins):
        return
    distance = np.full(np.ptp(bins) + 1, -np.inf)
    np.maximum.at(distance, bins - bins.min(), side * points[use, 0])
    terminal = distance[np.isfinite(distance)]
    terminal = terminal[(terminal > length * 0.20) & (terminal < length * 0.84)]
    if len(terminal) < max(8, 0.38 * width):
        return
    hist = np.bincount(np.rint(terminal).astype(int), minlength=7)
    votes = np.convolve(hist, np.ones(7), "same")
    # Prefer the outer edge when a chamfer and a flat end have similar votes.
    peak = np.flatnonzero(votes >= 0.90 * votes.max())[-1]
    close = terminal[abs(terminal - peak) <= 4.0]
    if len(close) < max(7, 0.30 * width):
        return
    return float(side * np.median(close)), float(len(close) / width)


def _fit_component(mask, center, u, length, width):
    v = _across(u)
    x = np.arange(-0.42 * length, 0.42 * length, 2.0)
    extent = int(0.92 * width + 0.16 * length + 12)
    y = np.arange(-extent, extent + 1)
    grid = center + x[None, :, None] * u + y[:, None, None] * v
    occupied = _sample(mask, grid)
    valid = (occupied.sum(0) >= 10) & ~occupied[0] & ~occupied[-1]
    if valid.mean() < 0.61:
        return
    bounds = np.column_stack([y[occupied.argmax(0)], y[::-1][occupied[::-1].argmax(0)]])
    line = _parallel(x[valid], bounds[valid], width)
    if line is None:
        return
    slope, sides, support = line
    direction = (u + slope * v) / np.hypot(1, slope)
    normal = _across(direction)
    span = float(sides[1] - sides[0])
    shift = float(sides.mean())
    origin = center + shift * normal
    yy, xx = np.nonzero(mask)
    points = (np.column_stack([xx, yy]) - origin) @ np.column_stack([direction, normal])
    ends = [_end(points, sign, length, span) for sign in (-1, 1)]
    if any(e is None for e in ends):
        return
    (a, left), (b, right) = ends
    if not 0.71 * length <= b - a <= 1.48 * length or abs(a + b) > 0.42 * length:
        return
    if not 0.20 * width <= span <= 1.65 * width or abs(shift) > 0.49 * width:
        return
    # A connected component can still be two slabs joined by a thin bridge.
    # Require continuous material in the interior along the length.
    t = np.linspace(a + 3, b - 3, 90)
    offsets = np.linspace(-0.40, 0.40, 23) * span
    grid = origin + t[None, :, None] * direction + offsets[:, None, None] * normal
    mass = _sample(mask, grid).mean(0)
    if mass.mean() < 0.57 or (np.convolve(mass, np.ones(5) / 5, "valid") < 0.18).any():
        return
    corners = (
        center + np.array([a, b, b, a])[:, None] * direction + sides[[0, 0, 1, 1], None] * normal
    )
    details = dict(
        side_consensus=support / len(x),
        end_consensus=[left, right],
        angle_change_deg=float(-np.degrees(np.arctan(slope))),
        length_m=(b - a) / 100,
        width_m=span / 100,
        end_change_m=[(-a - length / 2) / 100, (b - length / 2) / 100],
        width_ratio=span / width,
        lateral_offset_m=abs(shift) / 100,
    )
    return corners, details


def outlines(z, rough, levels, steps):
    """Yield measured footprints, including a possible group of adjacent treads."""
    center, u, length, width = axes(rough)
    proposal = cv.fillConvexPoly(np.zeros(z.shape, np.uint8), np.int32(np.rint(rough)), 1)
    bands = []
    if steps:
        # A single height slice often contains just one tread.
        bands.append((0.055, 0.82, None))
    for level in levels:
        if level < 0.06:
            continue
        bands.append((max(0.04, level - 0.075), min(1.36, level + 0.075), level))
        # Sloped or rounded ends can taper before the last flat sample.
        if not steps:
            # A higher object can cover the middle of the slab. Its footprint
            # may establish connectivity, but it cannot vote for the plane.
            bands.append((max(0.055, 0.5 * level), 1.36, level))
    seen = []
    for lo, hi, level in bands:
        band = np.uint8((z >= lo) & (z <= hi))
        band = cv.morphologyEx(band, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv.connectedComponentsWithStats(band, connectivity=8)
        counts = np.bincount(labels[proposal > 0], minlength=n)
        for index in np.flatnonzero(counts > max(160, length * width * 0.105)):
            if index == 0:
                continue
            x, y, w, h, _ = stats[index]
            if x < 1 or y < 1 or x + w >= z.shape[1] or y + h >= z.shape[0]:
                continue
            candidate = _fit_component(labels == index, center, u, length, width)
            if candidate is None:
                continue
            p, detail = candidate
            if any(np.max(abs(prev - p)) < 0.45 and prior == level for prev, prior in seen):
                continue
            seen.append((p, level))
            yield p, level, detail


def measured_edges(H, p):
    """Count actual height transitions across each side. Voids do not vote."""
    hits, drops = [], []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        n = (a + b) * 0.5 - p.mean(0)
        n /= np.linalg.norm(n)
        edge = a + np.linspace(0.08, 0.92, 57)[:, None] * (b - a)
        pts = edge[None] + np.array([-8, -5, -3, 3, 5, 8])[:, None, None] * n
        z = _sample(H, pts, np.nan)
        inside = (z[:3] > 0.045) & (z[:3] < 1.4)
        delta = z[:3] - z[3:][::-1]
        fall = ((delta > 0.045) & inside).sum(0) >= 2
        rise = ((delta < -0.045) & inside).sum(0) >= 2
        hits.append(float(np.mean(fall | rise)))
        drops.append(float(np.mean(fall)))
    return np.array(hits), np.array(drops)


def step_surface(H, p):
    """Accept a continuous flat tread or a monotone staircase with shared ends."""
    a, b, _, d = p
    n = max(8, round(np.linalg.norm(d - a) / 2))
    grid = (
        a
        + np.linspace(0.06, 0.94, 55)[None, :, None] * (b - a)
        + np.linspace(0.06, 0.94, n)[:, None, None] * (d - a)
    )
    z = _sample(H, grid, np.nan)
    valid = (z >= 0.045) & (z <= 0.86)
    if valid.mean() < 0.76 or (valid.mean(1) < 0.34).any():
        return
    profile = np.array([np.median(row[mask]) for row, mask in zip(z, valid)])
    supported = valid & (abs(z - profile[:, None]) <= 0.065)
    if supported.mean() < 0.71 or np.min(supported.mean(1)) < 0.28:
        return
    sign = 1 if profile[-1] >= profile[0] else -1
    rise = profile * sign
    if (np.maximum.accumulate(rise) - rise).max() > 0.075 or np.abs(np.diff(profile)).max() > 0.27:
        return
    return float(np.median(profile)), float(supported.mean()), float(np.ptp(profile))


def length_only(measured, rough):
    """A narrow tread can extend the ends, but cannot trim the other treads."""
    center, _, length, width = axes(rough)
    v = measured[1] - measured[0]
    v /= np.linalg.norm(v)
    s = (measured - center) @ v
    a, b = min(-length * 0.5, s.min()), max(length * 0.5, s.max())
    return (
        center
        + np.array([a, b, b, a])[:, None] * v
        + np.array([-1, -1, 1, 1])[:, None] * _across(v) * width / 2
    )
