"""Frame-wide lateral chromatic aberration in unrotated active sensor coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass(frozen=True)
class RadialCA:
    """Green-grid to detector lookup, using radius as a fraction of the half diagonal."""

    radii: tuple
    red: tuple
    blue: tuple

    def __post_init__(self):
        table = np.asarray((self.radii, self.red, self.blue), dtype=float)
        if (
            table.ndim != 2
            or table.shape[1] < 2
            or not np.isfinite(table).all()
            or self.radii[0] != 0
            or np.any(np.diff(self.radii) <= 0)
        ):
            raise ValueError("Invalid radial CA calibration")
        for scale in table[1:]:
            # The radial map must be invertible inside each linear spline segment.
            slope = np.diff(scale) / np.diff(table[0])
            if (
                np.max(np.abs(scale)) > 0.025
                or np.any(1 + scale[:-1] + table[0, :-1] * slope <= 0)
                or np.any(1 + scale[1:] + table[0, 1:] * slope <= 0)
            ):
                raise ValueError("Invalid CA magnification")

    def offset(self, x, y, shape, channel):
        h, w = shape
        dx, dy = x - w / 2, y - h / 2
        radius = np.hypot(dx, dy) / np.hypot(w / 2, h / 2)
        scale = np.interp(radius, self.radii, self.red if channel == 0 else self.blue)
        return dx * scale, dy * scale

    def halo(self, shape):
        maximum = np.abs([self.red, self.blue]).max()
        return int(np.ceil(maximum * np.hypot(*shape) / 2)) + 20


def nominal_field(seed, shape):
    if seed is None:
        return RadialCA((0, 1), (0, 0), (0, 0))
    if "embedded" in seed:
        half_diagonal = np.hypot(*shape) / 2
        channels = []
        for table in seed["embedded"]:
            radii, values = np.asarray(table["knots"]).T
            radii = radii * (table["radius_pixels"] / half_diagonal)
            if radii[0] > 0:
                radii, values = np.r_[0, radii], np.r_[0, values]
            channels.append((radii, values))
        knots = np.unique(np.r_[0, 1, channels[0][0], channels[1][0]])
        return RadialCA(knots, *(np.interp(knots, r, v) for r, v in channels))
    # Lensfun coefficients already use active half-diagonal units.
    knots = np.linspace(0, 1, 65)
    return RadialCA(
        knots, *(v - 1 + knots * (c + b * knots) for v, c, b in seed["polynomial"])
    )


def fit_field(raw, colors, seed, shot, read):
    """Estimate a smooth radial residual from independent full-frame CFA patches.

    Fit high-pass structure along the radius after applying the embedded calibration.
    Reject low-SNR or poorly correlated patches and robustly pool the remaining
    shifts. The same fitted curve is used for every tile and ROI of the exposure.
    """
    profile = nominal_field(seed, raw.shape)

    h, w = raw.shape
    phases = np.asarray(colors).reshape(2, 2)
    size = min(144, min(h, w) // 4 * 2)
    if size < 48:
        return profile
    gy, gx = np.mgrid[:size, :size]
    masks = phases[gy % 2, gx % 2]
    den = [gaussian_filter((masks == c).astype("f"), 1.25) for c in range(3)]
    step = np.hypot(w, h) / 2
    fits = [[], []]
    for y in np.unique(np.linspace(0, h - size, 20).astype(int) // 2 * 2):
        for x in np.unique(np.linspace(0, w - size, 26).astype(int) // 2 * 2):
            region = raw[y : y + size, x : x + size]
            pos = np.array([x + size / 2 - w / 2, y + size / 2 - h / 2])
            dist = np.linalg.norm(pos)
            if dist < 0.12 * step or np.mean(region > 0.96) > 0.1:
                continue
            direction = pos / dist
            channels = []
            for c in range(3):
                plane = gaussian_filter(region * (masks == c), 1.25) / den[c]
                channels.append(plane - gaussian_filter(plane, 3))
            cut = np.s_[12:-12:2, 12:-12:2]
            ref = channels[1][cut]
            if np.mean(ref**2) < max(
                1e-10, 0.5 * (shot * max(0, float(region.mean())) + read)
            ):
                continue
            for c, rows in zip((0, 2), fits):
                dx, dy = profile.offset(x + gx[cut], y + gy[cut], raw.shape, c)
                xx, yy = gx[cut] + dx, gy[cut] + dy
                a = channels[c]

                offsets = np.linspace(-2.0, 2.0, 9)
                scores = np.empty(len(offsets))
                for i, offset in enumerate(offsets):
                    v = map_coordinates(
                        a,
                        (yy + offset * direction[1], xx + offset * direction[0]),
                        order=1,
                    )
                    scores[i] = (ref * v).sum() / max(
                        1e-12, np.linalg.norm(ref) * np.linalg.norm(v)
                    )
                k = scores.argmax()
                if 0 < k < len(scores) - 1 and scores[k] > 0.88:
                    curvature = 2 * scores[k] - scores[k - 1] - scores[k + 1]
                    if curvature > 0.002:
                        peak = (
                            offsets[k]
                            + 0.25 * (scores[k + 1] - scores[k - 1]) / curvature
                        )
                        rows.append((dist / step, peak, curvature * (scores[k] - 0.87)))
    knots = np.unique(np.r_[profile.radii, np.linspace(0, 1, 13)])
    tables = []
    for table, rows in zip((profile.red, profile.blue), fits):
        coeff = np.zeros(2)
        if len(rows) >= 8:
            r, s, evidence = np.asarray(rows).T
            design = np.column_stack((r, r**3))
            evidence = evidence / np.median(evidence)
            weight = evidence.copy()
            for _ in range(5):
                a = design.T * weight
                coeff = np.linalg.solve(a @ design + np.eye(2) * 0.1, a @ s)
                error = s - design @ coeff
                weight = evidence * np.minimum(1, 0.15 / np.abs(error).clip(1e-9))
        tables.append(
            tuple(
                np.interp(knots, profile.radii, table)
                + np.clip(coeff[0] + coeff[1] * knots**2, -3, 3) / step
            )
        )
    try:
        return RadialCA(knots, *tables)
    except ValueError:
        # Reject a fitted residual that would fold the calibrated radial map.
        return profile


def rectified_flags(cells, xs, ys, origin, shape, field):
    """Transport each original detector clipping bit to its reconstructed channel."""
    left, top = origin
    h, w = shape
    x, y = xs[None, :] - left, ys[:, None] - top
    flags = cells[ys[:, None] // 2, xs[None, :] // 2] & 2
    for c in (0, 2):
        dx, dy = field.offset(x, y, shape, c)
        sx = (left + np.rint(x + dx).astype(np.intp).clip(0, w - 1)) // 2
        sy = (top + np.rint(y + dy).astype(np.intp).clip(0, h - 1)) // 2
        flags |= cells[sy, sx] & (1 << c)
    return flags
