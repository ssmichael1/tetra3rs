"""Compare solves with and without resolved close pairs on local TESS and SkyView test data.

Run from the repository root after building tetra3rs and running the FITS
tests. Requires their cached databases and the GDR3 binary given by --gaia.
"""

import argparse
import csv
import itertools
import struct
import sys
from pathlib import Path

import numpy as np
import tetra3rs as t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/tests"))
from conftest import fits_pixel_to_radec, read_fits_image

DATA = ROOT / "data"
TESS = {
    "psf_sigma": 0.8,
    "sigma_threshold": 50.0,
    "bg_block_size": 128,
    "max_elongation": 6.0,
}
SKY = {"psf_sigma": 0.8, "sigma_threshold": 6.0, "reject_hot_pixels": False}


def frame(path, tess):
    image, h = read_fits_image(path, int(tess))
    if tess:
        image = image[:2048, 44:2092].copy()
    else:
        assert (h["CTYPE1"], h["CTYPE2"]) == ("RA---TAN", "DEC--TAN")
        h.update(CD1_1=h["CDELT1"], CD2_2=h["CDELT2"])
    assert image.shape == (2048, 2048)
    stars = t.extract_centroids(image, **(TESS if tess else SKY)).centroids
    pairs = list(close_pairs(stars))
    members = {i for pair in pairs for i in pair}
    return h, [stars, [c for i, c in enumerate(stars) if i not in members]], pairs


def world(h, tess, x, y):
    return fits_pixel_to_radec(h, x + 1023.5 + 44 * tess, y + 1023.5)


def offset(ra, dec, origin):
    # Small angular offsets in arcsec, including across RA=0.
    a, d = origin
    return (
        np.stack(
            (((ra - a + 180.0) % 360.0 - 180.0) * np.cos(np.radians(d)), dec - d),
            axis=-1,
        )
        * 3600.0
    )


def catalog(path):
    with path.open("rb") as stream:
        magic, version, n = struct.unpack("<4sIQ", stream.read(16))
    if (magic, version) != (b"GDR3", 1) or path.stat().st_size != 16 + n * 36:
        raise ValueError("Expected GDR3 v1 catalog")
    return np.memmap(
        path,
        mode="r",
        dtype=[
            ("id", "<i8"),
            ("ra", "<f8"),
            ("dec", "<f8"),
            ("mag", "<f4"),
            ("pmra", "<f4"),
            ("pmdec", "<f4"),
        ],
        offset=16,
        shape=n,
    )


def close_pairs(stars):
    """Yield each pair under four pixels once, brighter index first."""
    cells = {}
    for i, star in enumerate(stars):
        x, y = star.x, star.y
        a, b = int(x // 4), int(y // 4)
        for u in range(a - 1, a + 2):
            for v in range(b - 1, b + 2):
                for j, px, py in cells.get((u, v), ()):
                    if (x - px) ** 2 + (y - py) ** 2 < 16:
                        yield j, i
        cells.setdefault((a, b), []).append((i, x, y))


def nearby(gaia, h, tess):
    # First narrow by declination. The local GDR3 file includes Hipparcos
    # gap fills with negative IDs, which must not count as Gaia matches.
    subset = gaia[np.abs(gaia["dec"] - h["CRVAL2"]) < 10]
    year = (
        float(h["DATE-OBS"][:4]) + (int(h["DATE-OBS"][5:7]) - 0.5) / 12
        if tess
        else 2000.0
    )
    dt = (year - 2016.0) / 3600000.0
    ra = subset["ra"] + dt * subset["pmra"] / np.cos(np.radians(subset["dec"]))
    dec = subset["dec"] + dt * subset["pmdec"]
    # Limit subsequent pair searches to the field, including its corners.
    d, d0 = np.radians(dec), np.radians(h["CRVAL2"])
    dot = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(
        np.radians(ra - h["CRVAL1"])
    )
    keep = (dot > np.cos(np.radians(10))) & (subset["id"] > 0)
    return subset[keep], ra[keep], dec[keep]


def audit(name, h, tess, detections, pairs, field, deep):
    if not pairs:
        return
    stars, ra, dec = field
    order = np.argsort(dec)
    sorted_dec = dec[order]
    supplemental = nearby(deep, h, tess) if deep is not None else None
    for a, b in pairs:
        xy = np.array([(detections[i].x, detections[i].y) for i in (a, b)])
        x, y = xy.mean(axis=0)
        origin = world(h, tess, x, y)
        # Local Jacobian of the independent FITS WCS, including SIP.
        jac = np.stack(
            [
                offset(*world(h, tess, x + dx, y + dy), origin)
                for dx, dy in [(1, 0), (0, 1)]
            ]
        )
        # Five pixels around the midpoint cover both 0.5 px match disks.
        span = 5 * np.linalg.norm(jac[:, 1]) / 3600
        lo, hi = np.searchsorted(sorted_dec, [origin[1] - span, origin[1] + span])
        near = order[lo:hi]
        loc = offset(ra[near], dec[near], origin) @ np.linalg.inv(jac)
        keep = np.linalg.norm(loc, axis=1) < 5
        loc, refs = loc[keep], stars[near[keep]]
        coords = np.array([world(h, tess, *q) for q in xy])
        uv = offset(*coords.T, origin) @ np.linalg.inv(jac)
        row = {
            "field": name,
            "rank1": a + 1,
            "rank2": b + 1,
            "sep_px": np.linalg.norm(xy[0] - xy[1]),
        }
        for i, (q, sky) in enumerate(zip(uv, coords), 1):
            distance = np.linalg.norm(loc - q, axis=1)
            idx = distance.argmin() if len(distance) else None
            g = refs[idx] if idx is not None else None
            row.update(
                {
                    f"ra{i}": sky[0],
                    f"dec{i}": sky[1],
                    f"id{i}": int(g["id"]) if g is not None else "",
                    f"g{i}": float(g["mag"]) if g is not None else "",
                    f"error{i}_px": distance[idx] if g is not None else np.inf,
                }
            )
        row["confirmed"] = (
            row["id1"] != row["id2"] and max(row["error1_px"], row["error2_px"]) <= 0.5
        )
        row["flux_ratio"] = detections[a].brightness / detections[b].brightness
        if supplemental is not None and not row["confirmed"]:
            # Supplemental DR3 cones at the ambiguous DSS positions.
            src, ar, dr = supplemental
            points = offset(ar, dr, origin) @ np.linalg.inv(jac)
            for i, q in enumerate(uv, 1):
                dist = np.linalg.norm(points - q, axis=1)
                if len(dist) and dist.min() < 3:
                    k = dist.argmin()
                    row.update(
                        {
                            f"deep_id{i}": int(src[k]["id"]),
                            f"deep_g{i}": float(src[k]["mag"]),
                            f"deep_error{i}_px": dist[k],
                        }
                    )
        yield row


def reference_positions(h, tess, field, cs):
    """Unused stars for checking both solutions, selected with FITS alone.

    Match in the tangent plane using a common radius of 8 arcsec. Restrict
    to Gaia G>10 (fainter than either solver catalog) and detections present
    at exactly the same coordinates in both extractions.
    """
    stars, ra, dec = field
    ra0, d0 = np.radians([h["CRVAL1"], h["CRVAL2"]])
    da = np.radians(ra) - ra0
    d = np.radians(dec)
    z = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(da)
    ok = stars["mag"] > 10
    d, da, z = d[ok], da[ok], z[ok]
    gaia_xy = (
        np.degrees(
            np.stack(
                (
                    np.cos(d) * np.sin(da),
                    np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(da),
                ),
                axis=1,
            )
            / z[:, None]
        )
        * 3600
    )
    common = {(c.x, c.y) for c in cs[0]} & {(c.x, c.y) for c in cs[1]}
    if not common:
        return None
    xy = np.array(sorted(common))
    u, v = xy.T + 1024.5
    u = u + 44 * tess - h["CRPIX1"]
    v = v - h["CRPIX2"]

    def poly(key):
        order = h.get(key + "_ORDER", 0)
        return sum(
            h[f"{key}_{i}_{j}"] * u**i * v**j
            for i in range(order + 1)
            for j in range(order + 1 - i)
            if f"{key}_{i}_{j}" in h
        )

    cd = np.array([[h.get(f"CD{i}_{j}", 0.0) for j in (1, 2)] for i in (1, 2)])
    measured = np.stack((u + poly("A"), v + poly("B")), axis=1) @ cd.T * 3600

    # Sorted spatial bins, rejecting all ambiguous associations at either end.
    def bins(points):
        ix, iy = np.floor(points / 8.0).astype(np.int64).T
        return ix * 100000 + iy

    keys = bins(gaia_xy)
    order = np.argsort(keys)
    keys = keys[order]
    mkeys = bins(measured)
    matches = []
    for dx, dy in itertools.product((-1, 0, 1), repeat=2):
        search = mkeys + dx * 100000 + dy
        lo = np.searchsorted(keys, search)
        hi = np.searchsorted(keys, search, side="right")
        for j in range((hi - lo).max()):
            i = np.flatnonzero(lo + j < hi)
            k = order[lo[i] + j]
            close = np.linalg.norm(measured[i] - gaia_xy[k], axis=1) <= 8.0
            matches.append(np.stack((i[close], k[close])))
    if not matches:
        return None
    i, k = np.hstack(matches)
    good = (np.bincount(i)[i] == 1) & (np.bincount(k)[k] == 1)
    return xy[i[good]], ra[ok][k[good]], dec[ok][k[good]], stars["id"][ok][k[good]]


def angular_error(actual, reference):
    _ra, dec = reference
    dra, ddec = np.radians(np.subtract(actual, reference))
    chord = (
        np.sin(ddec / 2) ** 2
        + np.cos(np.radians(dec)) * np.cos(np.radians(actual[1])) * np.sin(dra / 2) ** 2
    )
    return 7200 * np.degrees(np.arcsin(np.sqrt(np.clip(chord, 0, 1))))


def calibrate(db, training):
    camera = None
    for radius, order in [(0.005, 3), (0.005, 4), (0.003, 5), (0.002, 6)]:
        solves = [
            db.solve_from_centroids(
                c,
                image_shape=(2048, 2048),
                fov_estimate_deg=camera.fov_deg if camera else 11.8,
                fov_max_error_deg=0.5,
                match_radius=radius,
                match_threshold=1e-5,
                camera_model=camera,
                solve_timeout_ms=60000,
            )
            for c in training
        ]
        # Failed early solves are skipped by the calibrator and retried on the next pass.
        camera = db.calibrate_camera(
            solves, training, image_shape=(2048, 2048), order=order
        ).camera_model
    return camera


def compare(db, name, tess, h, cs, camera, refs):
    signs = (1, 1) if tess else (int(np.sign(h["CDELT1"])), int(np.sign(h["CDELT2"])))
    matched = set()
    rows = []
    solutions = []
    for exclude_pairs, stars in enumerate(cs):
        if tess:
            use = stars
            args = {
                "camera_model": camera,
                "match_radius": 0.002,
                "fov_max_error_deg": 0.5,
            }
        else:
            use = [
                t.Centroid(x=c.x * signs[0], y=c.y * signs[1], brightness=c.brightness)
                for c in stars[:200]
            ]
            args = {
                "image_shape": (2048, 2048),
                "fov_estimate_deg": abs(h["CDELT2"]) * 2048,
                "fov_max_error_deg": 3.0,
                "match_radius": 0.01,
            }
        result = db.solve_from_centroids(
            use, **args, match_threshold=1e-5, solve_timeout_ms=60000
        )
        row = {
            "field": name,
            "exclude_pairs": exclude_pairs,
            "n": len(stars),
            "used": len(use),
            "status": result.status,
        }
        rows.append(row)
        solutions.append(result)
        if result:
            other = {(c.x, c.y) for c in cs[1 - exclude_pairs]}
            changed = [
                i for i in range(len(use)) if (stars[i].x, stars[i].y) not in other
            ]
            matched.update((stars[i].x, stars[i].y) for i in result.matched_centroids)
            row.update(
                matches=result.num_matches,
                rmse=result.rmse_arcsec,
                changed=len(changed),
                changed_matched=len(set(changed) & set(result.matched_centroids)),
            )
            if "CRVAL1" in h:

                def error(x, y, result=result):
                    actual = result.pixel_to_world(x * signs[0], y * signs[1])
                    return angular_error(actual, world(h, tess, x, y))

                errors = [
                    error(x, y)
                    for x, y in itertools.product(range(-900, 901, 450), repeat=2)
                ]
                row.update(
                    center=error(0, 0),
                    grid_median=np.median(errors),
                    grid_rms=np.sqrt(np.mean(np.square(errors))),
                )
    if refs is not None and all(solutions):
        xy, ra, dec, ids = refs
        keep = np.array([tuple(p) not in matched for p in xy], dtype=bool)
        for result in solutions:
            keep &= ~np.isin(ids, result.matched_catalog_ids)
        x, y = (xy[keep] * signs).T
        for row, result in zip(rows, solutions):
            if not len(x):
                row["holdout_n"] = 0
                continue
            errors = angular_error(result.pixel_to_world(x, y), (ra[keep], dec[keep]))
            row.update(
                holdout_n=len(x),
                holdout_median=np.median(errors),
                holdout_rms=np.sqrt(np.mean(errors**2)),
            )
    yield from rows


def run(tess, gaia, deep):
    db = t.SolverDatabase.load_from_file(
        str(DATA / ("test_tess_db.bin" if tess else "test_skyview_db.bin"))
    )
    directory = DATA / ("tess_same_ccd" if tess else "skyview_10deg_test_images")
    frames = {p.stem: frame(p, tess) for p in sorted(directory.glob("*.fits"))}
    assert frames
    for name, (h, cs, pairs) in frames.items():
        if not cs[0]:
            print(name, "empty", flush=True)
            continue
        refs = None
        if "CRVAL1" in h:
            field = nearby(gaia, h, tess)
            yield from audit(name, h, tess, cs[0], pairs, field, deep)
            refs = reference_positions(h, tess, field, cs)
            del field
        camera = None
        if tess:
            training = [
                centroids[0]
                for other, (hdr, centroids, _) in frames.items()
                if other != name and "CRVAL1" in hdr
            ]
            camera = calibrate(db, training)
        for row in compare(db, name, tess, h, cs, camera, refs):
            print(row, flush=True)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaia", type=Path, default=DATA / "gaia_merged_g14.bin")
    parser.add_argument("--out", type=Path, default=DATA / "centroid_validation")
    parser.add_argument(
        "--deep", type=Path, help="Optional Gaia DR3 cone CSV for unmatched pairs"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gaia = catalog(args.gaia)
    deep = None
    if args.deep:
        with args.deep.open() as f:
            deep = np.array(
                [
                    (
                        int(r["source_id"]),
                        float(r["ra"]),
                        float(r["dec"]),
                        float(r["phot_g_mean_mag"] or "nan"),
                        float(r["pmra"] or 0),
                        float(r["pmdec"] or 0),
                    )
                    for r in csv.DictReader(f)
                ],
                dtype=gaia.dtype,
            )
    rows = [row for tess in (False, True) for row in run(tess, gaia, deep)]
    for name, key in [("pairs", "rank1"), ("solves", "exclude_pairs")]:
        subset = [r for r in rows if key in r]
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in subset for k in row))
            )
            writer.writeheader()
            writer.writerows(subset)


if __name__ == "__main__":
    main()
