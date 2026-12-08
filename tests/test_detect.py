import numpy as np
import pandas as pd
import pytest

from focicounter.detect_classical import detect_foci, robust_background
from focicounter.metrics import evaluate

PX = 0.1  # µm / px


def make_synthetic(seed=0):
    """3 disc nuclei on uneven background; spots in nuclei 1 and 2, nucleus 3 empty."""
    rng = np.random.default_rng(seed)
    H, W = 300, 800
    yy, xx = np.mgrid[:H, :W]
    centres = [(150, 150), (150, 400), (150, 650)]
    labels = np.zeros((H, W), np.int32)
    for i, (cy, cx) in enumerate(centres, 1):
        labels[(yy - cy) ** 2 + (xx - cx) ** 2 <= 100**2] = i

    noise = 20.0
    img = 500 + 100 * xx / W + 30 * np.sin(yy / 40)  # uneven background
    img = img + 200 * (labels > 0) + 50 * (labels == 2)  # nuclear signal, different per nucleus
    radii_um = [0.15, 0.25, 0.4, 0.6]
    gt = []
    for nid in (1, 2):
        cy, cx = centres[nid - 1]
        n = 0
        for dy in range(-60, 61, 30):
            for dx in range(-60, 61, 30):
                if dy * dy + dx * dx > 75**2:
                    continue
                r = radii_um[n % len(radii_um)]
                s = r / np.sqrt(2) / PX
                amp = noise * rng.uniform(8, 30)
                y, x = cy + dy + rng.uniform(-3, 3), cx + dx + rng.uniform(-3, 3)
                img = img + amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s * s))
                gt.append(dict(nucleus=nid, centroid_y_um=y * PX, centroid_x_um=x * PX))
                n += 1
    img = img + rng.normal(0, noise, img.shape)
    return img, labels, pd.DataFrame(gt)


def test_robust_background_gaussian():
    rng = np.random.default_rng(1)
    v = np.concatenate([rng.normal(100, 5, 20000), rng.normal(300, 20, 500)])  # 2.4% "foci"
    bkg, sigma, _ = robust_background(v)
    assert abs(bkg - 100) < 1.0
    assert abs(sigma - 5) < 0.5


def test_detector_synthetic():
    img, labels, gt = make_synthetic()
    foci, nuc, flab = detect_foci(img, labels, PX)
    res = evaluate(foci, gt, radius_um=0.5)
    print(f"\nTP={res['tp']} FP={res['fp']} FN={res['fn']} "
          f"P={res['precision']:.3f} R={res['recall']:.3f}")
    print(nuc[["nucleus", "n_foci", "bkg", "sigma", "pan_nuclear"]].to_string(index=False))
    assert res["recall"] >= 0.9
    assert res["precision"] >= 0.9
    assert int(nuc.loc[nuc.nucleus == 3, "n_foci"].iloc[0]) <= 1
    assert not nuc["pan_nuclear"].any()
    assert flab.max() == len(foci)


def _disc(shape, cy, cx, r):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_highpass_noise_ignores_texture():
    from scipy import ndimage as ndi

    from focicounter.detect_classical import detect_in_crop

    rng = np.random.default_rng(3)
    shape = (240, 240)
    mask = _disc(shape, 120, 120, 100)
    texture = ndi.gaussian_filter(rng.normal(0, 1, shape), 8)
    texture *= 80 / texture[mask].std()  # strong smooth texture/haze, std 80
    img = 1000 + texture + rng.normal(0, 20, shape)  # white noise sigma 20
    _, s_mad, _ = detect_in_crop(img, mask, PX, noise_estimator="mad")
    _, s_hp, _ = detect_in_crop(img, mask, PX, noise_estimator="highpass")
    print(f"\nsigma mad={s_mad['sigma']:.1f} highpass={s_hp['sigma']:.1f} (true 20)")
    assert s_mad["sigma"] > 2 * 20
    assert abs(s_hp["sigma"] - 20) / 20 < 0.2
    assert s_hp["sigma_mad"] == s_mad["sigma"]


def test_highpass_matches_white_noise():
    from focicounter.detect_classical import highpass_noise

    rng = np.random.default_rng(4)
    img = rng.normal(500, 15, (300, 300))
    assert abs(highpass_noise(img, np.ones(img.shape, bool), 2.0) - 15) / 15 < 0.05


def _halo_spot(seed=5):
    rng = np.random.default_rng(seed)
    shape = (200, 200)
    yy, xx = np.mgrid[:200, :200]
    r2 = (yy - 100.0) ** 2 + (xx - 100.0) ** 2
    img = 1000 + 2000 * np.exp(-r2 / (2 * 4.0**2)) + 200 * np.exp(-r2 / (2 * 15.0**2))
    img = img + rng.normal(0, 20, shape)
    return img, _disc(shape, 100, 100, 90)


def test_relative_mask_shrinks_halo():
    from focicounter.detect_classical import detect_in_crop

    img, mask = _halo_spot()
    f_abs, _, lab_abs = detect_in_crop(img, mask, PX, mask_mode="abs")
    f_rel, s_rel, lab_rel = detect_in_crop(img, mask, PX, mask_mode="relative")
    # NB: the default detector also accepts noise bumps riding on the 10-sigma halo
    # (known failure mode, not addressed here); compare the main focus only.
    main_abs = f_abs.loc[f_abs.peak_z.idxmax()]
    main_rel = f_rel.loc[f_rel.peak_z.idxmax()]
    print(f"\nfoci on halo spot: {len(f_abs)} (1 real)")
    a_abs, a_rel = main_abs.area_um2 / PX**2, main_rel.area_um2 / PX**2
    print(f"\narea px: abs={a_abs:.0f} relative={a_rel:.0f} (half-max area ~78)")
    assert abs(a_rel - 78) / 78 < 0.3
    assert a_abs > 3 * a_rel
    assert main_rel.mask_threshold_z == pytest.approx(0.5 * main_rel.peak_z)
    assert s_rel["mask_mode"] == "relative" and (lab_rel > 0).sum() < (lab_abs > 0).sum()


def test_prominence_uncapped():
    from focicounter.detect_classical import detect_in_crop

    img, mask = _halo_spot()
    f, _, _ = detect_in_crop(img, mask, PX)
    # brightest pixel in the crop: prominence = its own height above background
    main = f.loc[f.peak_z.idxmax()]
    assert main.prominence == pytest.approx(main.peak_z)
    assert main.prominence > 10 * 2.0

    img2, labels, _ = make_synthetic()
    foci, _, _ = detect_foci(img2, labels, PX)
    assert (foci.prominence >= 2.0 - 1e-9).all()
    assert foci.prominence.nunique() > len(foci) // 2  # informative, not all capped at h


def test_prominence_two_peaks_saddle():
    from focicounter.detect_classical import foci_prominences

    # 1D-like profile along x: peak A (z=10) - saddle (z=4) - peak B (z=7), background 0
    x = np.arange(60)
    prof = 10 * np.exp(-((x - 15) ** 2) / 20) + 7 * np.exp(-((x - 40) ** 2) / 20) + 4 * ((x > 15) & (x < 40))
    z = np.tile(prof, (9, 1)).astype(float)
    mask = np.ones(z.shape, bool)
    markers = np.zeros(z.shape, np.int32)
    markers[4, 15], markers[4, 40] = 1, 2
    prom = foci_prominences(z, mask, markers, np.array([z[4, 15], z[4, 40]]))
    assert prom[0] == pytest.approx(z[4, 15])  # highest: full height above background
    saddle = z[4, 16:40].min()
    assert prom[1] == pytest.approx(z[4, 40] - saddle)


def test_seeded_detection_uses_seed_positions_and_relative_masks():
    from focicounter.detect_classical import detect_foci

    img, labels, gt = make_synthetic()
    seeds = gt.assign(y_px=gt.centroid_y_um / PX + 0.7, x_px=gt.centroid_x_um / PX - 0.6)  # slightly off-peak
    seeds = pd.concat([seeds, pd.DataFrame({"nucleus": [3], "y_px": [150.0], "x_px": [650.0]})], ignore_index=True)
    foci, nuc, flab = detect_foci(img, labels, PX, seeds=seeds, mask_mode="relative")
    assert len(foci) == len(seeds)  # every seed is a focus, also the one on empty background
    assert sorted(foci.seed_id) == list(range(len(seeds)))
    f = foci.set_index("seed_id").loc[range(len(gt))]
    np.testing.assert_allclose(f.centroid_y_px, seeds.y_px[: len(gt)])  # centroid = seed position
    assert (f.area_um2 > 0).all() and (f.peak_z >= 4).all()
    empty = foci.set_index("seed_id").loc[len(seeds) - 1]
    assert empty.area_um2 == 0 and int(nuc.set_index("nucleus").loc[3, "n_foci"]) == 1


def test_spotiflow_input_scale_formula():
    from focicounter.detect_spotiflow import input_scale_for

    assert input_scale_for(0.0548, 0.156) == pytest.approx(0.351, abs=0.002)  # New-10 -> ~0.35
    assert input_scale_for(0.163, 0.156) == 1.0  # Tray11 slides: no upsampling


def test_config_overrides():
    from focicounter.config import apply_overrides

    cfg = apply_overrides({"detector": {"k": 4.0}}, ["detector.method=spotiflow", "detector.k=3",
                                                     "spotiflow.prob_threshold=null"])
    assert cfg == {"detector": {"k": 3, "method": "spotiflow"}, "spotiflow": {"prob_threshold": None}}
