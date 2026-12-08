import numpy as np
from skimage.measure import label

from focicounter.nuclei import segment_nuclei


def fake_segmenter(img, diameter_px=None, gpu=False):
    return label(img > img.mean())


def test_segment_nuclei_downsample_and_filters():
    px = 0.05  # µm/px -> downsampled 4x to 0.2
    img = np.zeros((800, 800), np.float32)
    yy, xx = np.mgrid[:800, :800]
    img[(yy - 400) ** 2 + (xx - 400) ** 2 <= 150**2] = 100   # r 7.5 µm, ~177 µm² -> kept
    img[(yy - 100) ** 2 + (xx - 650) ** 2 <= 30**2] = 100    # ~7 µm² -> too small
    img[(yy - 700) ** 2 + (xx - 0) ** 2 <= 120**2] = 100     # touches edge -> dropped
    labels, df, info = segment_nuclei(img, px, target_pixel_um=0.2, min_area_um2=20,
                                      segmenter=fake_segmenter)
    assert labels.shape == img.shape
    assert info["n_raw"] == 3 and info["n_kept"] == 1
    assert abs(info["seg_pixel_um"] - 0.2) < 1e-9
    assert abs(df["area_um2"].iloc[0] - np.pi * 7.5**2) / (np.pi * 7.5**2) < 0.05
    assert abs(df["centroid_x_um"].iloc[0] - 20.0) < 0.3


def test_edge_nucleus_with_gap_is_dropped():
    """Cellpose masks can stop a few px short of the border; such cut nuclei must still go."""
    px = 0.05
    img = np.zeros((800, 800), np.float32)
    yy, xx = np.mgrid[:800, :800]
    img[(yy - 400) ** 2 + (xx - 400) ** 2 <= 150**2] = 100   # whole nucleus, kept
    img[(yy - 0) ** 2 + (xx - 650) ** 2 <= 120**2] = 100     # cut at the top edge

    def gappy(im, diameter_px=None, gpu=False):
        lab = label(im > im.mean())
        lab[:2] = 0  # mask stops 2 px (at 0.2 µm/px: 0.4 µm) short of the border
        return lab

    _, df, info = segment_nuclei(img, px, segmenter=gappy, edge_margin_um=1.0)
    assert info["n_raw"] == 2 and info["n_kept"] == 1
    _, _, info0 = segment_nuclei(img, px, segmenter=gappy, edge_margin_um=0.0)
    assert info0["n_kept"] == 2  # the old behaviour kept the sliver
