import numpy as np
import tifffile

from focicounter.io import inspect_image, load_image


def _write_ome(path, data, axes):
    tifffile.imwrite(
        path,
        data,
        ome=True,
        metadata={
            "axes": axes,
            "PhysicalSizeX": 0.1,
            "PhysicalSizeY": 0.1,
            "PhysicalSizeZ": 0.5,
            "Channel": {"Name": ["DAPI", "gH2AX"]},
        },
    )


def test_roundtrip_cyx(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 4000, size=(2, 64, 48), dtype=np.uint16)
    p = tmp_path / "synthetic.ome.tif"
    _write_ome(p, data, "CYX")

    meta = inspect_image(p)
    assert meta["shape"]["C"] == 2
    assert meta["shape"]["Y"] == 64 and meta["shape"]["X"] == 48
    assert meta["channel_names"] == ["DAPI", "gH2AX"]
    assert meta["dtype"] == "uint16"
    assert meta["scene_count"] == 1
    assert abs(meta["physical_pixel_sizes_um"]["X"] - 0.1) < 1e-9
    assert meta["channel_stats"][1]["max"] == float(data[1].max())

    arr, m = load_image(p)
    assert m["array_axes"] == "CYX"
    np.testing.assert_array_equal(arr, data)


def test_roundtrip_czyx(tmp_path):
    data = np.arange(2 * 3 * 16 * 16, dtype=np.uint16).reshape(2, 3, 16, 16)
    p = tmp_path / "synthetic_z.ome.tif"
    _write_ome(p, data, "CZYX")
    arr, m = load_image(p)
    assert m["array_axes"] == "CZYX"
    np.testing.assert_array_equal(arr, data)
