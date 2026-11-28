import json

import numpy as np
import pandas as pd

from hddfs.data import load_dataset


def test_load_dataset_tiny_fixture(tmp_path):
    df = pd.DataFrame(
        {
            "serial_number": ["a", "b", "c"],
            "model": ["m1", "m1", "m2"],
            "date": ["2015-01-01", "2015-02-01", "2015-03-01"],
            "label": [1, 0, 0],
            "smart_5_raw": [3.0, 0.0, 0.0],
            "smart_9_raw": [100.0, 200.0, 300.0],
        }
    )
    path = tmp_path / "drives.parquet"
    df.to_parquet(path)
    (tmp_path / "drives.meta.json").write_text(json.dumps({"n_failed": 1}))

    ds = load_dataset(str(path))
    assert ds.X.dtype == np.float64 and ds.X.shape == (3, 2)
    assert ds.feature_names == ["smart_5_raw", "smart_9_raw"]
    assert ds.y.tolist() == [1, 0, 0]
    assert ds.meta["n_failed"] == 1
    assert not np.isnan(ds.X).any()


def test_pretty_name():
    from hddfs.data import pretty_name

    assert pretty_name("smart_187_raw") == "#187 Reported Uncorrectable"
    assert pretty_name("smart_2_raw") == "#2"
    assert pretty_name("smart_0") == "#0"
    assert pretty_name("smart_3") == "#3"  # synthetic column index, not SMART id 3
    assert pretty_name("other") == "other"
