import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

legacy_path = Path(__file__).resolve().parents[2] / "shap" / "utils" / "_legacy.py"
spec = importlib.util.spec_from_file_location("legacy_module", legacy_path)
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)

DenseData = legacy.DenseData
DenseDataWithIndex = legacy.DenseDataWithIndex
IdentityLink = legacy.IdentityLink
Instance = legacy.Instance
InstanceWithIndex = legacy.InstanceWithIndex
LogitLink = legacy.LogitLink
convert_to_data = legacy.convert_to_data
convert_to_instance = legacy.convert_to_instance
convert_to_instance_with_index = legacy.convert_to_instance_with_index
convert_to_link = legacy.convert_to_link


def test_convert_to_instance_returns_same_instance():
    inst = Instance(np.array([[1, 2]]), None)
    result = convert_to_instance(inst)
    assert result is inst


def test_convert_to_instance_wraps_raw_value():
    arr = np.array([[1, 2]])
    result = convert_to_instance(arr)
    assert isinstance(result, Instance)
    assert result.group_display_values is None
    np.testing.assert_array_equal(result.x, arr)


def test_convert_to_instance_with_index_creates_expected_object():
    arr = np.array([[1, 2]])
    result = convert_to_instance_with_index(
        arr,
        column_name=["a", "b"],
        index_value=[10],
        index_name="row_id",
    )
    assert isinstance(result, InstanceWithIndex)
    assert result.column_name == ["a", "b"]
    assert result.index_value == [10]
    assert result.index_name == "row_id"


def test_instance_with_index_convert_to_df():
    inst = InstanceWithIndex(
        x=np.array([[1, 2]]),
        column_name=["a", "b"],
        index_value=[10],
        index_name="row_id",
        group_display_values=None,
    )
    df = inst.convert_to_df()
    assert list(df.columns) == ["a", "b"]
    assert df.index.name == "row_id"
    assert df.index.tolist() == [10]
    assert df.loc[10, "a"] == 1
    assert df.loc[10, "b"] == 2


def test_convert_to_link_identity():
    link = convert_to_link("identity")
    assert isinstance(link, IdentityLink)
    assert str(link) == "identity"


def test_convert_to_link_logit():
    link = convert_to_link("logit")
    assert isinstance(link, LogitLink)
    assert str(link) == "logit"


def test_convert_to_link_invalid_raises_type_error():
    with pytest.raises(TypeError, match="Passed link object must be a subclass"):
        convert_to_link("invalid-link")


def test_identity_link_round_trip():
    x = np.array([0.1, 0.5, 0.9])
    y = IdentityLink.f(x)
    z = IdentityLink.finv(y)
    np.testing.assert_allclose(z, x)


def test_logit_link_round_trip():
    x = np.array([0.1, 0.5, 0.9])
    y = LogitLink.f(x)
    z = LogitLink.finv(y)
    np.testing.assert_allclose(z, x, atol=1e-10)


def test_convert_to_data_from_ndarray():
    arr = np.array([[1, 2], [3, 4]])
    result = convert_to_data(arr)
    assert isinstance(result, DenseData)
    np.testing.assert_array_equal(result.data, arr)
    assert result.group_names == ["0", "1"]


def test_convert_to_data_from_series():
    s = pd.Series([1, 2], index=["a", "b"])
    result = convert_to_data(s)
    assert isinstance(result, DenseData)
    assert result.group_names == ["a", "b"]
    assert result.data.shape == (1, 2)


def test_convert_to_data_from_dataframe_without_index():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    result = convert_to_data(df, keep_index=False)
    assert isinstance(result, DenseData)
    assert result.group_names == ["a", "b"]


def test_convert_to_data_from_dataframe_with_index():
    df = pd.DataFrame(
        {"a": [1, 2], "b": [3, 4]},
        index=pd.Index([10, 20], name="row_id"),
    )
    result = convert_to_data(df, keep_index=True)
    assert isinstance(result, DenseDataWithIndex)
    assert result.group_names == ["a", "b"]
    assert result.index_name == "row_id"
    np.testing.assert_array_equal(result.index_value, np.array([10, 20]))


def test_convert_to_data_invalid_type_raises_type_error():
    with pytest.raises(TypeError, match="Unknown type passed as data object"):
        convert_to_data("not-valid")