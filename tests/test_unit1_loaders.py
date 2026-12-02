import json

import pandas as pd
import pytest

from grocery_optimizer.unit1.exceptions import DataValidationError
from grocery_optimizer.unit1.loaders import CSVLoader, DataLoader, JSONLinesLoader, ParquetLoader, loader_for


def test_loader_hierarchy_and_polymorphic_registry(tmp_path):
    assert issubclass(CSVLoader, DataLoader)
    assert issubclass(JSONLinesLoader, DataLoader)
    assert issubclass(ParquetLoader, DataLoader)
    csv = tmp_path / "items.csv"
    csv.write_text("id,ts\n1,2026-01-01T08:00:00+05:30\n", encoding="utf-8")
    frame = loader_for(csv).load(csv, key_columns=["id"], timestamp_columns=["ts"])
    assert str(frame.ts.dtype).startswith("datetime64[ns, Asia/Kolkata]")
    assert isinstance(loader_for(tmp_path / "x.jsonl"), JSONLinesLoader)
    assert isinstance(loader_for(tmp_path / "x.parquet"), ParquetLoader)


def test_csv_jsonl_and_parquet_subclasses_load(tmp_path):
    source = pd.DataFrame({"id": [1, 2], "value": ["a", "b"]})
    csv, jsonl, parquet = tmp_path / "a.csv", tmp_path / "a.jsonl", tmp_path / "a.parquet"
    source.to_csv(csv, index=False)
    source.to_json(jsonl, orient="records", lines=True)
    source.to_parquet(parquet, index=False)
    for loader, path in ((CSVLoader(), csv), (JSONLinesLoader(), jsonl), (ParquetLoader(), parquet)):
        assert loader.load(path, required_columns=["id", "value"], key_columns=["id"]).equals(source)


def test_missing_columns_duplicate_keys_and_bad_timestamps_fail(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("id,ts\n1,not-a-date\n1,also-bad\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="missing required columns"):
        CSVLoader().load(path, required_columns=["needed"])
    with pytest.warns(UserWarning), pytest.raises(DataValidationError, match="invalid or missing timestamps"):
        CSVLoader().load(path, timestamp_columns=["ts"])
    path.write_text("id\n1\n1\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="duplicate key"):
        CSVLoader().load(path, key_columns=["id"])


def test_missing_file_and_unsupported_extension_fail(tmp_path):
    with pytest.raises(DataValidationError, match="does not exist"):
        CSVLoader().load(tmp_path / "missing.csv")
    with pytest.raises(DataValidationError, match="unsupported input format"):
        loader_for(tmp_path / "items.xls")
