"""Validated CSV, JSON Lines, and Parquet loaders with shared contracts."""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable
import pandas as pd
from .exceptions import DataValidationError


class DataLoader(ABC):
    def __init__(self, *, timezone: str = "Asia/Kolkata") -> None: self.timezone = timezone
    @abstractmethod
    def _read(self, path: Path) -> pd.DataFrame: ...

    def load(self, path: str | Path, *, required_columns: Iterable[str] = (), key_columns: Iterable[str] = (),
             timestamp_columns: Iterable[str] = (), non_null_columns: Iterable[str] = ()) -> pd.DataFrame:
        source = Path(path)
        if not source.is_file(): raise DataValidationError(f"input file does not exist: {source}")
        try: frame = self._read(source)
        except Exception as exc: raise DataValidationError(f"could not read {source}: {exc}") from exc
        required = set(required_columns) | set(key_columns) | set(timestamp_columns) | set(non_null_columns)
        missing = sorted(required - set(frame.columns))
        if missing: raise DataValidationError(f"{source} is missing required columns: {missing}")
        for column in non_null_columns:
            count = int(frame[column].isna().sum())
            if count: raise DataValidationError(f"{source}.{column} contains {count} null values")
        for column in timestamp_columns:
            values = pd.to_datetime(frame[column], errors="coerce", utc=True)
            if values.isna().any(): raise DataValidationError(f"{source}.{column} has invalid or missing timestamps")
            frame[column] = values.dt.tz_convert(self.timezone)
        keys = list(key_columns)
        if keys and frame.duplicated(keys, keep=False).any():
            examples = frame.loc[frame.duplicated(keys, keep=False), keys].head(3).to_dict("records")
            raise DataValidationError(f"{source} has duplicate key {keys}; examples={examples}")
        return frame


class CSVLoader(DataLoader):
    def _read(self, path: Path) -> pd.DataFrame: return pd.read_csv(path, low_memory=False)


class JSONLinesLoader(DataLoader):
    def _read(self, path: Path) -> pd.DataFrame: return pd.read_json(path, lines=True)


class ParquetLoader(DataLoader):
    def _read(self, path: Path) -> pd.DataFrame: return pd.read_parquet(path)


def loader_for(path: str | Path, *, timezone: str = "Asia/Kolkata") -> DataLoader:
    registry: dict[str, type[DataLoader]] = {".csv": CSVLoader, ".jsonl": JSONLinesLoader,
                                             ".parquet": ParquetLoader, ".pq": ParquetLoader}
    suffix = Path(path).suffix.lower()
    if suffix not in registry: raise DataValidationError(f"unsupported input format: {suffix or '(no extension)'}")
    return registry[suffix](timezone=timezone)
