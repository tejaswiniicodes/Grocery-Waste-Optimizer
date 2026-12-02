import numpy as np
import pandas as pd
import pytest

from grocery_optimizer.unit1.exceptions import DataValidationError
from grocery_optimizer.unit1.features import FeatureBuilder


def tz(hours):
    return pd.Timestamp("2026-01-01", tz="Asia/Kolkata") + pd.Timedelta(hours=hours)


def test_train_array_melt_aligns_sales_and_stock_censoring():
    sample = pd.DataFrame({"store_id": [1, 1], "product_id": [10, 11], "dt": ["d1", "d2"],
                           "discount": [.9, 1.0], "hours_sale": [np.arange(24) / 100, np.ones(24)],
                           "hours_stock_status": [np.zeros(24, dtype=int), np.ones(24, dtype=int)]})
    result = FeatureBuilder.melt_freshretail_train(sample)
    assert len(result) == 48
    assert result.loc[(result.product_id == 10) & (result.hour == 1), "normalized_hourly_sale"].iloc[0] == .01
    assert result.loc[result.product_id.eq(11), "stockout_censored"].all()
    assert np.isclose(result.loc[result.product_id.eq(10), "markdown_fraction"], .1).all()
    assert result.origin.eq("real_world_freshretailnet_train").all()


def test_melt_rejects_malformed_hour_array():
    sample = pd.DataFrame({"store_id": [1], "product_id": [2], "dt": ["d"], "discount": [1.0],
                           "hours_sale": [[1, 2]], "hours_stock_status": [list(range(24))]})
    with pytest.raises(DataValidationError, match="24 hourly values"):
        FeatureBuilder.melt_freshretail_train(sample)


def test_backward_sensor_join_never_uses_future_and_flags_stale():
    builder = FeatureBuilder(project_root=".")
    left = pd.DataFrame({"store_id": ["S1", "S1", "S1"], "sku_id": ["P1"] * 3,
                         "storage_zone": ["chiller"] * 3, "decision_ts": [tz(11), tz(14), tz(17)]})
    products = pd.DataFrame({"sku_id": ["P1"], "storage_zone": ["chiller"], "temp_limit_c": [5.]})
    stores = pd.DataFrame({"store_id": ["S1"]})
    sensors = pd.DataFrame({"store_id": ["S1", "S1"], "storage_zone": ["chiller"] * 2,
                            "event_ts": [tz(10), tz(13)], "temp_c": [6., 7.], "humidity_pct": [70., 71.],
                            "sensor_id": ["T1", "T1"]})
    result = builder._sensors(left, products, stores, sensors)
    assert result.loc[0, "sensor_matched_at"] == tz(10)
    assert result.loc[1, "sensor_matched_at"] == tz(13)
    assert result.loc[2, "sensor_value_missing_flag"] == 1
    assert result.loc[2, "sensor_stale_flag"] == 1
    assert (result.sensor_matched_at.dropna() <= result.loc[result.sensor_matched_at.notna(), "decision_ts"]).all()
    assert builder.join_audit[0]["future_matches"] == 0


def test_completed_footfall_interval_and_tolerance_are_backward_only():
    builder = FeatureBuilder(project_root=".")
    left = pd.DataFrame({"store_id": ["S1", "S1"], "decision_ts": [tz(10), tz(14)]})
    footfall = pd.DataFrame({"store_id": ["S1", "S1"], "hour_ts": [tz(9), tz(13)], "customer_count": [8, 22]})
    result = builder._footfall(left, footfall)
    assert result.customer_count.tolist() == [8, 22]
    assert (result.footfall_interval_end <= result.decision_ts).all()
    assert builder.join_audit[0]["future_matches"] == 0


def test_markdown_asof_does_not_use_future_decision():
    builder = FeatureBuilder(project_root=".")
    left = pd.DataFrame({"store_id": ["S1", "S1"], "sku_id": ["P1", "P1"],
                         "decision_ts": [tz(10), tz(12)]})
    markdown = pd.DataFrame({"store_id": ["S1"], "sku_id": ["P1"], "decision_ts": [tz(11)],
                             "markdown_fraction": [.2], "selling_price_inr": [8.]})
    result = builder._markdown(left, markdown)
    assert pd.isna(result.loc[0, "markdown_matched_at"])
    assert result.loc[1, "markdown_matched_at"] == tz(11)
    assert (result.markdown_matched_at.dropna() <= result.loc[result.markdown_matched_at.notna(), "decision_ts"]).all()
    assert builder.join_audit[0]["future_matches"] == 0


def test_dimension_join_cardinality_is_enforced():
    left = pd.DataFrame({"sku_id": ["P1"]})
    duplicate_dimension = pd.DataFrame({"sku_id": ["P1", "P1"], "category": ["Dairy", "Dairy"]})
    with pytest.raises(pd.errors.MergeError):
        left.merge(duplicate_dimension, on="sku_id", validate="many_to_one")
