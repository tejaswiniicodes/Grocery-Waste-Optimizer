"""A real RDD quantity aggregation paired with an equivalent DataFrame query."""
from __future__ import annotations

from operator import add
from typing import Any


def run_rdd_demo(pos_df: Any) -> dict[str, Any]:
    """Aggregate positive POS quantities per store/SKU using Spark RDD operations.

    ``map``, ``filter``, ``map`` and ``reduceByKey`` are lazy transformations.
    ``count``, ``take`` and ``collect`` are actions that execute the lineage.
    """
    source = pos_df.select("store_id", "sku_id", "qty_sold").rdd
    keyed = (
        source
        .map(lambda row: (str(row.store_id), str(row.sku_id), int(row.qty_sold)))
        .filter(lambda row: row[2] > 0)
        .map(lambda row: ((row[0], row[1]), row[2]))
        .reduceByKey(add)
    )
    result_count = keyed.count()
    sample = keyed.take(5)
    collected = sorted(keyed.collect())

    dataframe_rows = (
        pos_df.filter("qty_sold > 0")
        .groupBy("store_id", "sku_id")
        .sum("qty_sold")
        .collect()
    )
    dataframe = sorted(
        ((str(row["store_id"]), str(row["sku_id"])), int(row["sum(qty_sold)"]))
        for row in dataframe_rows
    )
    agreement = collected == dataframe
    if not agreement:
        raise AssertionError("RDD and DataFrame POS quantity aggregations differ")
    return {
        "result_keys": result_count,
        "rdd_collect_rows": len(collected),
        "rdd_sample": [
            {"store_id": key[0], "sku_id": key[1], "quantity": quantity}
            for key, quantity in sorted(sample)
        ],
        "total_quantity": int(sum(value for _, value in collected)),
        "dataframe_rows": len(dataframe),
        "rdd_dataframe_agree": agreement,
    }
