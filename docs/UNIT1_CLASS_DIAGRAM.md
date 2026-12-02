# Unit I class diagram

```mermaid
classDiagram
    class DataLoader {
        <<abstract>>
        +timezone str
        +load(path, required_columns, key_columns, timestamp_columns, non_null_columns) DataFrame
        #_read(path) DataFrame
    }
    class CSVLoader
    class JSONLinesLoader
    class ParquetLoader
    DataLoader <|-- CSVLoader
    DataLoader <|-- JSONLinesLoader
    DataLoader <|-- ParquetLoader

    class Product {
        <<frozen>>
        +sku_id str
        +category str
        +shelf_life_days int
        +temp_limit_c float
    }
    class InventoryLot {
        +lot_id str
        +store_id str
        -_physical_qty int
        -_quarantined_qty int
        -_temp_exposure_degree_hours float
        +remaining_shelf_life(at) float
        +is_saleable(at) bool
        +sell(qty, at)
        +quarantine(at, qty)
        +remove_waste(qty, kind, at)
        +update_temperature(temp, at, threshold)
    }
    InventoryLot *-- Product : composition

    class BatchLedger {
        +products dict
        +lots dict
        +register_product(product)
        +register_lot(lot)
        +sell_fefo(store, sku, qty, at) list
        +replay(events, snapshots) tuple
    }
    BatchLedger o-- Product : owns catalog
    BatchLedger o-- InventoryLot : owns lots

    class GroceryUnitError
    class DataValidationError
    class InventoryError
    class InvalidInventoryError
    class DuplicateLotError
    class InsufficientStockError
    class ExpiredProductError
    class QuarantinedLotError
    class InvalidTemperatureError
    class SpoilageThresholdError
    GroceryUnitError <|-- DataValidationError
    GroceryUnitError <|-- InventoryError
    InventoryError <|-- InvalidInventoryError
    InventoryError <|-- InsufficientStockError
    InventoryError <|-- ExpiredProductError
    InventoryError <|-- QuarantinedLotError
    InventoryError <|-- InvalidTemperatureError
    InvalidInventoryError <|-- DuplicateLotError
    InvalidTemperatureError <|-- SpoilageThresholdError

    class FeatureBuilder {
        +melt_freshretail_train(sample) DataFrame
        +build(...) dict
    }
    FeatureBuilder ..> BatchLedger : consumes replay snapshots
    FeatureBuilder ..> DataLoader : receives validated tables
```

`InventoryLot` uses composition because each batch belongs to exactly one immutable `Product` master. `BatchLedger` owns registered domain instances. Loaders and exceptions form the required inheritance hierarchies.
