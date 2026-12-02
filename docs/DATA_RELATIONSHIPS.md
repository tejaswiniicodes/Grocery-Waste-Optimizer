# Phase 2 Data Relationships

```mermaid
erDiagram
    STORES ||--o{ LOTS : receives
    PRODUCTS ||--o{ LOTS : stocked_as
    STORES ||--o{ WEATHER : has_daily
    STORES ||--o{ FOOTFALL : has_hourly
    STORES ||--o{ SENSORS : emits
    STORES ||--o{ MARKDOWN_HISTORY : decides
    PRODUCTS ||--o{ MARKDOWN_HISTORY : priced_as
    STORES ||--o{ DEMAND_TRUTH : observes
    PRODUCTS ||--o{ DEMAND_TRUTH : demanded_as
    STORES ||--o{ POS : sells
    PRODUCTS ||--o{ POS : sold_as
    POS ||--|{ SALES_ALLOCATIONS : allocated_to
    LOTS ||--o{ SALES_ALLOCATIONS : consumed_from
    LOTS ||--o{ LOT_EVENTS : records
    LOTS ||--o{ WASTE_EVENTS : discarded_as
    STORES ||--o{ FEATURES : decision_context
    PRODUCTS ||--o{ FEATURES : decision_context
    LOTS ||--o{ FEATURES : decision_context
    STORES ||--o{ DEMAND_FEATURES : forecast_context
    PRODUCTS ||--o{ DEMAND_FEATURES : forecast_context
```

## Keys and joins

- `stores.store_id` and `products.sku_id` are master keys. `lots.lot_id` identifies a receipt lot and has valid store and product foreign keys.
- `pos.event_id` is a sales-line key. `sales_allocations.event_id` references POS and maps its quantity to one or more `lot_id` values. Allocation quantities must sum to POS `qty_sold`.
- `lot_events.event_id` identifies a physical or eligibility event; `event_sequence` breaks ties at equal timestamps. `related_pos_event_id` links a lot `SALE` event back to its POS line.
- `features.parquet` has a lot-decision key `(store_id, lot_id, decision_ts)`. Its demand label is allocated to the lot and reconciles to sales without duplicating a SKU-level target across lots.
- `demand_features.parquet` has a `(store_id, sku_id, decision_ts)` key and a one-hour latent demand label. It is the compatible store/SKU grain for demand forecasting.
- `weather`, `footfall`, and `sensors` relate by their real synthetic store/time/zone keys. They are generated together within the scenario; no source dataset IDs are cross-matched.

All joins between these tables are within the synthetic scenario. No synthetic ID is represented as a key from FreshRetailNet, Grocery Inventory, Kaufland, Mendeley, FAO, or M5.
