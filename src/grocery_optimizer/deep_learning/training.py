"""CPU training loop and artifact persistence for the Unit V multi-head model."""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .dataset import DatasetPartitions, make_preprocessor
from .model import DemandSpoilageNetwork


def _to_arrays(frame: pd.DataFrame, preprocessor: Any, feature_columns: list[str], target_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = preprocessor.transform(frame[feature_columns]).astype(np.float32)
    y_demand = (frame["demand_target"].to_numpy(dtype=np.float32) / target_scale).reshape(-1, 1)
    y_spoilage_rate = frame["spoilage_rate_target"].to_numpy(dtype=np.float32).reshape(-1, 1)
    exposure_units = frame["spoilage_exposure_units"].to_numpy(dtype=np.float32).reshape(-1, 1)
    return x, y_demand, y_spoilage_rate, exposure_units


def train_multitask(
    partitions: DatasetPartitions,
    project_root: str | Path,
    *, epochs: int = 8,
    batch_size: int = 256,
    seed: int = 2407,
) -> dict[str, Any]:
    """Fit preprocessing on training rows, train with Adam and save best state."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    root = Path(project_root).resolve()
    train, validation = partitions.split("train"), partitions.split("validation")
    test = partitions.split("test")
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Train, validation, and test partitions must all contain rows")
    if not 5 <= epochs <= 10:
        raise ValueError("Unit V CPU training is bounded to 5-10 epochs")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    device = torch.device("cpu")

    preprocessor = make_preprocessor(partitions.numeric_features, partitions.categorical_features)
    x_train = preprocessor.fit_transform(train[partitions.feature_columns]).astype(np.float32)
    target_scale = max(float(train["demand_target"].mean()), 1.0)
    y_train_demand = (train["demand_target"].to_numpy(dtype=np.float32) / target_scale).reshape(-1, 1)
    y_train_spoilage_rate = train["spoilage_rate_target"].to_numpy(dtype=np.float32).reshape(-1, 1)
    train_exposure_units = train["spoilage_exposure_units"].to_numpy(dtype=np.float32).reshape(-1, 1)
    x_validation, y_validation_demand, y_validation_spoilage_rate, validation_exposure_units = _to_arrays(
        validation, preprocessor, partitions.feature_columns, target_scale
    )

    class JointDataset(Dataset):
        """Tensor dataset with paired targets at a single store/SKU/day grain."""
        def __init__(self, x: np.ndarray, y_demand: np.ndarray, y_spoilage: np.ndarray, exposure_units: np.ndarray) -> None:
            self.x = torch.as_tensor(x, dtype=torch.float32)
            self.y_demand = torch.as_tensor(y_demand, dtype=torch.float32)
            self.y_spoilage = torch.as_tensor(y_spoilage, dtype=torch.float32)
            self.exposure_units = torch.as_tensor(exposure_units, dtype=torch.float32)

        def __len__(self) -> int:
            return int(self.x.shape[0])

        def __getitem__(self, index: int) -> tuple[Any, Any, Any, Any]:
            return self.x[index], self.y_demand[index], self.y_spoilage[index], self.exposure_units[index]

    train_loader = DataLoader(
        JointDataset(x_train, y_train_demand, y_train_spoilage_rate, train_exposure_units),
        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0,
    )
    validation_loader = DataLoader(
        JointDataset(x_validation, y_validation_demand, y_validation_spoilage_rate, validation_exposure_units),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model = DemandSpoilageNetwork(input_features=int(x_train.shape[1]), hidden_sizes=(64, 32)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    demand_loss_fn = nn.SmoothL1Loss()
    positives = int(train["spoilage_units_target"].sum())
    negatives = int((train["spoilage_exposure_units"] - train["spoilage_units_target"]).sum())
    pos_weight_value = min(25.0, max(1.0, negatives / max(positives, 1)))
    spoilage_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device), reduction="none"
    )
    demand_weight, spoilage_weight = 1.0, 1.0

    def run_epoch(loader: Any, training: bool) -> tuple[float, float, float]:
        model.train(training)
        totals = np.zeros(3, dtype=np.float64)
        seen = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch_x, batch_demand, batch_spoilage_rate, batch_exposure_units in loader:
                batch_x = batch_x.to(device)
                batch_demand = batch_demand.to(device)
                batch_spoilage_rate = batch_spoilage_rate.to(device)
                batch_exposure_units = batch_exposure_units.to(device)
                prediction_demand, prediction_spoilage_logits = model(batch_x)
                demand_loss = demand_loss_fn(prediction_demand, batch_demand)
                per_unit_loss = spoilage_loss_fn(prediction_spoilage_logits, batch_spoilage_rate)
                spoilage_loss = (per_unit_loss * batch_exposure_units).sum() / batch_exposure_units.sum().clamp(min=1.0)
                loss = demand_weight * demand_loss + spoilage_weight * spoilage_loss
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                count = int(batch_x.shape[0])
                totals += np.array([loss.item(), demand_loss.item(), spoilage_loss.item()]) * count
                seen += count
        return tuple((totals / max(seen, 1)).tolist())

    history: list[dict[str, float | int]] = []
    best_state = None
    best_validation = float("inf")
    best_epoch = 0
    patience, stale = 3, 0
    for epoch in range(1, epochs + 1):
        train_loss, train_demand_loss, train_spoilage_loss = run_epoch(train_loader, True)
        val_loss, val_demand_loss, val_spoilage_loss = run_epoch(validation_loader, False)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
            "train_demand_loss": train_demand_loss, "validation_demand_loss": val_demand_loss,
            "train_spoilage_loss": train_spoilage_loss, "validation_spoilage_loss": val_spoilage_loss,
        })
        if val_loss < best_validation:
            best_validation = val_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint")

    output = root / "outputs" / "models" / "unit5"
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "demand_spoilage_model.pt"
    torch.save(best_state, model_path)
    preprocessor_path = output / "feature_preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    feature_names = [str(x) for x in preprocessor.get_feature_names_out()]
    (output / "feature_names.json").write_text(json.dumps(feature_names, indent=2) + "\n", encoding="utf-8")
    config = {
        "architecture": "Linear(n,64) -> ReLU -> Linear(64,32) -> ReLU -> demand Linear(32,1)+Softplus and spoilage Linear(32,1) logits",
        "input_features": int(x_train.shape[1]), "hidden_sizes": [64, 32],
        "feature_columns": partitions.feature_columns, "transformed_feature_names": feature_names,
        "target_scale_demand_units": target_scale,
        "demand_loss": "SmoothL1Loss on demand_target / training demand mean; weight=1.0",
        "spoilage_loss": f"per-unit BCEWithLogitsLoss weighted by saleable opening units; training-only pos_weight={pos_weight_value:.6f}; weight=1.0",
        "spoilage_positive_weight": pos_weight_value,
        "optimizer": "Adam(lr=0.001)", "epochs_requested": epochs, "epochs_completed": len(history),
        "best_validation_epoch": best_epoch, "best_validation_combined_loss": best_validation,
        "batch_size": batch_size, "seed": seed, "device": "cpu",
        "preprocessing_fit_partition": "train only",
        "training_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
        "training_spoilage_positive_units": positives, "training_spoilage_negative_units": negatives,
        "target_definitions": partitions.audit["target_definitions"],
        "limitations": ["Synthetic labels and features; spoilage scores are not validated food-safety probabilities.", "The two targets share the same 24-hour decision window but differ in label grain before aggregation."],
        "torch_version": torch.__version__,
    }
    (output / "model_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    report_dir = root / "reports" / "unit5"
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(report_dir / "training_history.csv", index=False)
    return {
        "status": "complete", "model_path": str(model_path.relative_to(root)),
        "preprocessor_path": str(preprocessor_path.relative_to(root)),
        "config_path": str((output / "model_config.json").relative_to(root)),
        "feature_count_after_preprocessing": len(feature_names),
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "spoilage_unit_counts_train": {"positive_units": positives, "negative_units": negatives},
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "best_validation_combined_loss": best_validation,
    }
