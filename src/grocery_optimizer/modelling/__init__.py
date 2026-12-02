"""Unit II demand models, evaluation and forecasting helpers."""

__all__ = ["forecast_metrics", "predict_demand", "predict_candidate_demands"]


def __getattr__(name):
    if name == "forecast_metrics":
        from .evaluation import forecast_metrics
        return forecast_metrics
    if name in {"predict_demand", "predict_candidate_demands"}:
        from . import forecasting
        return getattr(forecasting, name)
    raise AttributeError(name)
