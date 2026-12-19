import math


def invalid_log_odds(valid_logit: float, invalid_logit: float) -> float:
    """Exact binary log odds before calibration for two single-token labels."""
    result = invalid_logit - valid_logit
    if not math.isfinite(result):
        raise ValueError("Expected finite log odds")
    return result
