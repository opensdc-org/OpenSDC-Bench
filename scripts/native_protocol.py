"""Validate a native measurement independently of whether it met its bound."""
import math


def valid_measurement(row):
    bound = row["alpha"] * (row["max"] - row["min"])
    error = row["max_abs_error"]
    count = row["violations"]
    return (
        math.isfinite(bound) and bound > 0
        and bound == row["absolute_bound"] == row["effective_bound"]
        and row["nonfinite"] == 0 and math.isfinite(error) and error >= 0
        and type(count) is int and 0 <= count <= row["elements"]
        and (error > bound) == (count > 0)
        and row.get("max_error_ratio") == error / bound
        and row["status"] == ("violation" if count else "ok")
    )
