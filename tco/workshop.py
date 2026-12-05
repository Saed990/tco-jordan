"""Replacement prices of high-voltage batteries reported by a maintenance workshop in Jordan (JOD, min-max).

The model uses the mid-point; the range sets the uncertainty of the battery price (`battery_cost_mult`).
"""

BATTERY_COST_JOD = {
    "hybrid_battery":   (1600, 2300),
    "traction_battery": (4000, 6000),
}
