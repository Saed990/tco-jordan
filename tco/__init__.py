"""Total cost of ownership of gasoline, hybrid and battery-electric cars in Jordan."""
from .params import REGISTER, POWERTRAINS, LABELS, JOD_TO_USD, base_params, uncertain_params, register_table
from .core import tco, tco_breakdown, breakdown_table, lifecycle_ghg

__version__ = "1.0.0"
