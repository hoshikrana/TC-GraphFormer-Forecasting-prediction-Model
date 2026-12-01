"""Minimal geodetic utility for TC-GraphFormer inference serving."""
import math
from typing import Tuple


def displacement_to_geodetic(
    lat0: float, lon0: float, dx_km: float, dy_km: float
) -> Tuple[float, float]:
    R_earth = 6371.0
    d_lat_deg = (dy_km / R_earth) * (180.0 / math.pi)
    lat1 = lat0 + d_lat_deg
    cos_lat = max(1e-4, math.cos(math.radians(lat0)))
    d_lon_deg = (dx_km / (R_earth * cos_lat)) * (180.0 / math.pi)
    lon1 = (lon0 + d_lon_deg + 360.0) % 360.0
    return float(lat1), float(lon1)
