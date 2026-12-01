"""Dados do ar via Open-Meteo (sem conta, sem chave).

- Vento e tempo: reanálise ERA5 (ECMWF/Copernicus), grade ~0,25° (~25 km), horária.
  API: https://archive-api.open-meteo.com/v1/archive  (models=era5)
- Qualidade do ar: CAMS global (Copernicus), grade ~0,4°, horária, disponível
  a partir de ago/2022.  API: https://air-quality-api.open-meteo.com/v1/air-quality

Todos os horários são pedidos e devolvidos em UTC (timezone=GMT).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

ERA5_VARS = [
    "wind_speed_10m", "wind_direction_10m",
    "wind_speed_100m", "wind_direction_100m",
    "temperature_2m", "relative_humidity_2m",
]
AQ_VARS = ["pm2_5", "pm10", "carbon_monoxide"]

EARTH_RADIUS_KM = 6371.0


def _request(url: str, params: dict) -> dict:
    import requests
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    if data.get("error"):
        raise ValueError(data.get("reason", "erro na API Open-Meteo"))
    return data


def hourly_to_df(data: dict) -> pd.DataFrame:
    """Converte a resposta 'hourly' do Open-Meteo em DataFrame indexado em UTC."""
    h = data["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time")
    units = data.get("hourly_units", {})
    df.attrs["units"] = {k: v for k, v in units.items() if k != "time"}
    df.attrs["grid_lat"] = data.get("latitude")
    df.attrs["grid_lon"] = data.get("longitude")
    return df


def fetch_era5(lat: float, lon: float, start_date: str, end_date: str,
               variables: list[str] | None = None) -> pd.DataFrame:
    """Vento (m/s, graus 'de onde vem') e tempo do ERA5, horário, em UTC."""
    data = _request(ERA5_URL, {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "hourly": ",".join(variables or ERA5_VARS),
        "models": "era5", "wind_speed_unit": "ms", "timezone": "GMT",
    })
    return hourly_to_df(data)


def fetch_air_quality(lat: float, lon: float, start_date: str, end_date: str,
                      variables: list[str] | None = None) -> pd.DataFrame:
    """PM2.5, PM10 e CO (µg/m³) do CAMS, horário, em UTC."""
    data = _request(AQ_URL, {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "hourly": ",".join(variables or AQ_VARS), "timezone": "GMT",
    })
    return hourly_to_df(data)


def interp_at(df: pd.DataFrame, times, cols: list[str]) -> pd.DataFrame:
    """Interpola linearmente no tempo as colunas `cols` nos instantes `times` (UTC).

    Direções em graus NÃO devem ser interpoladas assim (360° -> 0°): interpole
    u e v e recalcule a direção.
    """
    t = pd.to_datetime(pd.Series(times), utc=True)
    x = df.index.astype("int64").to_numpy() / 1e9
    xi = t.astype("int64").to_numpy() / 1e9
    out = {c: np.interp(xi, x, df[c].astype(float).to_numpy(), left=np.nan, right=np.nan) for c in cols}
    return pd.DataFrame(out, index=t.index)


def destination_point(lat: float, lon: float, bearing_deg: float, dist_km: float) -> tuple[float, float]:
    """Ponto a `dist_km` de (lat, lon) na direção `bearing_deg` (0=N, 90=L)."""
    p1, l1 = math.radians(lat), math.radians(lon)
    b, d = math.radians(bearing_deg), dist_km / EARTH_RADIUS_KM
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540) % 360 - 180
