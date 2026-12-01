"""Testes das fontes de dados (FIgLib, Open-Meteo) e da avaliação por quadro.

Não acessam a rede: usam respostas de exemplo no mesmo formato das APIs.
"""
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plumas import air as A
from plumas import evaluation as E
from plumas import sources as SRC
from plumas import wind as W


# ---------- FIgLib ----------
def test_parse_figlib_frame():
    f = SRC.parse_figlib_frame("1736274241_+00000.jpg")
    assert f["unix_ts"] == 1736274241 and f["offset_s"] == 0
    assert f["t_utc"] == "2025-01-07T18:24:01+00:00"
    assert SRC.parse_figlib_frame("1736271842_-02399.jpg")["offset_s"] == -2399
    with pytest.raises(ValueError):
        SRC.parse_figlib_frame("foto.jpg")


def test_parse_sequence_name():
    s = SRC.parse_sequence_name("20250107_PalisadesFire_69bravo-e-mobo-c")
    assert s == {"date": "20250107", "fire": "PalisadesFire", "camera_id": "69bravo-e-mobo-c", "site_id": "69bravo"}
    # nome de incêndio com '_' no meio
    s = SRC.parse_sequence_name("20241202_mulch_fire_rm-e-mobo-c")
    assert s["fire"] == "mulch_fire" and s["camera_id"] == "rm-e-mobo-c"


def test_sites_js_and_camera_metadata():
    js = """var sites = {
      "tp": {"name": "Toro Peak", "lat": 33.5, "long": -116.4, "elev": 2657,
             "cams": {"tp-s-mobo-c": {"imager": "color", "azimuth": 180, "horizontalView": 90}}}
    };"""
    m = SRC.camera_metadata(SRC.parse_sites_js(js), "tp-s-mobo-c")
    assert m["latitude"] == 33.5 and m["camera_azimuth_deg"] == 180 and m["horizontal_fov_deg"] == 90
    with pytest.raises(KeyError):
        SRC.camera_metadata(SRC.parse_sites_js(js), "tp-n-mobo-c")


# ---------- vento ----------
def test_uv_from_speed_dir_roundtrip():
    u, v = W.uv_from_speed_dir(10, 0)          # vento DE norte sopra para o sul
    assert u == pytest.approx(0, abs=1e-9) and v == pytest.approx(-10)
    u, v = W.uv_from_speed_dir(5, 270)         # DE oeste sopra para leste
    assert u == pytest.approx(5) and v == pytest.approx(0, abs=1e-9)
    for d in (15, 100, 200, 333):
        assert W.wind_from_deg(*W.uv_from_speed_dir(3, d)) == pytest.approx(d)


def test_palisades_case_pushes_right():
    # Santa Ana de NNE (20°) e câmera olhando para leste: fumaça vai para a direita da imagem
    u, v = W.uv_from_speed_dir(7, 20)
    assert W.lateral_wind_component(u, v, 90) > 6


# ---------- Open-Meteo ----------
def _resp():
    return {"latitude": 34.0, "longitude": -118.5,
            "hourly_units": {"time": "iso8601", "u": "m/s"},
            "hourly": {"time": ["2025-01-07T18:00", "2025-01-07T19:00"], "u": [0.0, 10.0]}}


def test_hourly_to_df_and_interp():
    df = A.hourly_to_df(_resp())
    assert str(df.index.tz) == "UTC" and df.attrs["units"] == {"u": "m/s"}
    r = A.interp_at(df, ["2025-01-07T18:30:00+00:00", "2025-01-07T20:00:00Z"], ["u"])
    assert r["u"].iloc[0] == pytest.approx(5.0)
    assert math.isnan(r["u"].iloc[1])           # fora da janela: não extrapola


def test_destination_point():
    lat, lon = A.destination_point(0, 0, 90, 111.195)     # ~1° para leste no equador
    assert lat == pytest.approx(0, abs=1e-6) and lon == pytest.approx(1, abs=1e-3)
    lat, lon = A.destination_point(34, -118, 0, 111.195)  # ~1° para norte
    assert lat == pytest.approx(35, abs=1e-3) and lon == pytest.approx(-118, abs=1e-6)


# ---------- avaliação por quadro ----------
def _seq():
    return pd.DataFrame({
        "offset_s": [-120, -60, 0, 60, 120, 180],
        "has_plume_ref": [False, False, True, True, True, True],
        "detected": [True, False, False, True, False, True],
    })


def test_frame_level_metrics():
    m = E.frame_level_metrics(_seq())
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 2, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(0.5)
    assert m["false_alarm_rate"] == pytest.approx(0.5)
    assert m["balanced_accuracy"] == pytest.approx(0.5)


def test_balanced_accuracy_penalizes_always_yes():
    d = _seq().assign(detected=True)          # "sempre tem pluma"
    m = E.frame_level_metrics(d)
    assert m["f1"] > 0.6 and m["balanced_accuracy"] == pytest.approx(0.5)


def test_detection_delay():
    d = _seq()
    assert E.detection_delay(d) == 60                     # primeira detecção após o surgimento
    assert E.detection_delay(d, k_consecutive=2) is None  # nunca há 2 seguidas
    d.loc[4, "detected"] = True
    assert E.detection_delay(d, k_consecutive=2) == 60
