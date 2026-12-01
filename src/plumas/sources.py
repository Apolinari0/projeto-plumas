"""Fontes de dados públicas: sequências de câmeras do HPWREN FIgLib.

FIgLib (Fire Ignition images Library, HPWREN/UCSD): sequências de imagens de
câmeras fixas no sul da Califórnia, ~1 imagem por minuto, 40 min antes e 40 min
depois do surgimento visível de uma pluma de incêndio.

Nome de cada imagem: ``<unix_timestamp>_<offset_s>.jpg``
  - unix_timestamp: horário da captura (segundos desde 1970, UTC)
  - offset_s: segundos em relação ao surgimento visível da pluma
    (negativo = antes, sem pluma; >= 0 = pluma visível)

Uso exige crédito: "Imagens: HPWREN (https://hpwren.ucsd.edu/)".
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

FIGLIB_BASE = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data"
SITES_JS_URL = "https://hpwren.ucsd.edu/cameras/sites.js"

_FRAME_RE = re.compile(r"^(\d{9,11})_([+-]\d{5})\.jpg$")


def parse_figlib_frame(name: str) -> dict:
    """'1736274241_+00000.jpg' -> {'unix_ts', 't_utc', 'offset_s'}."""
    m = _FRAME_RE.match(Path(name).name)
    if not m:
        raise ValueError("Nome de quadro FIgLib inválido: " + name)
    ts, off = int(m.group(1)), int(m.group(2))
    t = datetime.fromtimestamp(ts, tz=timezone.utc)
    return {"unix_ts": ts, "t_utc": t.isoformat(timespec="seconds"), "offset_s": off}


def parse_sequence_name(seq: str) -> dict:
    """'20250107_PalisadesFire_69bravo-e-mobo-c' -> data, nome do incêndio, câmera, sítio."""
    date, rest = seq.split("_", 1)
    fire, cam = rest.rsplit("_", 1)
    return {"date": date, "fire": fire, "camera_id": cam, "site_id": cam.split("-")[0]}


def parse_sites_js(text: str) -> dict:
    """Converte o arquivo sites.js do HPWREN (``var sites = {...};``) em dict."""
    start, end = text.index("{"), text.rindex("}") + 1
    return json.loads(text[start:end])


def camera_metadata(sites: dict, camera_id: str) -> dict:
    """Localização e apontamento de uma câmera a partir do sites.js."""
    site_id = camera_id.split("-")[0]
    if site_id not in sites:
        raise KeyError(f"Sítio '{site_id}' não está no sites.js")
    s = sites[site_id]
    cams = s.get("cams", {})
    if camera_id not in cams:
        raise KeyError(f"Câmera '{camera_id}' não está no sítio '{site_id}'")
    c = cams[camera_id]
    return {
        "site_name": s["name"],
        "latitude": float(s["lat"]),
        "longitude": float(s["long"]),
        "elevation_m": float(s.get("elev", 0)),
        "camera_azimuth_deg": float(c["azimuth"]),
        "horizontal_fov_deg": float(c.get("horizontalView", 90)),
        "imager": c.get("imager", ""),
    }


# ---------------------------------------------------------------- rede
def _get(url: str, timeout: int = 60, tries: int = 3) -> bytes:
    import requests
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.content
        except Exception as e:  # rede instável no Colab: tenta de novo
            last = e
            time.sleep(2 * (k + 1))
    raise IOError(f"Falha ao baixar {url}: {last}")


def fetch_sites() -> dict:
    return parse_sites_js(_get(SITES_JS_URL).decode("utf-8"))


def list_figlib_frames(seq: str) -> list[str]:
    """Nomes dos quadros .jpg de uma sequência, em ordem de tempo."""
    html = _get(f"{FIGLIB_BASE}/{seq}/index.html").decode("utf-8", "replace")
    names = sorted(set(re.findall(r"\d{9,11}_[+-]\d{5}\.jpg", html)))
    if not names:
        raise ValueError("Nenhum quadro encontrado para a sequência " + seq)
    return names


def download_figlib_sequence(seq: str, out_dir: str | Path) -> list[Path]:
    """Baixa os quadros de uma sequência (pula os que já existem)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in list_figlib_frames(seq):
        dst = out_dir / f"{seq}__{name}"
        if not dst.exists() or dst.stat().st_size == 0:
            # '+' precisa ser codificado, senão o servidor lê como espaço
            data = _get(f"{FIGLIB_BASE}/{seq}/{name.replace('+', '%2B')}")
            if not data.startswith(b"\xff\xd8"):
                raise IOError(f"Resposta não é JPEG: {seq}/{name}")
            dst.write_bytes(data)
        paths.append(dst)
    return paths
