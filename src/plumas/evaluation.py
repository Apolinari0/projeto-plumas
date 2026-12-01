"""Avaliação da detecção por QUADRO usando o horário de surgimento da pluma.

No FIgLib, quadros com offset < 0 são anteriores ao surgimento visível da
pluma (referência: sem pluma) e quadros com offset >= 0 têm pluma visível
(referência: com pluma). Isso permite medir acertos sem anotar caixas à mão.
Limitação: logo após o offset 0 a pluma é muito pequena; a referência é a
de um observador humano olhando a sequência.
"""
from __future__ import annotations

import pandas as pd


def frame_level_metrics(df: pd.DataFrame, ref_col: str = "has_plume_ref",
                        pred_col: str = "detected") -> dict:
    """Matriz de confusão e métricas por quadro (positivo = tem pluma)."""
    ref = df[ref_col].astype(bool)
    pred = df[pred_col].astype(bool)
    tp = int((ref & pred).sum())
    fp = int((~ref & pred).sum())
    fn = int((ref & ~pred).sum())
    tn = int((~ref & ~pred).sum())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (tp and (prec + rec)) else 0.0
    spec = tn / (fp + tn) if (fp + tn) else float("nan")
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1,
        "false_alarm_rate": 1 - spec,
        # média de recall e especificidade: um modelo que diz "sempre tem pluma"
        # (ou "nunca tem") fica em 0,5, ao contrário do F1, que o premiaria
        "balanced_accuracy": (rec + spec) / 2,
    }


def detection_delay(df: pd.DataFrame, offset_col: str = "offset_s",
                    pred_col: str = "detected", k_consecutive: int = 1) -> float | None:
    """Tempo (s) entre o surgimento da pluma (offset 0) e a primeira detecção.

    Exige `k_consecutive` quadros seguidos detectados (reduz alarmes isolados).
    Devolve None se nunca detectar depois do surgimento.
    """
    d = df.sort_values(offset_col)
    d = d[d[offset_col] >= 0]
    run = 0
    first = None
    for off, det in zip(d[offset_col], d[pred_col].astype(bool)):
        if det:
            if run == 0:
                first = off
            run += 1
            if run >= k_consecutive:
                return float(first)
        else:
            run = 0
    return None
