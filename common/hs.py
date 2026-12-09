"""Тонкая обёртка над highspy: передача модели в матричном виде, решение, чтение ответа.

Модель задаётся так, как её принимает HiGHS:
    opt  c^T x,   row_lo <= A x <= row_hi,   col_lo <= x <= col_hi,
    x_j целые для j из integrality.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import highspy
import numpy as np
import scipy.sparse as sp

INF = highspy.kHighsInf


@dataclass
class LPModel:
    c: np.ndarray
    A: sp.csc_matrix
    row_lo: np.ndarray
    row_hi: np.ndarray
    col_lo: np.ndarray
    col_hi: np.ndarray
    maximize: bool = False
    integer: np.ndarray | None = None      # булев массив: True = целая переменная
    col_names: list[str] = field(default_factory=list)
    row_names: list[str] = field(default_factory=list)


@dataclass
class Result:
    status: str
    objective: float | None
    x: np.ndarray | None
    row_dual: np.ndarray | None
    col_dual: np.ndarray | None
    row_value: np.ndarray | None
    info: dict
    seconds: float
    highs: highspy.Highs


def _to_highs_lp(m: LPModel) -> highspy.HighsLp:
    A = sp.csc_matrix(m.A)
    A.sort_indices()
    lp = highspy.HighsLp()
    lp.num_col_ = A.shape[1]
    lp.num_row_ = A.shape[0]
    lp.col_cost_ = np.asarray(m.c, dtype=float)
    lp.col_lower_ = np.asarray(m.col_lo, dtype=float)
    lp.col_upper_ = np.asarray(m.col_hi, dtype=float)
    lp.row_lower_ = np.asarray(m.row_lo, dtype=float)
    lp.row_upper_ = np.asarray(m.row_hi, dtype=float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    lp.sense_ = highspy.ObjSense.kMaximize if m.maximize else highspy.ObjSense.kMinimize
    if m.integer is not None and np.any(m.integer):
        lp.integrality_ = [highspy.HighsVarType.kInteger if f else highspy.HighsVarType.kContinuous
                           for f in m.integer]
    if m.col_names:
        lp.col_names_ = list(m.col_names)
    if m.row_names:
        lp.row_names_ = list(m.row_names)
    return lp


def solve(m: LPModel, log_file: str | None = None, options: dict | None = None,
          relax: bool = False) -> Result:
    """Решить модель. relax=True снимает требование целочисленности (LP-релаксация)."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", log_file is not None)
    h.setOptionValue("log_to_console", False)
    if log_file is not None:
        from pathlib import Path
        Path(log_file).unlink(missing_ok=True)       # HiGHS дописывает в файл, начинаем с чистого
        h.setOptionValue("log_file", log_file)
    for k, v in (options or {}).items():
        h.setOptionValue(k, v)
    if relax:
        m = LPModel(**{**m.__dict__, "integer": None})
    h.passModel(_to_highs_lp(m))
    t0 = time.perf_counter()
    h.run()
    sec = time.perf_counter() - t0
    status = h.modelStatusToString(h.getModelStatus())
    info = h.getInfo()
    inf = {
        "simplex_iterations": info.simplex_iteration_count,
        "ipm_iterations": info.ipm_iteration_count,
        "mip_nodes": info.mip_node_count,
        "mip_gap": info.mip_gap,
        "mip_dual_bound": info.mip_dual_bound,
        "primal_status": h.solutionStatusToString(info.primal_solution_status),
    }
    has_x = info.primal_solution_status == 2  # kSolutionStatusFeasible
    if has_x:
        s = h.getSolution()
        x = np.array(s.col_value)
        rv = np.array(s.row_value)
        is_mip = m.integer is not None and np.any(m.integer)
        rd = None if is_mip else np.array(s.row_dual)
        cd = None if is_mip else np.array(s.col_dual)
        obj = info.objective_function_value
    else:
        x = rd = cd = rv = None
        obj = None
    return Result(status, obj, x, rd, cd, rv, inf, sec, h)
