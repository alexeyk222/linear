"""ЛР1, вариант 8. Загрузка данных и построение ЛП-модели загрузки линий по сменам."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.hs import INF, LPModel  # noqa: E402

DATA = Path(__file__).parent / "data"


@dataclass
class Data:
    lines: list[str]
    shifts: list[str]
    products: list[str]
    materials: list[str]
    rate: np.ndarray        # [l, p], шт/ч
    eff: np.ndarray         # [s]
    hours: np.ndarray       # [l, s], ч
    crew: np.ndarray        # [l], чел.
    labor: np.ndarray       # [s], чел.-ч
    use: np.ndarray         # [k, p]
    stock: np.ndarray       # [k]
    price: np.ndarray       # [p], руб/шт
    dmin: np.ndarray        # [p], шт/сут
    dmax: np.ndarray        # [p], шт/сут

    def copy(self) -> "Data":
        return Data(**{k: (v.copy() if isinstance(v, np.ndarray) else list(v)) for k, v in self.__dict__.items()})


def load_data(path: Path = DATA) -> Data:
    rate = pd.read_csv(path / "rate.csv", index_col=0)
    hours = pd.read_csv(path / "line_hours.csv", index_col=0)
    eff = pd.read_csv(path / "shift_efficiency.csv", index_col=0)["efficiency"]
    crew = pd.read_csv(path / "crew.csv", index_col=0)["crew"]
    labor = pd.read_csv(path / "labor.csv", index_col=0)["labor_hours"]
    use = pd.read_csv(path / "material_use.csv", index_col=0)
    stock = pd.read_csv(path / "material_stock.csv", index_col=0)["stock"]
    prod = pd.read_csv(path / "products.csv", index_col=0)
    return Data(list(rate.index), list(hours.columns), list(rate.columns), list(use.index),
                rate.values.astype(float), eff.values.astype(float), hours.values.astype(float),
                crew.values.astype(float), labor.values.astype(float), use.values.astype(float),
                stock.values.astype(float), prod["price"].values.astype(float),
                prod["d_min"].values.astype(float), prod["d_max"].values.astype(float))


def build(d: Data) -> tuple[LPModel, list[tuple[int, int, int]]]:
    """Переменная x[l,s,p] создаётся только для пар (l,p), где rate[l,p] > 0."""
    L, S, P, K = len(d.lines), len(d.shifts), len(d.products), len(d.materials)
    cols = [(l, s, p) for l in range(L) for s in range(S) for p in range(P) if d.rate[l, p] > 0]
    n = len(cols)
    rows, lo, hi, names = [], [], [], []
    A = sp.lil_matrix((L * S + S + K + P, n))
    r = 0
    # (1) фонд времени линии l в смене s, ч
    for l in range(L):
        for s in range(S):
            for j, (ll, ss, p) in enumerate(cols):
                if ll == l and ss == s:
                    A[r, j] = 1.0 / (d.rate[l, p] * d.eff[s])
            lo.append(-INF); hi.append(d.hours[l, s]); names.append(f"time[{d.lines[l]},{d.shifts[s]}]"); r += 1
    # (2) фонд труда операторов в смене s, чел.-ч
    for s in range(S):
        for j, (l, ss, p) in enumerate(cols):
            if ss == s:
                A[r, j] = d.crew[l] / (d.rate[l, p] * d.eff[s])
        lo.append(-INF); hi.append(d.labor[s]); names.append(f"labor[{d.shifts[s]}]"); r += 1
    # (3) суточный запас материала k
    for k in range(K):
        for j, (l, s, p) in enumerate(cols):
            A[r, j] = d.use[k, p]
        lo.append(-INF); hi.append(d.stock[k]); names.append(f"mat[{d.materials[k]}]"); r += 1
    # (4) спрос: контрактный минимум <= суточный выпуск продукта <= ёмкость рынка
    for p in range(P):
        for j, (l, s, pp) in enumerate(cols):
            if pp == p:
                A[r, j] = 1.0
        lo.append(d.dmin[p]); hi.append(d.dmax[p]); names.append(f"demand[{d.products[p]}]"); r += 1
    c = np.array([d.price[p] for (l, s, p) in cols])
    m = LPModel(c=c, A=sp.csc_matrix(A), row_lo=np.array(lo), row_hi=np.array(hi),
                col_lo=np.zeros(n), col_hi=np.full(n, INF), maximize=True,
                col_names=[f"x[{d.lines[l]},{d.shifts[s]},{d.products[p]}]" for (l, s, p) in cols],
                row_names=names)
    return m, cols


def solution_frame(d: Data, cols, x) -> pd.DataFrame:
    return pd.DataFrame([(d.lines[l], d.shifts[s], d.products[p], float(v)) for (l, s, p), v in zip(cols, x)],
                        columns=["line", "shift", "product", "qty"])
