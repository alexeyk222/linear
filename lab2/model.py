"""ЛР2, вариант 8. Транспортная задача с ограниченной пропускной способностью маршрутов."""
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
    W: list[str]
    S: list[str]
    cost: np.ndarray      # [i, j], руб/т
    cap: np.ndarray       # [i, j], т/нед
    supply: np.ndarray    # [i], т/нед
    demand: np.ndarray    # [j], т/нед

    def copy(self) -> "Data":
        return Data(list(self.W), list(self.S), self.cost.copy(), self.cap.copy(), self.supply.copy(), self.demand.copy())


def load_data(path: Path = DATA) -> Data:
    c = pd.read_csv(path / "cost.csv", index_col=0)
    u = pd.read_csv(path / "capacity.csv", index_col=0)
    a = pd.read_csv(path / "supply.csv", index_col=0)["supply"]
    b = pd.read_csv(path / "demand.csv", index_col=0)["demand"]
    return Data(list(c.index), list(c.columns), c.values.astype(float), u.values.astype(float),
                a.values.astype(float), b.values.astype(float))


def arcs(d: Data) -> list[tuple[int, int]]:
    return [(i, j) for i in range(len(d.W)) for j in range(len(d.S))]


def build(d: Data, shortage_cost: float | None = None) -> LPModel:
    """Переменные x_ij (по одной на дугу A_i -> B_j); при shortage_cost добавляются дефициты s_j >= 0.

    Строки: 0..m-1 — склады (sum_j x_ij <= a_i), m..m+n-1 — магазины (sum_i x_ij [+ s_j] = b_j).
    """
    m, n = len(d.W), len(d.S)
    E = arcs(d)
    k = len(E) + (n if shortage_cost is not None else 0)
    A = sp.lil_matrix((m + n, k))
    for e, (i, j) in enumerate(E):
        A[i, e] = 1.0
        A[m + j, e] = 1.0
    c = np.array([d.cost[i, j] for i, j in E])
    hi = np.array([d.cap[i, j] for i, j in E])
    names = [f"x[{d.W[i]},{d.S[j]}]" for i, j in E]
    if shortage_cost is not None:
        for j in range(n):
            A[m + j, len(E) + j] = 1.0
        c = np.r_[c, np.full(n, shortage_cost)]
        hi = np.r_[hi, np.full(n, INF)]
        names += [f"short[{s}]" for s in d.S]
    return LPModel(c=c, A=sp.csc_matrix(A), row_lo=np.r_[np.full(m, -INF), d.demand],
                   row_hi=np.r_[d.supply, d.demand], col_lo=np.zeros(k), col_hi=hi, maximize=False,
                   col_names=names, row_names=[f"supply[{w}]" for w in d.W] + [f"demand[{s}]" for s in d.S])
