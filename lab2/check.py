"""ЛР2. Независимая проверка: баланс в каждой вершине, границы на каждой дуге, двойственный сертификат.

Использует только CSV с данными и решением и NumPy; объект солвера не используется.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-7


def load(data_dir: Path, ov: dict | None = None):
    c = pd.read_csv(data_dir / "cost.csv", index_col=0)
    u = pd.read_csv(data_dir / "capacity.csv", index_col=0)
    a = pd.read_csv(data_dir / "supply.csv", index_col=0)["supply"]
    b = pd.read_csv(data_dir / "demand.csv", index_col=0)["demand"]
    ov = ov or {}
    b = b * ov.get("demand_factor", 1.0)
    for (w, s), val in ov.get("cap", {}).items():
        u.loc[w, s] = val
    return c, u, a, b


def check(data_dir: Path, sol_csv: Path, ov: dict | None = None, allow_shortage: bool = False):
    c, u, a, b = load(data_dir, ov)
    sol = pd.read_csv(sol_csv)
    X = np.zeros(c.shape)
    for r in sol.itertuples():
        X[c.index.get_loc(r.source), c.columns.get_loc(r.target)] += r.flow
    rows = []

    def add(name, lhs, sense, rhs):
        if sense == "<=":
            v = max(0.0, lhs - rhs)
        elif sense == ">=":
            v = max(0.0, rhs - lhs)
        else:
            v = abs(lhs - rhs)
        rows.append((name, lhs, sense, rhs, v, v <= TOL * max(1.0, abs(rhs))))

    for i, w in enumerate(c.index):
        add(f"баланс {w}: вывоз <= запас", X[i].sum(), "<=", a[w])
    for j, s in enumerate(c.columns):
        if allow_shortage:
            add(f"баланс {s}: ввоз <= спрос", X[:, j].sum(), "<=", b[s])
        else:
            add(f"баланс {s}: ввоз = спрос", X[:, j].sum(), "=", b[s])
    for i, w in enumerate(c.index):
        for j, s in enumerate(c.columns):
            add(f"дуга {w}->{s}: x >= 0", X[i, j], ">=", 0.0)
            add(f"дуга {w}->{s}: x <= u", X[i, j], "<=", u.iloc[i, j])
    df = pd.DataFrame(rows, columns=["constraint", "lhs", "sense", "rhs", "violation", "ok"])
    cost = float((c.values * X).sum())
    shortage = float(b.sum() - X.sum())
    return df, cost, shortage, X


def dual_certificate(data_dir: Path, potentials_csv: Path, X: np.ndarray, ov: dict | None = None) -> dict:
    """Двойственная к  min c^T x, sum_j x_ij <= a_i, sum_i x_ij = b_j, 0 <= x <= u:
       max sum a_i alpha_i + sum b_j beta_j + sum u_ij gamma_ij,  alpha <= 0, gamma <= 0,
           alpha_i + beta_j + gamma_ij <= c_ij.
    При заданных (alpha, beta) лучшая gamma_ij = min(0, c_ij - alpha_i - beta_j).
    Дополнительно проверяется дополняющая нежёсткость по каждой дуге (лекция 8)."""
    c, u, a, b = load(data_dir, ov)
    pot = pd.read_csv(potentials_csv, index_col=0)["potential"]
    al = pot[c.index].values
    be = pot[c.columns].values
    d = c.values - al[:, None] - be[None, :]           # приведённые стоимости (псевдостоимости)
    gamma = np.minimum(0.0, d)
    dual_obj = float(a.values @ al + b.values @ be + (u.values * gamma).sum())
    primal = float((c.values * X).sum())
    cs = []
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            x, uu, dd = X[i, j], u.iloc[i, j], d[i, j]
            if x <= 1e-7:
                ok = dd >= -1e-6                 # x = 0  =>  d_ij >= 0
            elif x >= uu - 1e-7:
                ok = dd <= 1e-6                  # x = u  =>  d_ij <= 0
            else:
                ok = abs(dd) <= 1e-6             # 0 < x < u  =>  d_ij = 0
            cs.append(ok)
    slack_sup = a.values - X.sum(axis=1)
    cs_sup = bool(np.all((slack_sup <= 1e-7) | (np.abs(al) <= 1e-6)))
    return {"dual_objective": dual_obj, "primal_objective": primal, "gap": abs(dual_obj - primal),
            "alpha_nonpositive": bool(np.all(al <= 1e-9)), "cs_arcs_ok": bool(all(cs)),
            "cs_supply_ok": cs_sup, "reduced_costs": d}


if __name__ == "__main__":
    here = Path(__file__).parent
    sol = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "results" / "solution_base.csv"
    df, cost, short, X = check(here / "data", sol)
    print(df.to_string(index=False))
    print(f"\nВсе ограничения выполнены: {bool(df.ok.all())}; максимальное нарушение {df.violation.max():.3e}")
    print(f"Пересчитанная стоимость: {cost:.2f} руб/нед")
