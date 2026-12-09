"""ЛР1. Независимая проверка решения.

Использует только CSV с данными и CSV с решением (line, shift, product, qty) и NumPy.
Объект солвера и матрица модели не используются: каждое ограничение пересчитывается
по исходной формуле из условия.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-7


def check(data_dir: Path, sol_csv: Path, overrides: dict | None = None) -> tuple[pd.DataFrame, float]:
    rate = pd.read_csv(data_dir / "rate.csv", index_col=0)
    hours = pd.read_csv(data_dir / "line_hours.csv", index_col=0)
    eff = pd.read_csv(data_dir / "shift_efficiency.csv", index_col=0)["efficiency"]
    crew = pd.read_csv(data_dir / "crew.csv", index_col=0)["crew"]
    labor = pd.read_csv(data_dir / "labor.csv", index_col=0)["labor_hours"]
    use = pd.read_csv(data_dir / "material_use.csv", index_col=0)
    stock = pd.read_csv(data_dir / "material_stock.csv", index_col=0)["stock"]
    prod = pd.read_csv(data_dir / "products.csv", index_col=0)
    ov = overrides or {}
    # сценарные изменения задаются явно, как в условии сценария
    hours = hours * ov.get("hours_factor", 1.0)
    for line in ov.get("lines_down", []):
        hours.loc[line, :] = 0.0
    labor = labor * pd.Series(ov.get("labor_factor", {})).reindex(labor.index).fillna(1.0)
    stock = stock * pd.Series(ov.get("stock_factor", {})).reindex(stock.index).fillna(1.0)
    dmax = prod["d_max"] * pd.Series(ov.get("dmax_factor", {})).reindex(prod.index).fillna(1.0)
    dmin = prod["d_min"] * pd.Series(ov.get("dmin_factor", {})).reindex(prod.index).fillna(1.0)

    sol = pd.read_csv(sol_csv)
    Ls, Ss, Ps = list(rate.index), list(hours.columns), list(rate.columns)
    X = np.zeros((len(Ls), len(Ss), len(Ps)))
    for r in sol.itertuples():
        X[Ls.index(r.line), Ss.index(r.shift), Ps.index(r.product)] += r.qty

    rows = []
    def add(name, lhs, sense, rhs):
        viol = max(0.0, lhs - rhs) if sense == "<=" else max(0.0, rhs - lhs)
        rows.append((name, lhs, sense, rhs, viol, viol <= TOL * max(1.0, abs(rhs))))

    for (l, s, p), v in np.ndenumerate(X):
        add(f"x[{Ls[l]},{Ss[s]},{Ps[p]}]>=0", v, ">=", 0.0)
        if rate.iloc[l, p] == 0:
            add(f"x[{Ls[l]},{Ss[s]},{Ps[p]}]=0 (линия не оснащена)", v, "<=", 0.0)
    # машинное время линии, ч
    with np.errstate(divide="ignore", invalid="ignore"):
        tpu = np.where(rate.values > 0, 1.0 / rate.values, 0.0)          # ч/шт при eff=1
    mach = np.einsum("lsp,lp->ls", X, tpu) / eff.values[None, :]
    for l in range(len(Ls)):
        for s in range(len(Ss)):
            add(f"time[{Ls[l]},{Ss[s]}]", mach[l, s], "<=", hours.iloc[l, s])
    lab = (crew.values[:, None] * mach).sum(axis=0)
    for s in range(len(Ss)):
        add(f"labor[{Ss[s]}]", lab[s], "<=", labor.iloc[s])
    q = X.sum(axis=(0, 1))
    mat = use.values @ q
    for k, name in enumerate(use.index):
        add(f"mat[{name}]", mat[k], "<=", stock.iloc[k])
    for p in range(len(Ps)):
        add(f"demand_min[{Ps[p]}]", q[p], ">=", dmin.iloc[p])
        add(f"demand_max[{Ps[p]}]", q[p], "<=", dmax.iloc[p])
    df = pd.DataFrame(rows, columns=["constraint", "lhs", "sense", "rhs", "violation", "ok"])
    obj = float(prod["price"].values @ q)
    return df, obj


if __name__ == "__main__":
    here = Path(__file__).parent
    sol = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "results" / "solution_base.csv"
    df, obj = check(here / "data", sol)
    print(df.to_string(index=False))
    print(f"\nВсе ограничения выполнены: {bool(df.ok.all())}; максимальное нарушение {df.violation.max():.3e}")
    print(f"Пересчитанная целевая функция: {obj:.6f} руб/сут")


def dual_certificate(data_dir: Path, duals_csv: Path, primal_obj: float) -> dict:
    """Независимая проверка оптимальности базового плана по теории двойственности (лекция 7).

    Прямая задача: max c^T x, lo <= Ax <= hi, x >= 0. Двойственная:
    min sum_i (hi_i * y_i^+ - lo_i * y_i^-),  A^T y >= c.
    Столбец A^T y для x[l,s,p] собирается по формулам модели, без матрицы солвера.
    """
    rate = pd.read_csv(data_dir / "rate.csv", index_col=0)
    hours = pd.read_csv(data_dir / "line_hours.csv", index_col=0)
    eff = pd.read_csv(data_dir / "shift_efficiency.csv", index_col=0)["efficiency"]
    crew = pd.read_csv(data_dir / "crew.csv", index_col=0)["crew"]
    labor = pd.read_csv(data_dir / "labor.csv", index_col=0)["labor_hours"]
    use = pd.read_csv(data_dir / "material_use.csv", index_col=0)
    stock = pd.read_csv(data_dir / "material_stock.csv", index_col=0)["stock"]
    prod = pd.read_csv(data_dir / "products.csv", index_col=0)
    y = pd.read_csv(duals_csv, index_col=0)["dual"]

    dual_obj = 0.0
    for name, v in y.items():
        kind, key = name.split("[")[0], name[name.index("[") + 1:-1]
        if kind == "time":
            l, s = key.split(","); hi, lo = hours.loc[l, s], -np.inf
        elif kind == "labor":
            hi, lo = labor.loc[key], -np.inf
        elif kind == "mat":
            hi, lo = stock.loc[key], -np.inf
        else:
            hi, lo = prod.loc[key, "d_max"], prod.loc[key, "d_min"]
        if v > 0:
            dual_obj += hi * v
        elif v < 0:
            assert np.isfinite(lo), f"отрицательная оценка у ограничения без нижней границы: {name}"
            dual_obj += lo * v
    worst = -np.inf
    for l in rate.index:
        for s in hours.columns:
            for p in rate.columns:
                r = rate.loc[l, p]
                if r == 0:
                    continue
                t = 1.0 / (r * eff.loc[s])
                aty = (y[f"time[{l},{s}]"] * t + y[f"labor[{s}]"] * crew.loc[l] * t
                       + sum(y[f"mat[{k}]"] * use.loc[k, p] for k in use.index) + y[f"demand[{p}]"])
                worst = max(worst, prod.loc[p, "price"] - aty)   # должно быть <= 0
    return {"dual_objective": dual_obj, "primal_objective": primal_obj,
            "max_reduced_cost": worst, "dual_feasible": worst <= 1e-6,
            "gap": abs(dual_obj - primal_obj)}
