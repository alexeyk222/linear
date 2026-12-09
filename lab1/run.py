"""ЛР1, вариант 8: загрузка производственных линий со сменами (максимум выпуска).

Одна команда воспроизводит все результаты:  python run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from common.hs import INF, LPModel, solve  # noqa: E402
from common.texout import Macros, num, sci, table  # noqa: E402

import check  # noqa: E402
import generate_data  # noqa: E402
from model import Data, build, load_data, solution_frame  # noqa: E402

RES = HERE / "results"
OPTS = {"solver": "simplex", "simplex_strategy": 1, "presolve": "on", "random_seed": 0}  # двойственный симплекс

SCEN = {
    "base": ("Базовый", {}),
    "deficit": ("Дефицитный: поставка M1 $-20\\,\\%$", {"stock_factor": {"M1": 0.8}}),
    "stress1": ("Стрессовый 1: M1 $-40\\,\\%$ и отказ линии L1", {"stock_factor": {"M1": 0.6}, "lines_down": ["L1"]}),
    "stress2": ("Стрессовый 2: M1 $-40\\,\\%$ и контрактные минимумы $+50\\,\\%$",
                {"stock_factor": {"M1": 0.6}, "dmin_factor": {p: 1.5 for p in ["P1", "P2", "P3", "P4"]}}),
}


def apply(d: Data, ov: dict) -> Data:
    d = d.copy()
    for ln in ov.get("lines_down", []):
        d.hours[d.lines.index(ln), :] = 0.0
    for k, f in ov.get("stock_factor", {}).items():
        d.stock[d.materials.index(k)] *= f
    for s, f in ov.get("labor_factor", {}).items():
        d.labor[d.shifts.index(s)] *= f
    for p, f in ov.get("dmin_factor", {}).items():
        d.dmin[d.products.index(p)] *= f
    for p, f in ov.get("dmax_factor", {}).items():
        d.dmax[d.products.index(p)] *= f
    return d


def output_by_product(d: Data, cols, x) -> np.ndarray:
    q = np.zeros(len(d.products))
    for (l, s, p), v in zip(cols, x):
        q[p] += v
    return q


def elastic(m: LPModel, rows: list[int]) -> tuple[float, np.ndarray]:
    """Эластичный фильтр: нижние границы строк rows ослабляются на u_i >= 0, минимизируется sum u_i."""
    import scipy.sparse as sp
    k = len(rows)
    E = sp.lil_matrix((m.A.shape[0], k))
    for j, i in enumerate(rows):
        E[i, j] = 1.0
    A = sp.hstack([m.A, E]).tocsc()
    mm = LPModel(c=np.r_[np.zeros(m.A.shape[1]), np.ones(k)], A=A, row_lo=m.row_lo, row_hi=m.row_hi,
                 col_lo=np.zeros(A.shape[1]), col_hi=np.r_[m.col_hi, np.full(k, INF)], maximize=False)
    r = solve(mm, options=OPTS)
    return r.objective, r.x[m.A.shape[1]:]


def main() -> None:
    if not (HERE / "data" / "rate.csv").exists():
        generate_data.main()
    import shutil
    shutil.rmtree(RES, ignore_errors=True)
    RES.mkdir()
    d0 = load_data()
    M = Macros()
    summary = []
    plans = {}
    base = None
    for key, (title, ov) in SCEN.items():
        d = apply(d0, ov)
        m, cols = build(d)
        r = solve(m, log_file=str(RES / f"highs_{key}.log"), options=OPTS)
        row = {"scenario": key, "title": title, "status": r.status, "objective": r.objective,
               "simplex_iterations": r.info["simplex_iterations"], "seconds": r.seconds}
        if r.x is not None:
            sol = solution_frame(d, cols, r.x)
            sol.to_csv(RES / f"solution_{key}.csv", index=False)
            df, obj = check.check(HERE / "data", RES / f"solution_{key}.csv", ov)
            df.to_csv(RES / f"check_{key}.csv", index=False)
            row.update(check_ok=bool(df.ok.all()), max_violation=float(df.violation.max()),
                       objective_recomputed=obj)
            q = output_by_product(d, cols, r.x)
            for p, name in enumerate(d.products):
                row[f"q_{name}"] = q[p]
            plans[key] = (d, m, cols, r)
        summary.append(row)
        if key == "base":
            base = (d, m, cols, r)
        if r.status == "Infeasible":
            # IIS (iis_strategy=2 — поиск по LP) и эластичный фильтр по контрактным минимумам
            r2 = solve(m, options={**OPTS, "iis_strategy": 2})
            st, iis = r2.highs.getIis()
            bound = {1: "free", 2: "lower", 3: "upper", 4: "boxed"}
            iis_rows = [(m.row_names[i], bound.get(int(b), str(b))) for i, b in zip(iis.row_index_, iis.row_bound_)]
            n_cols = len(iis.col_index_)
            dem_rows = [i for i, n in enumerate(m.row_names) if n.startswith("demand")]
            short, u = elastic(m, dem_rows)
            json.dump({"iis_rows": iis_rows, "iis_cols": n_cols, "elastic_total_shortfall": short,
                       "elastic_by_product": dict(zip(d.products, map(float, u)))},
                      open(RES / f"iis_{key}.json", "w"), ensure_ascii=False, indent=2)
            # независимая проверка несовместимости: минимальный расход M1 на контрактные минимумы
            need = float(d.use[0] @ d.dmin)
            M[f"IisBNeed"] = num(need, 1)
            M[f"IisBStock"] = num(float(d.stock[0]), 1)
            M["IisBGap"] = num(need - float(d.stock[0]), 1)
            M[f"IisBShort"] = num(short, 2)
            for p, name in enumerate(d.products):
                M[f"IisBShort{chr(65 + p)}"] = num(float(u[p]), 2)
            M[f"IisBRows"] = ", ".join(n.replace("_", r"\_") for n, _ in iis_rows)
            M[f"IisBCols"] = str(n_cols)
    pd.DataFrame(summary).to_csv(RES / "scenarios.csv", index=False)

    # ---------- базовый сценарий: план, оценки, ranging ----------
    d, m, cols, r = base
    sol = solution_frame(d, cols, r.x)
    piv = sol.pivot_table(index=["line", "shift"], columns="product", values="qty", aggfunc="sum").fillna(0.0)
    rows = []
    for (ln, sh), vals in piv.iterrows():
        li, si = d.lines.index(ln), d.shifts.index(sh)
        cells = []
        for p, pn in enumerate(d.products):
            cells.append("---" if d.rate[li, p] == 0 else num(float(vals.get(pn, 0.0)), 1))
        load = sum(vals.get(pn, 0.0) / (d.rate[li, p] * d.eff[si]) for p, pn in enumerate(d.products) if d.rate[li, p] > 0)
        rows.append([ln, sh] + cells + [num(load, 2), num(d.hours[li, si], 1)])
    table(RES / "tab_plan.tex", ["Линия", "Смена"] + d.products + ["Загрузка, ч", "Фонд, ч"], rows, "llrrrrrr")

    st, rg = r.highs.getRanging()
    duals = pd.DataFrame({"constraint": m.row_names, "lhs": r.row_value, "lo": m.row_lo, "hi": m.row_hi,
                          "dual": r.row_dual, "range_dn": rg.row_bound_dn.value_, "range_up": rg.row_bound_up.value_})
    duals.to_csv(RES / "duals_base.csv", index=False)
    duals[["constraint", "dual"]].to_csv(RES / "duals_only_base.csv", index=False)

    # проверка теневых цен конечными разностями (перерешивание с b_i +- h)
    fd = []
    for i, name in enumerate(m.row_names):
        y = r.row_dual[i]
        if abs(y) < 1e-9:
            continue
        b = m.row_hi[i] if y > 0 else m.row_lo[i]
        h = 1e-3 * max(1.0, abs(b))
        z = []
        for sgn in (+1, -1):
            mm, _ = build(d)
            if y > 0:
                mm.row_hi[i] = b + sgn * h
            else:
                mm.row_lo[i] = b + sgn * h
            z.append(solve(mm, options=OPTS).objective)
        right, left = (z[0] - r.objective) / h, (r.objective - z[1]) / h
        fd.append({"constraint": name, "bound": "hi" if y > 0 else "lo", "b": b, "dual": y,
                   "slope_right": right, "slope_left": left,
                   "range_dn": rg.row_bound_dn.value_[i], "range_up": rg.row_bound_up.value_[i]})
    fd = pd.DataFrame(fd)
    fd.to_csv(RES / "shadow_prices_check.csv", index=False)
    unit = {"time": "руб/ч", "labor": "руб/(чел.-ч)", "mat": "руб/кг", "demand": "руб/шт"}
    rows = []
    for t in fd.itertuples():
        nm = t.constraint.replace("demand", "спрос").replace("time", "время").replace("labor", "труд").replace("mat", "материал")
        if t.bound == "lo":
            nm += r" (мин.)"
        gain = t.dual * ((t.range_up - t.b) if t.bound == "hi" else (t.range_dn - t.b))
        rows.append([nm, num(t.b, 1), num(t.dual, 2), unit[t.constraint.split("[")[0]],
                     num(t.slope_left, 2), num(t.slope_right, 2), f"[{num(t.range_dn, 2)};\\ {num(t.range_up, 2)}]",
                     num(gain, 0)])
    table(RES / "tab_duals.tex", ["Ограничение", "$b_i$", "$y_i$", "ед.", "$\\Delta z/\\Delta b$ слева",
                                   "$\\Delta z/\\Delta b$ справа", "Диапазон $b_i$", "Эффект, руб"], rows, "lrrlrrlr")
    M["NActive"] = str(len(fd))
    M["MaxFdErr"] = sci(float(np.max(np.abs(np.r_[fd.slope_left - fd.dual, fd.slope_right - fd.dual]))))

    # двойственный сертификат оптимальности (независимый код)
    cert = check.dual_certificate(HERE / "data", RES / "duals_only_base.csv",
                                  check.check(HERE / "data", RES / "solution_base.csv")[1])
    json.dump(cert, open(RES / "dual_certificate_base.json", "w"), indent=2, default=float)
    M["DualObj"] = num(cert["dual_objective"], 2)
    M["DualGap"] = sci(cert['gap'])
    M["MaxRc"] = sci(cert['max_reduced_cost'])

    # нулевые переменные: приведённые оценки
    rc = pd.DataFrame({"var": m.col_names, "x": r.x, "reduced_cost": r.col_dual})
    rc.to_csv(RES / "reduced_costs_base.csv", index=False)
    zero = rc[rc.x < 1e-7]
    M["NVars"] = str(len(cols))
    M["NPos"] = str(int((r.x > 1e-7).sum()))
    M["NZero"] = str(len(zero))
    M["NZeroStrict"] = str(int((zero.reduced_cost < -1e-7).sum()))
    M["NZeroTie"] = str(int((zero.reduced_cost.abs() <= 1e-7).sum()))
    rows = [[t.var.replace("x[", "").replace("]", ""), num(t.reduced_cost, 2)]
            for t in zero.sort_values("reduced_cost").itertuples()]
    table(RES / "tab_zero.tex", ["$(l,s,p)$", "$\\bar c_j$, руб/шт"], rows, "lr")

    # альтернативные оптимумы: максимизируем каждую нулевую переменную с нулевой оценкой при z >= z*
    import scipy.sparse as sp
    alt = []
    for j in zero[zero.reduced_cost.abs() <= 1e-7].index:
        A = sp.vstack([m.A, sp.csr_matrix(m.c.reshape(1, -1))]).tocsc()
        cj = np.zeros(len(cols)); cj[j] = 1.0
        mm = LPModel(c=cj, A=A, row_lo=np.r_[m.row_lo, r.objective - 1e-6], row_hi=np.r_[m.row_hi, INF],
                     col_lo=m.col_lo, col_hi=m.col_hi, maximize=True)
        ra = solve(mm, options=OPTS)
        alt.append({"var": m.col_names[j], "max_value_at_optimum": ra.objective})
    alt = pd.DataFrame(alt)
    alt.to_csv(RES / "alternative_optima.csv", index=False)
    M["NAlt"] = str(int((alt.max_value_at_optimum > 1e-4).sum())) if len(alt) else "0"
    rows = [[t.var.replace("x[", "").replace("]", ""), num(t.max_value_at_optimum, 1)] for t in alt.itertuples()]
    table(RES / "tab_alt.tex", ["$(l,s,p)$", "$\\max x_j$ при $z=z^*$, шт"], rows, "lr")

    # диапазон выпуска каждого продукта на множестве оптимальных планов
    qr = []
    for p, pn in enumerate(d.products):
        cq = np.array([1.0 if pp == p else 0.0 for (_, _, pp) in cols])
        A = sp.vstack([m.A, sp.csr_matrix(m.c.reshape(1, -1))]).tocsc()
        vals = []
        for mx in (False, True):
            mm = LPModel(c=cq, A=A, row_lo=np.r_[m.row_lo, r.objective - 1e-6], row_hi=np.r_[m.row_hi, INF],
                         col_lo=m.col_lo, col_hi=m.col_hi, maximize=mx)
            vals.append(solve(mm, options=OPTS).objective)
        qr.append({"product": pn, "q_min": vals[0], "q_max": vals[1]})
    qr = pd.DataFrame(qr)
    qr.to_csv(RES / "output_range_at_optimum.csv", index=False)
    M["QSpread"] = sci(float((qr.q_max - qr.q_min).abs().max()))

    # сверка другим алгоритмом: метод внутренней точки (с кроссовером)
    ri = solve(m, log_file=str(RES / "highs_base_ipm.log"), options={"solver": "ipm", "presolve": "on"})
    M["ZIpm"] = num(ri.objective, 2)
    M["ItIpm"] = str(ri.info["ipm_iterations"])
    M["IpmDiff"] = sci(abs(ri.objective - r.objective))

    # ---------- сводка сценариев ----------
    q0 = output_by_product(d, cols, r.x)
    y_m1 = float(duals.set_index("constraint").loc["mat[M1]", "dual"])
    rows = []
    for row in summary:
        key = row["scenario"]
        if row["objective"] is None:
            rows.append([row["title"], "infeasible", "---", "---"] + ["---"] * len(d.products))
            continue
        dz = row["objective"] - summary[0]["objective"]
        rows.append([row["title"], row["status"].lower(), num(row["objective"], 0), num(dz, 0, sign=True)]
                    + [num(row[f"q_{p}"], 1) for p in d.products])
    table(RES / "tab_scen.tex", ["Сценарий", "Статус", "$z^*$, руб", "$\\Delta z$, руб"] + d.products,
          rows, "p{5.2cm}lrrrrrr")

    # прогноз по теневой цене M1 для дефицитного сценария
    dfc = next(s for s in summary if s["scenario"] == "deficit")
    db = -0.2 * d0.stock[0]
    M["DefDb"] = num(db, 0)
    M["DefPred"] = num(y_m1 * db, 0)
    M["DefFact"] = num(dfc["objective"] - summary[0]["objective"], 0)
    M["YMOne"] = num(y_m1, 2)
    row_m1 = duals.set_index("constraint").loc["mat[M1]"]
    M["MOneDn"] = num(row_m1.range_dn, 2)
    M["MOneUp"] = num(row_m1.range_up, 2)
    # кривая z(b_M1): кусочно-линейная вогнутая функция
    grid = np.linspace(0.5, 1.2, 71) * d0.stock[0]
    zs = []
    for b in grid:
        dd = d0.copy(); dd.stock[0] = b
        mm, _ = build(dd)
        zs.append(solve(mm, options=OPTS).objective)
    pd.DataFrame({"stock_M1": grid, "z": zs}).to_csv(RES / "z_vs_M1.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(grid, np.array(zs) / 1e6, color="#1f4e79", lw=1.8, label="$z^*(b_{M1})$, перерешивание")
    bb = np.array([row_m1.range_dn, row_m1.range_up])
    ax.plot(grid, (r.objective + y_m1 * (grid - d0.stock[0])) / 1e6, "--", color="#c55a11", lw=1.2,
            label=f"прогноз по теневой цене $y_{{M1}}$")
    ax.axvspan(*bb, color="#c55a11", alpha=0.12, label="диапазон устойчивости базиса")
    ax.axvline(d0.stock[0], color="gray", lw=0.8)
    ax.axvline(0.8 * d0.stock[0], color="gray", lw=0.8, ls=":")
    ax.set_xlabel("запас гранулята M1, кг/сут")
    ax.set_ylabel("выпуск $z^*$, млн руб/сут")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "z_vs_M1.pdf")

    # ---------- дополнительное задание: диапазоны устойчивости цен продуктов ----------
    x0 = r.x.copy()

    def same_plan(price_p: int, value: float) -> bool:
        dd = d.copy(); dd.price[price_p] = value
        mm, _ = build(dd)
        rr = solve(mm, options=OPTS)
        # план считается тем же, если он остаётся оптимальным при новой цене:
        # z(x0) при новых ценах совпадает с новым оптимумом
        return abs(float(mm.c @ x0) - rr.objective) <= 1e-7 * max(1.0, abs(rr.objective))

    pr_rows = []
    for p, pn in enumerate(d.products):
        c0 = d.price[p]
        lim = []
        for direction in (-1, +1):
            lo_, hi_ = 0.0, c0 * 3                       # поиск границы делением отрезка пополам
            if same_plan(p, c0 + direction * hi_ if direction > 0 else max(0.0, c0 - hi_)):
                lim.append(np.inf if direction > 0 else c0)
                continue
            for _ in range(50):
                mid = 0.5 * (lo_ + hi_)
                val = c0 + direction * mid
                if val < 0 or not same_plan(p, val):
                    hi_ = mid
                else:
                    lo_ = mid
            lim.append(lo_)
        pr_rows.append({"product": pn, "price": c0, "dec": lim[0], "inc": lim[1]})
    pr = pd.DataFrame(pr_rows)
    pr.to_csv(RES / "price_ranges.csv", index=False)
    rows = [[t.product, num(t.price, 0), num(t.dec, 2), num(t.inc, 2) if np.isfinite(t.inc) else "$\\infty$",
             f"[{num(t.price - t.dec, 2)};\\ {num(t.price + t.inc, 2) if np.isfinite(t.inc) else '$+\\infty$'}]"]
            for t in pr.itertuples()]
    table(RES / "tab_price_ranges.tex", ["Продукт", "Цена, руб/шт", "Допуст. снижение", "Допуст. рост",
                                         "Диапазон цены"], rows, "lrrrl")

    # отказ L1 при дефиците M1 -40 %: сравнение с тем же дефицитом без отказа
    dm = apply(d0, {"stock_factor": {"M1": 0.6}})
    mm, _ = build(dm)
    M["ZMOnly"] = num(solve(mm, options=OPTS).objective, 2)

    # округление базового плана вниз до целых штук
    sol_r = solution_frame(d, cols, np.floor(r.x + 1e-9))
    sol_r.to_csv(RES / "solution_base_rounded.csv", index=False)
    dfr, objr = check.check(HERE / "data", RES / "solution_base_rounded.csv")
    M["RoundObj"] = num(objr, 0)
    M["RoundLoss"] = num(100 * (r.objective - objr) / r.objective, 3)
    M["RoundOk"] = "выполнены" if dfr.ok.all() else "нарушены: " + ", ".join(dfr[~dfr.ok].constraint)

    # загрузка линии L2 за сутки (часы работы / фонд времени)
    li = d.lines.index("L2")
    used = sum(v / (d.rate[l, p] * d.eff[s_]) for (l, s_, p), v in zip(cols, r.x) if l == li)
    M["LTwoUsed"] = num(used, 2)
    M["LTwoFund"] = num(float(d.hours[li].sum()), 1)
    M["LTwoLoad"] = num(100 * used / d.hours[li].sum(), 1)

    # ---------- таблицы исходных данных ----------
    rows = []
    for l, ln in enumerate(d0.lines):
        rows.append([ln] + [num(d0.rate[l, p], 0) if d0.rate[l, p] > 0 else "---" for p in range(len(d0.products))]
                    + [num(d0.hours[l, s], 1) for s in range(len(d0.shifts))] + [num(d0.crew[l], 0)])
    table(RES / "tab_data_lines.tex", ["Линия"] + [f"$r_{{l,{p}}}$" for p in d0.products]
          + [f"$H_{{l,{s}}}$" for s in d0.shifts] + ["$n_l$"], rows, "lrrrrrrrr")
    rows = [[p, num(d0.price[k], 0), num(d0.dmin[k], 0), num(d0.dmax[k], 0)]
            + [num(d0.use[m_, k], 2) for m_ in range(len(d0.materials))] for k, p in enumerate(d0.products)]
    rows.append(["Запас $R_k$", "", "", ""] + [num(v, 0) for v in d0.stock])
    table(RES / "tab_data_products.tex", ["Продукт", "$c_p$, руб/шт", "$\\underline d_p$, шт", "$\\overline d_p$, шт",
                                          "$a_{M1,p}$, кг/шт", "$a_{M2,p}$, компл./шт"], rows, "lrrrrr")
    rows = [[s_, num(d0.eff[k], 2), num(d0.labor[k], 0)] for k, s_ in enumerate(d0.shifts)]
    table(RES / "tab_data_shifts.tex", ["Смена", "$e_s$", "$W_s$, чел.-ч"], rows, "lrr")

    # ---------- макросы для отчёта ----------
    b0 = summary[0]
    M["ZBase"] = num(b0["objective"], 2)
    M["ZBaseR"] = num(b0["objective_recomputed"], 2)
    M["ItBase"] = str(b0["simplex_iterations"])
    M["MaxViolBase"] = sci(b0['max_violation'])
    M["NRows"] = str(m.A.shape[0])
    M["NNz"] = str(m.A.nnz)
    for s in summary:
        tag = {"base": "Base", "deficit": "Def", "stress1": "StrA", "stress2": "StrB"}[s["scenario"]]
        M[f"Status{tag}"] = s["status"]
        if s["objective"] is not None:
            M[f"Z{tag}"] = num(s["objective"], 2)
            M[f"Chk{tag}"] = "выполнены" if s["check_ok"] else "НАРУШЕНЫ"
            M[f"Viol{tag}"] = sci(s['max_violation'])
            for p in d.products:
                M[f"Q{tag}{chr(64 + int(p[1]))}"] = num(s[f"q_{p}"], 1)
    import highspy
    M["HighsVersion"] = highspy.Highs().version()
    M.write(RES / "numbers.tex")
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
