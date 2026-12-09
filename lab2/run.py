"""ЛР2, вариант 8: план перевозок с ограниченной пропускной способностью маршрутов.

Одна команда воспроизводит все результаты:  python run.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from common.hs import INF, LPModel, solve  # noqa: E402
from common.texout import Macros, num, sci, table  # noqa: E402

import check  # noqa: E402
import generate_data  # noqa: E402
from model import Data, arcs, build, load_data  # noqa: E402

RES = HERE / "results"
OPTS = {"solver": "simplex", "simplex_strategy": 1, "presolve": "on", "random_seed": 0}
TRUCK = 20.0          # грузоподъёмность рейса, т (доп. задание)


def apply(d: Data, ov: dict) -> Data:
    d = d.copy()
    d.demand = d.demand * ov.get("demand_factor", 1.0)
    for (w, s), v in ov.get("cap", {}).items():
        d.cap[d.W.index(w), d.S.index(s)] = v
    return d


def save_solution(d: Data, x: np.ndarray, path: Path) -> None:
    E = arcs(d)
    pd.DataFrame([(d.W[i], d.S[j], float(v)) for (i, j), v in zip(E, x[:len(E)])],
                 columns=["source", "target", "flow"]).to_csv(path, index=False)


def max_flow_cut(d: Data):
    """Независимая проверка допустимости по теореме о максимальном потоке (лекция 10):
    план существует <=> максимальный поток s -> склады -> магазины -> t равен суммарному спросу."""
    import networkx as nx
    G = nx.DiGraph()
    for i, w in enumerate(d.W):
        G.add_edge("s", w, capacity=float(d.supply[i]))
    for j, s in enumerate(d.S):
        G.add_edge(s, "t", capacity=float(d.demand[j]))
    for i, w in enumerate(d.W):
        for j, s in enumerate(d.S):
            G.add_edge(w, s, capacity=float(d.cap[i, j]))
    val, (S_, T_) = nx.minimum_cut(G, "s", "t")
    cut = sorted((u_, v_) for u_ in S_ for v_ in G.successors(u_) if v_ in T_)
    return val, sorted(S_ - {"s"}), cut


def elastic(d: Data):
    """Двухэтапный эластичный расчёт при несовместимости: (1) минимум суммарного дефицита,
    (2) минимум стоимости при этом дефиците."""
    m = build(d, shortage_cost=0.0)
    n_x = len(arcs(d))
    c1 = np.r_[np.zeros(n_x), np.ones(len(d.S))]
    r1 = solve(LPModel(**{**m.__dict__, "c": c1}), options=OPTS)
    import scipy.sparse as sp
    A = sp.vstack([m.A, sp.csr_matrix(c1.reshape(1, -1))]).tocsc()
    m2 = LPModel(c=np.r_[m.c[:n_x], np.zeros(len(d.S))], A=A, row_lo=np.r_[m.row_lo, -INF],
                 row_hi=np.r_[m.row_hi, r1.objective + 1e-7], col_lo=m.col_lo, col_hi=m.col_hi)
    r2 = solve(m2, options=OPTS)
    return r1.objective, r2


def greedy(d: Data):
    """Жадная эвристика: маршруты по возрастанию тарифа, по каждому — максимум возможного."""
    t0 = time.perf_counter()
    a, b = d.supply.copy(), d.demand.copy()
    X = np.zeros_like(d.cost)
    for e in np.argsort(d.cost, axis=None, kind="stable"):
        i, j = np.unravel_index(e, d.cost.shape)
        q = min(a[i], b[j], d.cap[i, j])
        if q > 0:
            X[i, j] = q; a[i] -= q; b[j] -= q
    return X, time.perf_counter() - t0, b


def repair(d: Data, X: np.ndarray):
    """Достройка жадного плана до допустимого: увеличивающие пути по кратчайшему числу дуг
    в остаточной сети (алгоритм Эдмондса-Карпа, лекция 10). Стоимость при этом не учитывается."""
    from collections import deque
    t0 = time.perf_counter()
    X = X.copy()
    m, n = X.shape
    paths = 0
    while True:
        out, inn = X.sum(axis=1), X.sum(axis=0)
        # вершины: 0 = s, 1..m = склады, m+1..m+n = магазины, m+n+1 = t
        def res(u_, v_):
            if u_ == 0 and 1 <= v_ <= m:
                return d.supply[v_ - 1] - out[v_ - 1]
            if 1 <= u_ <= m and v_ == 0:
                return out[u_ - 1]
            if 1 <= u_ <= m and m < v_ <= m + n:
                return d.cap[u_ - 1, v_ - m - 1] - X[u_ - 1, v_ - m - 1]
            if m < u_ <= m + n and 1 <= v_ <= m:
                return X[v_ - 1, u_ - m - 1]
            if m < u_ <= m + n and v_ == m + n + 1:
                return d.demand[u_ - m - 1] - inn[u_ - m - 1]
            if u_ == m + n + 1 and m < v_ <= m + n:
                return inn[v_ - m - 1]
            return 0.0
        N = m + n + 2
        prev = {0: None}
        q = deque([0])
        while q and (m + n + 1) not in prev:
            u_ = q.popleft()
            for v_ in range(N):
                if v_ not in prev and res(u_, v_) > 1e-9:
                    prev[v_] = u_
                    q.append(v_)
        if (m + n + 1) not in prev:
            break
        path, v_ = [], m + n + 1
        while prev[v_] is not None:
            path.append((prev[v_], v_)); v_ = prev[v_]
        delta = min(res(u_, v_) for u_, v_ in path)
        for u_, v_ in path:
            if 1 <= u_ <= m and m < v_ <= m + n:
                X[u_ - 1, v_ - m - 1] += delta
            elif m < u_ <= m + n and 1 <= v_ <= m:
                X[v_ - 1, u_ - m - 1] -= delta
        paths += 1
    return X, time.perf_counter() - t0, paths


def draw(d: Data, X: np.ndarray, path: Path, title: str, closed=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m, n = len(d.W), len(d.S)
    yW = np.linspace(0.85, 0.15, m)
    yS = np.linspace(0.92, 0.08, n)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for i in range(m):
        for j in range(n):
            x, u = X[i, j], d.cap[i, j]
            p0, p1 = (0.08, yW[i]), (0.92, yS[j])
            if closed is not None and (d.W[i], d.S[j]) in (closed if isinstance(closed, list) else [closed]):
                ax.plot(*zip(p0, p1), color="black", lw=1.2, ls=(0, (2, 2)), zorder=1)
                continue
            if x <= 0.05:
                ax.plot(*zip(p0, p1), color="#cfcfcf", lw=0.6, zorder=0)
                continue
            sat = x >= u - 1e-7
            col = "#c00000" if sat else "#1f4e79"
            ax.plot(*zip(p0, p1), color=col, lw=0.6 + 3.0 * x / d.cap.max(), alpha=0.85, zorder=1)
            t = 0.50 + 0.12 * i                   # столбец меток для каждого склада свой
            px, py = p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])
            ax.text(px, py, f"{x:.0f}/{u:.0f}", fontsize=6.5, ha="center", va="center", color=col,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9), zorder=3)
    for i in range(m):
        ax.add_patch(plt.Rectangle((0.0, yW[i] - 0.035), 0.08, 0.07, fc="#ddebf7", ec="#1f4e79", zorder=2))
        ax.text(0.04, yW[i], f"{d.W[i]}\n{X[i].sum():.0f}/{d.supply[i]:.0f}", ha="center", va="center", fontsize=7.5, zorder=4)
    for j in range(n):
        ax.add_patch(plt.Circle((0.95, yS[j]), 0.042, fc="#fbe5d6", ec="#c55a11", zorder=2))
        ax.text(0.95, yS[j], f"{d.S[j]}\n{d.demand[j]:.0f}", ha="center", va="center", fontsize=7.5, zorder=4)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(0.0, 1.0); ax.axis("off")
    ax.set_title(title, fontsize=10)
    ax.plot([], [], color="#1f4e79", lw=2, label="поток $x_{ij}/u_{ij}$, т/нед")
    ax.plot([], [], color="#c00000", lw=2, label="насыщенная дуга ($x_{ij}=u_{ij}$)")
    ax.plot([], [], color="#cfcfcf", lw=1, label="дуга без потока")
    if closed is not None:
        ax.plot([], [], color="black", lw=1.2, ls=(0, (2, 2)), label="закрытая дуга")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    if not (HERE / "data" / "cost.csv").exists():
        generate_data.main()
    import shutil
    shutil.rmtree(RES, ignore_errors=True)
    RES.mkdir()
    d0 = load_data()
    M = Macros()
    E = arcs(d0)

    # ---------- базовый сценарий ----------
    m0 = build(d0)
    r0 = solve(m0, log_file=str(RES / "highs_base.log"), options=OPTS)
    assert r0.status == "Optimal"
    X0 = r0.x.reshape(len(d0.W), len(d0.S))
    save_solution(d0, r0.x, RES / "solution_base.csv")
    df, cost, short, Xc = check.check(HERE / "data", RES / "solution_base.csv")
    df.to_csv(RES / "check_base.csv", index=False)
    pot = pd.Series(np.r_[r0.row_dual], index=d0.W + d0.S, name="potential").rename_axis("node")
    pot.to_csv(RES / "potentials_base.csv")
    cert = check.dual_certificate(HERE / "data", RES / "potentials_base.csv", Xc)
    Dred = cert.pop("reduced_costs")
    json.dump(cert, open(RES / "dual_certificate_base.json", "w"), indent=2, default=float)
    M["ZBase"] = num(r0.objective, 0)
    M["ZBaseR"] = num(cost, 2)
    M["ItBase"] = str(r0.info["simplex_iterations"])
    M["ChkBase"] = "выполнены" if df.ok.all() else "НАРУШЕНЫ"
    M["NChecks"] = str(len(df))
    M["ViolBase"] = sci(df.violation.max())
    M["DualObj"] = num(cert["dual_objective"], 2)
    M["DualGap"] = sci(cert['gap'])
    M["CsOk"] = "выполнена" if cert["cs_arcs_ok"] and cert["cs_supply_ok"] else "НАРУШЕНА"
    M["TotDem"] = num(d0.demand.sum(), 0)
    M["TotSup"] = num(d0.supply.sum(), 0)
    M["TotCap"] = num(d0.cap.sum(), 0)

    # сверка другим алгоритмом: сетевой симплекс NetworkX (целочисленные данные)
    import networkx as nx
    G = nx.DiGraph()
    G.add_node("src", demand=-int(d0.demand.sum()))
    for i, w in enumerate(d0.W):
        G.add_edge("src", w, capacity=int(d0.supply[i]), weight=0)
    for j, s in enumerate(d0.S):
        G.add_node(s, demand=int(d0.demand[j]))
    for (i, j) in E:
        G.add_edge(d0.W[i], d0.S[j], capacity=int(d0.cap[i, j]), weight=int(d0.cost[i, j]))
    nx_cost, _ = nx.network_simplex(G)
    M["ZNx"] = num(nx_cost, 0)
    M["NxDiff"] = num(abs(nx_cost - r0.objective), 2)

    # таблица плана
    rows = []
    for i, w in enumerate(d0.W):
        cells = []
        for j in range(len(d0.S)):
            x, u = X0[i, j], d0.cap[i, j]
            s = num(x, 0)
            if x > 1e-9 and x >= u - 1e-7:
                s = r"\textbf{" + s + "}"
            cells.append(s + "/" + num(u, 0))
        rows.append([w] + cells + [num(X0[i].sum(), 0) + "/" + num(d0.supply[i], 0)])
    rows.append(["Спрос"] + [num(v, 0) for v in d0.demand] + [num(d0.demand.sum(), 0)])
    table(RES / "tab_plan.tex", ["", *d0.S, "Вывоз/запас"], rows, "lrrrrrrr")
    rows = [[w] + [num(v, 0) for v in d0.cost[i]] for i, w in enumerate(d0.W)]
    table(RES / "tab_cost.tex", ["$c_{ij}$", *d0.S], rows, "lrrrrrr")

    # потенциалы и приведённые стоимости
    rows = [[w, num(pot[w], 0)] for w in d0.W] + [[s, num(pot[s], 0)] for s in d0.S]
    table(RES / "tab_pot.tex", ["Узел", "$\\alpha_i$, $\\beta_j$"], rows, "lr")
    rows = [[w] + [num(Dred[i, j], 0) for j in range(len(d0.S))] for i, w in enumerate(d0.W)]
    table(RES / "tab_red.tex", ["$\\Delta_{ij}$", *d0.S], rows, "lrrrrrr")

    # узкие места: насыщенные дуги, их теневые цены (проверка конечной разностью)
    bott = []
    for (i, j) in E:
        x, u = X0[i, j], d0.cap[i, j]
        if x > 1e-9 and x >= u - 1e-7:
            vals = []
            for dlt in (+1.0, -1.0):
                dd = d0.copy(); dd.cap[i, j] = u + dlt
                vals.append(solve(build(dd), options=OPTS).objective)
            bott.append({"arc": f"{d0.W[i]}->{d0.S[j]}", "flow": x, "cap": u, "cost": d0.cost[i, j],
                         "reduced": Dred[i, j], "dz_plus1": vals[0] - r0.objective,
                         "dz_minus1": vals[1] - r0.objective})
    bott = pd.DataFrame(bott).sort_values("reduced")
    # перераспределение потоков при +1 т лимита самой ценной дуги
    ib, jb = min(((i, j) for (i, j) in E if X0[i, j] > 1e-9 and X0[i, j] >= d0.cap[i, j] - 1e-7),
                 key=lambda e: Dred[e])
    dd = d0.copy(); dd.cap[ib, jb] += 1
    X1 = solve(build(dd), options=OPTS).x.reshape(X0.shape)
    parts = []
    for (i, j) in E:
        dv = X1[i, j] - X0[i, j]
        if abs(dv) > 1e-9:
            parts.append(f"{d0.W[i]}$\\to${d0.S[j]} ({'+' if dv > 0 else '$-$'}{abs(dv):.0f} т, {d0.cost[i, j]:.0f} руб/т)")
    M["BestArc"] = f"{d0.W[ib]}$\\to${d0.S[jb]}"
    M["BestCycle"] = ", ".join(parts)
    bott.to_csv(RES / "bottlenecks.csv", index=False)
    rows = [[t.arc.replace("->", r"$\to$"), num(t.flow, 0), num(t.cost, 0), num(t.reduced, 0),
             num(t.dz_plus1, 0, sign=True), num(t.dz_minus1, 0, sign=True)] for t in bott.itertuples()]
    table(RES / "tab_bott.tex", ["Дуга", "$x_{ij}=u_{ij}$", "$c_{ij}$", "$\\Delta_{ij}$",
                                 r"$\Delta z$ при $u{+}1$", r"$\Delta z$ при $u{-}1$"], rows, "lrrrrr")
    M["NSat"] = str(len(bott))
    at_bound = (X0 <= 1e-9) | (X0 >= d0.cap - 1e-7)
    M["NInterior"] = str(int((~at_bound).sum()))
    M["NTieNonbasic"] = str(int((at_bound & (np.abs(Dred) < 1e-9)).sum()))
    M["NBasicSlack"] = str(int((d0.supply - X0.sum(axis=1) > 1e-7).sum()))
    M["NPos"] = str(int((X0 > 1e-9).sum()))
    M["NArcs"] = str(len(E))
    # склады: активные ограничения по запасу
    sup_rows = []
    for i, w in enumerate(d0.W):
        sup_rows.append([w, num(X0[i].sum(), 0), num(d0.supply[i], 0), num(d0.supply[i] - X0[i].sum(), 0), num(pot[w], 0)])
    table(RES / "tab_sup.tex", ["Склад", "Вывоз", "Запас", "Остаток", r"$\alpha_i$, руб/т"], sup_rows, "lrrrr")

    draw(d0, X0, RES / "network_base.pdf", "Базовый план перевозок, т/нед")

    # ---------- сценарии ----------
    flows = sorted([(X0[i, j], X0[i, j] / d0.cap[i, j], i, j) for (i, j) in E], reverse=True)
    xm, _, im, jm = flows[0]
    hot = (d0.W[im], d0.S[jm])
    _, _, i2, j2 = flows[1]
    hot2 = (d0.W[i2], d0.S[j2])
    M["HotArcB"] = f"{hot2[0]}$\\to${hot2[1]}"
    M["HotFlowB"] = num(flows[1][0], 0)
    M["HotRed"] = num(float(Dred[im, jm]), 0)
    M["OvlPred"] = num(float(-Dred[im, jm] * d0.cap[im, jm] / 2), 0, sign=True)
    M["FailPred"] = num(float(-Dred[im, jm] * d0.cap[im, jm]), 0, sign=True)
    M["HotArc"] = f"{hot[0]}$\\to${hot[1]}"
    M["HotFlow"] = num(xm, 0)
    M["HotCap"] = num(d0.cap[im, jm], 0)
    scen = {
        "base": ("Базовый", {}),
        "overload": (f"Перегрузка: $u$ дуги {hot[0]}$\\to${hot[1]} уменьшена вдвое", {"cap": {hot: d0.cap[im, jm] / 2}}),
        "failure": (f"Отказ дуги {hot[0]}$\\to${hot[1]}", {"cap": {hot: 0.0}}),
        "demand": ("Дефицитный: спрос $+20\\,\\%$", {"demand_factor": 1.2}),
        "stress": (f"Стрессовый: спрос $+20\\,\\%$ и отказ дуг {hot[0]}$\\to${hot[1]}, {hot2[0]}$\\to${hot2[1]}",
                   {"demand_factor": 1.2, "cap": {hot: 0.0, hot2: 0.0}}),
    }
    summ = []
    for key, (title, ov) in scen.items():
        d = apply(d0, ov)
        r = solve(build(d), log_file=str(RES / f"highs_{key}.log"), options=OPTS)
        mf, side, cut = max_flow_cut(d)
        row = {"scenario": key, "title": title, "status": r.status, "cost": r.objective,
               "maxflow": mf, "total_demand": d.demand.sum()}
        if r.x is not None:
            save_solution(d, r.x, RES / f"solution_{key}.csv")
            dfk, ck, sk, Xk = check.check(HERE / "data", RES / f"solution_{key}.csv", ov)
            dfk.to_csv(RES / f"check_{key}.csv", index=False)
            row.update(check_ok=bool(dfk.ok.all()), max_violation=float(dfk.violation.max()), cost_recomputed=ck,
                       changed_arcs=int((np.abs(Xk - X0) > 1e-7).sum()),
                       saturated=int(((Xk >= d.cap - 1e-7) & (Xk > 1e-9)).sum()))
            if key == "failure":
                draw(d, Xk, RES / "network_failure.pdf", f"План после отказа дуги {hot[0]}→{hot[1]}, т/нед", closed=hot)
            if key == "demand":
                M["SatDem"] = str(row["saturated"])
                draw(d, Xk, RES / "network_demand.pdf", "План при росте спроса на 20 %, т/нед")
                potk = r.row_dual
                M["DemPotMax"] = num(float(np.max(potk[len(d.W):])), 0)
        else:
            short, r2 = elastic(d)
            save_solution(d, r2.x, RES / f"solution_{key}_elastic.csv")
            dfk, ck, sk, Xk = check.check(HERE / "data", RES / f"solution_{key}_elastic.csv", ov, allow_shortage=True)
            dfk.to_csv(RES / f"check_{key}_elastic.csv", index=False)
            shortage_by = d.demand - Xk.sum(axis=0)
            row.update(elastic_shortage=short, elastic_cost=r2.objective, check_ok=bool(dfk.ok.all()),
                       max_violation=float(dfk.violation.max()), cost_recomputed=ck,
                       shortage_by_store=dict(zip(d.S, map(float, shortage_by))), cut_side=side,
                       cut_arcs=[f"{a}->{b}" for a, b in cut])
            draw(d, Xk, RES / f"network_{key}_elastic.pdf", "Стрессовый сценарий: максимально возможная поставка, т/нед",
                 closed=[hot, hot2])
            Tst = [x for x in d.S if x not in side]
            Tw = [w for w in d.W if w not in side]
            Sw = [w for w in d.W if w in side]
            M["CutTW"] = ", ".join(Tw)
            M["CutTWSupply"] = num(float(sum(d.supply[d.W.index(w)] for w in Tw)), 1)
            M["CutSW"] = ", ".join(Sw)
            M["CutArcCap"] = num(float(sum(d.cap[d.W.index(w), d.S.index(x)] for w in Sw for x in Tst)), 1)
            M["CutInCap"] = num(float(sum(d.supply[d.W.index(w)] for w in Tw)
                                      + sum(d.cap[d.W.index(w), d.S.index(x)] for w in Sw for x in Tst)), 1)
            M["CutSStoresDem"] = num(float(sum(d.demand[d.S.index(x)] for x in d.S if x in side)), 1)
            M["CutTStores"] = ", ".join(Tst)
            M["CutTDemand"] = num(float(sum(d.demand[d.S.index(x)] for x in Tst)), 1)
            M["CutCap"] = num(mf, 1)
        summ.append(row)
    json.dump(summ, open(RES / "scenarios.json", "w"), ensure_ascii=False, indent=2, default=float)
    pd.DataFrame(summ).drop(columns=[c for c in ["shortage_by_store", "cut_side", "cut_arcs"] if c in pd.DataFrame(summ)]) \
        .to_csv(RES / "scenarios.csv", index=False)
    rows = []
    for s in summ:
        st = s["status"].lower()
        if s["cost"] is not None:
            rows.append([s["title"], st, num(s["cost"], 0), num(s["cost"] - r0.objective, 0, sign=True),
                         num(s["maxflow"], 1) + " / " + num(s["total_demand"], 1), str(s["changed_arcs"]), str(s["saturated"])])
        else:
            rows.append([s["title"], st, "---", "---", num(s["maxflow"], 1) + " / " + num(s["total_demand"], 1), "---", "---"])
    table(RES / "tab_scen.tex", ["Сценарий", "Статус", "$z^*$, руб/нед", r"$\Delta z$", "max-flow / спрос, т",
                                 "Изм. дуг", "Насыщ."], rows, "p{5.0cm}lrrrrr")
    tags = {"overload": "Ovl", "failure": "Fail", "demand": "Dem", "stress": "Str"}
    for s in summ[1:]:
        t = tags[s["scenario"]]
        M[f"Status{t}"] = s["status"]
        M[f"MaxFlow{t}"] = num(s["maxflow"], 1)
        M[f"TotDem{t}"] = num(s["total_demand"], 1)
        M[f"Chk{t}"] = "выполнены" if s.get("check_ok") else "НАРУШЕНЫ"
        if s["cost"] is not None:
            M[f"Z{t}"] = num(s["cost"], 0)
            M[f"DZ{t}"] = num(s["cost"] - r0.objective, 0, sign=True)
            M[f"DZP{t}"] = num(100 * (s["cost"] - r0.objective) / r0.objective, 1)
        else:
            M[f"Short{t}"] = num(s["elastic_shortage"], 1)
            M[f"ElCost{t}"] = num(s["elastic_cost"], 0)
            M[f"CutSide{t}"] = ", ".join(s["cut_side"])
            M[f"CutArcs{t}"] = ", ".join(a.replace("->", r"$\to$") for a in s["cut_arcs"])
            sb = {k: v for k, v in s["shortage_by_store"].items() if v > 1e-7}
            M[f"ShortBy{t}"] = ", ".join(f"{k}: {num(v, 1)}" for k, v in sb.items())

    # предельный равномерный рост спроса, при котором план ещё существует (по максимальному потоку)
    lo_, hi_ = 1.0, 2.0
    for _ in range(60):
        mid = 0.5 * (lo_ + hi_)
        dd = d0.copy(); dd.demand = d0.demand * mid
        if max_flow_cut(dd)[0] >= dd.demand.sum() - 1e-9:
            lo_ = mid
        else:
            hi_ = mid
    M["LamMax"] = num(100 * (lo_ - 1), 2)
    dd = d0.copy(); dd.demand = d0.demand * (lo_ + 1e-4)
    M["LamCut"] = ", ".join([x for x in d0.S if x not in max_flow_cut(dd)[1]])

    # ---------- жадная эвристика ----------
    Xg, tg, rem = greedy(d0)
    gcost = float((d0.cost * Xg).sum())
    t_lp = r0.seconds
    M["GreedyUnmet"] = num(float(rem.sum()), 1)
    M["GreedyCost"] = num(gcost, 0)
    M["GreedyTime"] = num(tg * 1e3, 2)
    M["LpTime"] = num(t_lp * 1e3, 2)
    Xr, tr, npaths = repair(d0, Xg)
    save_solution(d0, Xr.reshape(-1), RES / "solution_greedy_repaired.csv")
    dfg, rcost, rshort, _ = check.check(HERE / "data", RES / "solution_greedy_repaired.csv")
    M["RepCost"] = num(rcost, 0)
    M["RepGap"] = num(100 * (rcost - r0.objective) / r0.objective, 2)
    M["RepPaths"] = str(npaths)
    M["RepTime"] = num((tg + tr) * 1e3, 2)
    M["RepChk"] = "выполнены" if dfg.ok.all() else "НАРУШЕНЫ"
    M["RepChanged"] = str(int((np.abs(Xr - X0) > 1e-7).sum()))
    pd.DataFrame(Xg, index=d0.W, columns=d0.S).to_csv(RES / "greedy_plan.csv")
    json.dump({"greedy_cost": gcost, "unmet": rem.tolist(), "time_s": tg, "repaired_cost": rcost,
               "repair_paths": npaths, "repair_time_s": tr, "repaired_feasible": bool(dfg.ok.all()),
               "lp_cost": r0.objective, "lp_time_s": t_lp},
              open(RES / "greedy.json", "w"), indent=2)
    rows = [[w] + [num(Xr[i, j], 0) for j in range(len(d0.S))] for i, w in enumerate(d0.W)]
    table(RES / "tab_greedy_rep.tex", ["", *d0.S], rows, "lrrrrrr")
    rows = [[w] + [num(Xg[i, j], 0) for j in range(len(d0.S))] for i, w in enumerate(d0.W)]
    rows.append(["Недопоставка"] + [num(v, 0) for v in rem])
    table(RES / "tab_greedy.tex", ["", *d0.S], rows, "lrrrrrr")

    # ---------- доп. задание: неделимые рейсы (MILP) ----------
    import scipy.sparse as sp
    nE = len(E)
    mb = build(d0)
    # переменные: x_e (т), y_e (рейсы, целые); x_e - TRUCK*y_e <= 0; цель: sum TRUCK*c_e*y_e
    A = sp.vstack([sp.hstack([mb.A, sp.csr_matrix((mb.A.shape[0], nE))]),
                   sp.hstack([sp.identity(nE), -TRUCK * sp.identity(nE)])]).tocsc()
    ymax = np.ceil(mb.col_hi / TRUCK)
    mi = LPModel(c=np.r_[np.zeros(nE), TRUCK * mb.c], A=A, row_lo=np.r_[mb.row_lo, np.full(nE, -INF)],
                 row_hi=np.r_[mb.row_hi, np.zeros(nE)], col_lo=np.zeros(2 * nE), col_hi=np.r_[mb.col_hi, ymax],
                 integer=np.r_[np.zeros(nE, bool), np.ones(nE, bool)])
    rmi = solve(mi, log_file=str(RES / "highs_milp_trips.log"), options={"presolve": "on", "mip_rel_gap": 0.0, "time_limit": 120.0})
    rlp = solve(mi, options=OPTS, relax=True)
    xt, yt = rmi.x[:nE], np.round(rmi.x[nE:])
    assert np.all(xt <= TRUCK * yt + 1e-6)
    pd.DataFrame([(d0.W[i], d0.S[j], xt[e], int(yt[e])) for e, (i, j) in enumerate(E) if yt[e] > 0],
                 columns=["source", "target", "flow_t", "trips"]).to_csv(RES / "solution_trips.csv", index=False)
    save_solution(d0, xt, RES / "solution_trips_flow.csv")
    dft, _, _, _ = check.check(HERE / "data", RES / "solution_trips_flow.csv")
    trips_cost = float(TRUCK * (d0.cost.reshape(-1) @ yt))
    M["TripsStatus"] = rmi.status
    M["TripsCost"] = num(trips_cost, 0)
    M["TripsLp"] = num(rlp.objective, 0)
    M["TripsGap"] = num(100 * (trips_cost - rlp.objective) / trips_cost, 2)
    M["TripsInc"] = num(100 * (trips_cost - rlp.objective) / rlp.objective, 1)
    M["TripsN"] = str(int(yt.sum()))
    M["TripsLoad"] = num(100 * xt.sum() / (TRUCK * yt.sum()), 1)
    M["TripsNodes"] = str(rmi.info["mip_nodes"])
    M["TripsChk"] = "выполнены" if dft.ok.all() else "НАРУШЕНЫ"
    M["TripsTime"] = num(rmi.seconds, 2)
    M["Truck"] = num(TRUCK, 0)
    import highspy
    M["HighsVersion"] = highspy.Highs().version()
    M.write(RES / "numbers.tex")
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
