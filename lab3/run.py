"""ЛР3, вариант 8: расписание занятий малого факультета (MILP).

Одна команда воспроизводит все результаты:  python run.py   (около 15-20 минут, лимиты времени HiGHS заданы явно)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from common.hs import solve  # noqa: E402
from common.texout import Macros, num, sci, table  # noqa: E402

import check  # noqa: E402
import generate_data  # noqa: E402
import greedy  # noqa: E402
from model import Data, build, from_frames, load_data  # noqa: E402
from solio import save_raw  # noqa: E402

RES = HERE / "results"
MIP_OPTS = {"presolve": "on", "mip_rel_gap": 0.0, "random_seed": 0}
LP_OPTS = {"solver": "simplex", "presolve": "on"}
TL_MAIN = 600.0       # лимит времени для сценариев, с
TL_EXP = 120.0        # лимит времени для экспериментов с big-M и масштабом, с


def apply(d: Data, ov: dict) -> Data:
    d = d.copy()
    for k, v in ov.get("params", {}).items():
        setattr(d, k, v)
    for t, dd, s in ov.get("extra_unavail", []):
        d.avail[d.teachers.index(t), d.days.index(dd), s - 1] = 0
    return d


def solve_and_check(d: Data, tag: str, ov: dict, big_m="tight", tl=TL_MAIN, disagg=False, log=True):
    m, ix = build(d, big_m=big_m, disagg=disagg)
    rl = solve(m, options=LP_OPTS, relax=True)
    r = solve(m, log_file=str(RES / f"highs_{tag}.log") if log else None,
              options={**MIP_OPTS, "time_limit": tl})
    out = {"tag": tag, "status": r.status, "objective": r.objective, "dual_bound": r.info["mip_dual_bound"],
           "mip_gap": r.info["mip_gap"], "nodes": r.info["mip_nodes"], "seconds": r.seconds,
           "lp_status": rl.status, "lp_objective": rl.objective, "lp_seconds": rl.seconds,
           "n_bin": int(m.integer.sum()), "n_cols": m.A.shape[1], "n_rows": m.A.shape[0]}
    if r.x is not None:
        xc, ac = RES / f"x_raw_{tag}.csv", RES / f"aux_raw_{tag}.csv"
        save_raw(d, ix, r.x, xc, ac)
        res = check.check(HERE / "data", xc, ac, big_m=big_m, ov=ov)
        out.update(check_ok=res["ok"], violations=res["violations"], objective_recomputed=res["objective_recomputed"],
                   windows=res["windows"], study_days=res["study_days"], late=res["late_penalty"],
                   max_int_viol=res["max_integrality_violation"])
    return out, (m, ix, r, rl)


def schedule_of(d, x_csv: Path) -> pd.DataFrame:
    X = pd.read_csv(x_csv)
    return X[np.round(X.value) == 1][["group", "course", "day", "slot"]].reset_index(drop=True)


def draw_schedule(d: Data, S: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1"]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.2))
    for gi, g in enumerate(d.groups):
        ax = axes.flat[gi]
        for dd in range(len(d.days)):
            for t in range(d.T):
                ax.add_patch(plt.Rectangle((dd, t), 1, 1, fc="white", ec="#d0d0d0", lw=0.6))
        for r in S[S.group == g].itertuples():
            c = int(r.course.split("C")[-1]) - 1
            lab = int(d.courses.set_index("course").lab[r.course])
            dd = d.days.index(r.day)
            ax.add_patch(plt.Rectangle((dd + 0.06, r.slot - 1 + 0.06), 0.88, 0.88, fc=cmap[c], ec="black" if lab else "none",
                                       lw=1.0, alpha=0.9))
            ax.text(dd + 0.5, r.slot - 0.5, f"C{c + 1}", ha="center", va="center", fontsize=7, color="white")
        ax.set_xlim(0, len(d.days)); ax.set_ylim(d.T, 0)
        ax.set_xticks(np.arange(len(d.days)) + 0.5); ax.set_xticklabels(d.days, fontsize=7)
        ax.set_yticks(np.arange(d.T) + 0.5); ax.set_yticklabels(range(1, d.T + 1), fontsize=7)
        ax.tick_params(length=0)
        ax.set_title(g, fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, fontsize=10)
    fig.text(0.5, 0.01, "строки — номер пары, столбцы — дни; цвет — дисциплина группы; чёрная рамка — компьютерный класс",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def greedy_eval(d: Data, tag: str, ov: dict):
    sched, unplaced, moved, sec = greedy.run(d)
    C = d.courses
    xc, ac = RES / f"x_raw_{tag}.csv", RES / f"aux_raw_{tag}.csv"
    pd.DataFrame([(C.group[k], C.course[k], d.days[dd], t + 1, 1.0) for k, dd, t in sched],
                 columns=["group", "course", "day", "slot", "value"]).to_csv(xc, index=False)
    aux = []
    for g in d.groups:
        for dd in d.days:
            sl = sorted(t + 1 for k, ddd, t in sched if C.group[k] == g and d.days[ddd] == dd)
            aux.append((g, dd, int(bool(sl)), sl[0] if sl else d.T, sl[-1] if sl else 0,
                        (sl[-1] - sl[0] + 1 - len(sl)) if sl else 0))
    pd.DataFrame(aux, columns=["group", "day", "y", "f", "l", "w"]).to_csv(ac, index=False)
    res = check.check(HERE / "data", xc, ac, ov=ov) if ov is not None else None
    return {"unplaced": unplaced, "moved": moved, "seconds": sec, "check": res}


SCALE_SIZES = [6, 8, 12, 16, 20]


def greedy_scale(dn: Data) -> dict:
    """Жадное расписание для эксперимента с масштабом и проверка его допустимости.

    По построению эвристика соблюдает накладки, аудитории, доступность и не более 4 пар в день.
    Отдельно проверяются условия, которые она может нарушить: все ли пары поставлены
    и нет ли учебных дней с одной парой. Цена считается только для допустимого плана.
    """
    gsched, gun, gmv, gsec = greedy.run(dn)
    gobj, single = 0.0, []
    for g in range(len(dn.groups)):
        for dd in range(len(dn.days)):
            sl = [t for k, ddd, t in gsched if dn.courses.group[k] == dn.groups[g] and ddd == dd]
            gobj += greedy.day_cost(sl, dn)
            if 0 < len(sl) < dn.min_per_day:
                single.append(f"{dn.groups[g]} {dn.days[dd]}")
    feasible = gun == 0 and not single
    return {"greedy": gobj if feasible else np.nan, "greedy_feasible": feasible, "greedy_unplaced": gun,
            "greedy_single_days": "; ".join(single), "greedy_seconds": gsec}


def scale_outputs(sc: pd.DataFrame) -> None:
    rows = []
    for t in sc.itertuples():
        if t.greedy_feasible:
            gtxt = num(t.greedy, 0) + f" ({num(100 * (t.greedy - t.objective) / t.objective, 0)}\\,\\%)"
        else:
            why = []
            if t.greedy_unplaced:
                why.append(f"не поставлено пар: {int(t.greedy_unplaced)}")
            if isinstance(t.greedy_single_days, str) and t.greedy_single_days:
                why.append("день с 1 парой")
            gtxt = "недопуст.: " + ", ".join(why)
        rows.append([str(t.groups), str(t.binaries), str(t.rows), t.status.replace("Time limit reached", "time limit").lower(),
                     num(t.objective, 0), num(t.dual_bound, 1), num(100 * t.mip_gap, 1), num(t.lp, 2),
                     num(100 * (t.objective - t.lp) / t.objective, 1), num(t.seconds, 1), gtxt])
    table(RES / "tab_scale.tex", ["Групп", "Бинарн.", "Строк", "Статус", "MILP", "Нижн. гр.", "Зазор B\\&B, \\%",
                                  "LP", "Инт. зазор, \\%", "$t$, с", "Жадная (зазор)"], rows, "rrrlrrrrrrl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(6.4, 3.4))
    ax1.plot(sc.groups, sc.seconds, "o-", color="#1f4e79", label="время MILP, с")
    ax1.axhline(TL_EXP, color="#1f4e79", ls=":", lw=0.8)
    ax1.set_xlabel("число групп"); ax1.set_ylabel("время решения, с", color="#1f4e79")
    ax2 = ax1.twinx()
    ax2.plot(sc.groups, 100 * (sc.objective - sc.lp) / sc.objective, "s--", color="#c55a11", label="интегральный зазор, %")
    ax2.plot(sc.groups, 100 * sc.mip_gap, "^-.", color="#7f7f7f", label="зазор B&B на момент остановки, %")
    ax2.set_ylabel("зазор, %", color="#c55a11")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    ax1.set_xticks(sc.groups); ax1.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RES / "scaling.pdf")
    plt.close(fig)
    feas = sc.greedy_feasible.astype(bool)
    ok = sc[feas]
    bad = sc[~feas]
    Ms = Macros()
    def ru_list(v):
        v = [str(n) for n in v]
        return v[0] if len(v) == 1 else ", ".join(v[:-1]) + " и " + v[-1]
    Ms["ScaleGrOk"] = ru_list(ok.groups)
    Ms["ScaleGrBad"] = ru_list(bad.groups)
    gaps = 100 * (ok.greedy - ok.objective) / ok.objective
    Ms["ScaleGrGapMin"] = num(float(gaps.min()), 0)
    Ms["ScaleGrGapMax"] = num(float(gaps.max()), 0)
    Ms.write(RES / "numbers_scale.tex")


def main() -> None:
    if not (HERE / "data" / "courses.csv").exists():
        generate_data.main()
    shutil.rmtree(RES, ignore_errors=True)
    RES.mkdir()
    d0 = load_data()
    M = Macros()
    C = d0.courses
    M["NPairs"] = str(int(C.hours.sum()))
    M["NLabPairs"] = str(int(C[C.lab == 1].hours.sum()))
    M["NTeachers"] = str(len(d0.teachers))

    # ---------- сценарии ----------
    scen = {
        "base": ("Базовый", {}),
        "deficit": ("Дефицитный: 5 аудиторий вместо 6", {"params": {"rooms_total": 5}}),
        "stress1": ("Стрессовый 1: 4 аудитории вместо 6", {"params": {"rooms_total": 4}}),
        "stress2": ("Стрессовый 2: 5 аудиторий и болезнь T1 в понедельник",
                    {"params": {"rooms_total": 5}, "extra_unavail": [("T1", "Пн", s) for s in range(1, 7)]}),
    }
    results = {}
    for key, (title, ov) in scen.items():
        d = apply(d0, ov)
        out, (m, ix, r, rl) = solve_and_check(d, key, ov)
        out["title"] = title
        results[key] = out
        print(key, out["status"], out["objective"], round(out["seconds"], 1), flush=True)
        if key == "base":
            base_mix = (m, ix, r, rl)
        if out["status"] == "Infeasible":
            # IIS для LP-релаксации и независимый подсчёт: дни, когда преподаватель может вести пару
            r2 = solve(m, options={**LP_OPTS, "iis_strategy": 2}, relax=True)
            st, iis = r2.highs.getIis()
            out["iis_rows"] = [m.row_names[i] for i in iis.row_index_]
            out["iis_cols"] = len(iis.col_index_)
            short = []
            for k in range(len(d.courses)):
                p = d.teachers.index(d.courses.teacher[k])
                days_ok = int((d.avail[p].sum(axis=1) > 0).sum())
                if days_ok < d.courses.hours[k]:
                    short.append({"course": d.courses.course[k], "teacher": d.courses.teacher[k],
                                  "hours": int(d.courses.hours[k]), "available_days": days_ok})
            out["counting_proof"] = short
    json.dump(results, open(RES / "scenarios.json", "w"), ensure_ascii=False, indent=2, default=float)

    b = results["base"]
    m, ix, r, rl = base_mix
    M["ZBase"] = num(b["objective"], 0)
    M["ZBaseR"] = num(b["objective_recomputed"], 0)
    M["LPBase"] = num(b["lp_objective"], 2)
    M["GapBase"] = num(100 * (b["objective"] - b["lp_objective"]) / b["objective"], 1)
    M["TBase"] = num(b["seconds"], 1)
    M["NodesBase"] = str(b["nodes"])
    M["ChkBase"] = "выполнены" if b["check_ok"] else "НАРУШЕНЫ"
    M["IntViolBase"] = sci(b['max_int_viol'])
    M["WinBase"] = str(b["windows"]); M["DaysBase"] = str(b["study_days"]); M["LateBase"] = num(b["late"], 0)
    M["NBin"] = str(b["n_bin"]); M["NCols"] = str(b["n_cols"]); M["NRows"] = str(b["n_rows"])
    M["NNz"] = str(m.A.nnz)
    min_days = int(sum(np.ceil(h / d0.max_per_day) for h in C.groupby("group").hours.sum()))
    M["MinDays"] = str(min_days)

    # LP-релаксация: где «ломается» непрерывное решение
    xl = rl.x
    G, D = len(d0.groups), len(d0.days)
    ys = np.array([xl[ix.y(g, dd)] for g in range(G) for dd in range(D)])
    ws = np.array([xl[ix.w(g, dd)] for g in range(G) for dd in range(D)])
    xs = xl[:ix.nx]
    lp_days = d0.w_day * ys.sum(); lp_win = d0.w_window * ws.sum(); lp_late = float(m.c[:ix.nx] @ xs)
    M["LPDays"] = num(lp_days, 2); M["LPWin"] = num(lp_win, 2); M["LPLate"] = num(lp_late, 2)
    M["LPYSum"] = num(ys.sum(), 2)
    M["LPYFrac"] = str(int(((ys > 1e-6) & (ys < 1 - 1e-6)).sum()))
    M["LPXFrac"] = str(int(((xs > 1e-6) & (xs < 1 - 1e-6)).sum()))
    M["LPWZero"] = str(int((ws < 1e-6).sum()))
    M["NGD"] = str(G * D)
    # пример дня группы в LP-решении
    g_ex = int(np.argmax([sum(1 for dd in range(D) if 1e-6 < xl[ix.y(g, dd)] < 1 - 1e-6) for g in range(G)]))
    ex_rows = []
    for dd in range(D):
        z = [sum(xl[ix.x(k, dd, t)] for k in range(len(C)) if C.group[k] == d0.groups[g_ex]) for t in range(d0.T)]
        ex_rows.append([d0.days[dd]] + [num(v, 2) for v in z] + [num(sum(z), 2), num(xl[ix.y(g_ex, dd)], 3),
                                                                  num(xl[ix.f(g_ex, dd)], 2), num(xl[ix.l(g_ex, dd)], 2),
                                                                  num(xl[ix.w(g_ex, dd)], 2)])
    table(RES / "tab_lp_example.tex", ["День"] + [f"$z_{t}$" for t in range(1, d0.T + 1)] +
          [r"$\sum z$", "$y$", "$f$", "$l$", "$w$"], ex_rows, "l" + "r" * (d0.T + 5))
    M["LPExGroup"] = d0.groups[g_ex]

    # таблица учебных дней и окон по группам для всех допустимых сценариев
    S0 = schedule_of(d0, RES / "x_raw_base.csv")
    draw_schedule(d0, S0, RES / "schedule_base.pdf", f"Оптимальное расписание (базовый сценарий), цель {b['objective']:.0f}")
    rows = []
    for key, out in results.items():
        if out["objective"] is None:
            rows.append([out["title"], out["status"].lower(), "---", "---", "---", "---", "---", "---", "---"])
            continue
        S = schedule_of(d0, RES / f"x_raw_{key}.csv")
        same = S.merge(S0, on=["group", "course", "day", "slot"]).shape[0]
        out["moved_pairs"] = int(len(S) - same)
        gap_txt = num(100 * out["mip_gap"], 2) if out["status"] != "Optimal" else "0"
        rows.append([out["title"], out["status"].lower(), num(out["objective"], 0), num(out["lp_objective"], 2),
                     str(out["study_days"]), str(out["windows"]), num(out["late"], 0), str(out["moved_pairs"]),
                     num(out["seconds"], 1)])
        if key != "base":
            draw_schedule(d0, S, RES / f"schedule_{key}.pdf", f"{out['title'].split(':')[0]}: расписание, цель {out['objective']:.0f}")
    table(RES / "tab_scen.tex", ["Сценарий", "Статус", "MILP", "LP", "Дней", "Окон", "Поздн.", "Перенос", "$t$, с"],
          rows, "p{4.6cm}lrrrrrrr")
    # дни по группам
    rows = []
    for g in d0.groups:
        row = [g]
        for key in ["base", "deficit", "stress1"]:
            S = schedule_of(d0, RES / f"x_raw_{key}.csv")
            used = [dd for dd in d0.days if ((S.group == g) & (S.day == dd)).any()]
            row.append(" ".join(used))
        rows.append(row)
    table(RES / "tab_days.tex", ["Группа", "Базовый", "Дефицитный", "Стрессовый 1"], rows, "llll")
    for key, tag in [("deficit", "Def"), ("stress1", "StrA"), ("stress2", "StrB")]:
        out = results[key]
        M[f"Status{tag}"] = out["status"]
        if out["objective"] is not None:
            M[f"Z{tag}"] = num(out["objective"], 0); M[f"LP{tag}"] = num(out["lp_objective"], 2)
            M[f"T{tag}"] = num(out["seconds"], 1); M[f"Moved{tag}"] = str(out["moved_pairs"])
            M[f"Chk{tag}"] = "выполнены" if out["check_ok"] else "НАРУШЕНЫ"
            M[f"Days{tag}"] = str(out["study_days"]); M[f"Win{tag}"] = str(out["windows"])
        else:
            M[f"IisRows{tag}"] = str(len(out["iis_rows"]))
            M[f"IisCols{tag}"] = str(out["iis_cols"])
            M[f"IisList{tag}"] = ", ".join(n.split("[")[0] for n in out["iis_rows"])
            pr = out["counting_proof"]
            M[f"Proof{tag}"] = "; ".join(f"{p['course']} ({p['teacher']}): {p['hours']} пары, доступных дней {p['available_days']}"
                                         for p in pr)
    (RES / "iis_stress2.txt").write_text("\n".join(results["stress2"].get("iis_rows", [])), encoding="utf-8")

    # ---------- жадная эвристика ----------
    gr = greedy_eval(d0, "greedy", {})
    gc = gr["check"]
    M["GrObj"] = num(gc["objective_recomputed"], 0); M["GrChk"] = "выполнены" if gc["ok"] else "НАРУШЕНЫ"
    M["GrWin"] = str(gc["windows"]); M["GrDays"] = str(gc["study_days"]); M["GrLate"] = num(gc["late_penalty"], 0)
    M["GrTime"] = num(gr["seconds"] * 1e3, 1); M["GrMoved"] = str(gr["moved"])
    M["GrGap"] = num(100 * (gc["objective_recomputed"] - b["objective"]) / b["objective"], 1)
    json.dump(gr, open(RES / "greedy.json", "w"), ensure_ascii=False, indent=2, default=float)
    draw_schedule(d0, schedule_of(d0, RES / "x_raw_greedy.csv"), RES / "schedule_greedy.pdf",
                  f"Жадная эвристика: цель {gc['objective_recomputed']:.0f}")

    # ---------- эксперимент с big-M ----------
    bm = []
    for M_ in ["tight", 6.0, 100.0, 1e4, 1e6]:
        tag = "bigM_" + (M_ if isinstance(M_, str) else f"{M_:g}")
        if M_ == "tight":
            out = {**b, "tag": tag}
        else:
            out, _ = solve_and_check(d0, tag, {}, big_m=M_, tl=TL_EXP)
        bm.append({"M": M_, **{k: out.get(k) for k in ["status", "objective", "dual_bound", "lp_objective", "nodes",
                                                       "seconds", "check_ok", "objective_recomputed", "max_int_viol",
                                                       "violations"]}})
        print("bigM", M_, out["status"], out["objective"], out.get("objective_recomputed"), flush=True)
    json.dump(bm, open(RES / "bigM.json", "w"), ensure_ascii=False, indent=2, default=float)
    rows = []
    for e in bm:
        lab = r"$M_t=T-t$, $M=4$" if e["M"] == "tight" else num(e["M"], 0)
        rows.append([lab, num(e["lp_objective"], 2), e["status"].replace("Time limit reached", "time limit").lower(),
                     num(e["objective"], 6 if e["M"] == 1e6 else 0), num(e["dual_bound"], 2),
                     num(e["objective_recomputed"], 0), "да" if e["check_ok"] else "нет", str(e["nodes"]),
                     num(e["seconds"], 1)])
    table(RES / "tab_bigM.tex", ["$M$", "LP", "Статус", "Цель HiGHS", "Нижн. гр.", "Цель по расп.", "Проверка",
                                 "Узлы", "$t$, с"], rows, "lrlrrrlrr")
    e6 = bm[-1]
    M["BigSixObj"] = num(e6["objective"], 6)
    M["BigSixRecomp"] = num(e6["objective_recomputed"], 0)
    M["BigSixIntViol"] = sci(e6['max_int_viol'])
    M["BigSixViol"] = "; ".join(v["detail"] for v in (e6["violations"] or []))

    # ---------- доп. задание: вторая формулировка (с неравенствами z_gdt <= y_gd) ----------
    out_dis, _ = solve_and_check(d0, "disagg", {}, disagg=True, tl=TL_MAIN)
    M["DisLP"] = num(out_dis["lp_objective"], 2); M["DisObj"] = num(out_dis["objective"], 0)
    M["DisT"] = num(out_dis["seconds"], 1); M["DisNodes"] = str(out_dis["nodes"]); M["DisRows"] = str(out_dis["n_rows"])
    M["DisStatus"] = out_dis["status"]; M["DisChk"] = "выполнены" if out_dis["check_ok"] else "НАРУШЕНЫ"
    json.dump(out_dis, open(RES / "disagg.json", "w"), ensure_ascii=False, indent=2, default=float)

    # ---------- масштаб: время решения и зазор ----------
    sc = []
    for n in SCALE_SIZES:
        gen = generate_data.generate(n)
        dn = from_frames(gen["courses"], gen["unavail"], gen["params"])
        mn, ixn = build(dn)
        rl_ = solve(mn, options=LP_OPTS, relax=True)
        r_ = solve(mn, log_file=str(RES / f"highs_scale_{n}.log"), options={**MIP_OPTS, "time_limit": TL_EXP})
        sc.append({"groups": n, "binaries": int(mn.integer.sum()), "rows": mn.A.shape[0], "status": r_.status,
                   "objective": r_.objective, "dual_bound": r_.info["mip_dual_bound"], "mip_gap": r_.info["mip_gap"],
                   "nodes": r_.info["mip_nodes"], "seconds": r_.seconds, "lp": rl_.objective, "lp_seconds": rl_.seconds,
                   **greedy_scale(dn)})
        print("scale", n, r_.status, r_.objective, round(r_.seconds, 1), flush=True)
    sc = pd.DataFrame(sc)
    sc.to_csv(RES / "scaling.csv", index=False)
    scale_outputs(sc)

    import highspy
    M["HighsVersion"] = highspy.Highs().version()
    M["TLMain"] = num(TL_MAIN, 0); M["TLExp"] = num(TL_EXP, 0)
    M.write(RES / "numbers.tex")


if __name__ == "__main__":
    if "--greedy-scale" in sys.argv:
        # пересчёт только жадной эвристики для готовой таблицы масштаба (MILP не перезапускается)
        sc = pd.read_csv(RES / "scaling.csv")
        for i, n in enumerate(sc.groups):
            gen = generate_data.generate(int(n))
            res = greedy_scale(from_frames(gen["courses"], gen["unavail"], gen["params"]))
            for k, v in res.items():
                sc.loc[i, k] = v
        sc.to_csv(RES / "scaling.csv", index=False)
        scale_outputs(sc)
    else:
        main()
