"""ЛР3. Независимая проверка расписания (NumPy/pandas, без обращения к солверу).

Вход: исходные данные (CSV/JSON) и сырые значения переменных решения:
  x_raw.csv  — group, course, day, slot, value  (все x с value > 1e-9),
  aux_raw.csv — group, day, y, f, l, w.
Проверяется: целочисленность, все ограничения задачи (включая связки big-M в той форме,
в какой они записаны в модели при выбранном M), а также смысл связок: y = 1 ровно в учебные дни,
w не меньше фактического числа окон. Целевая функция пересчитывается по самому расписанию.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

INT_TOL = 1e-6
TOL = 1e-7


def check(data_dir: Path, x_csv: Path, aux_csv: Path, big_m="tight", ov: dict | None = None) -> dict:
    courses = pd.read_csv(data_dir / "courses.csv")
    un = pd.read_csv(data_dir / "teacher_unavailable.csv")
    prm = json.load(open(data_dir / "params.json"))
    ov = ov or {}
    prm = {**prm, **ov.get("params", {})}
    if ov.get("extra_unavail") is not None:
        un = pd.concat([un, pd.DataFrame(ov["extra_unavail"], columns=["teacher", "day", "slot"])])
    days, T = prm["days"], prm["slots"]
    groups = list(dict.fromkeys(courses.group))
    X = pd.read_csv(x_csv)
    aux = pd.read_csv(aux_csv)
    viol = []

    def bad(kind, msg, amount):
        viol.append({"kind": kind, "detail": msg, "amount": float(amount)})

    # 1. целочисленность сырых значений
    fx = np.abs(X.value - np.round(X.value))
    if len(X) and fx.max() > INT_TOL:
        bad("integrality", "x", fx.max())
    for col in ["y", "w"]:
        f = np.abs(aux[col] - np.round(aux[col]))
        if f.max() > INT_TOL:
            bad("integrality", col, f.max())
    max_frac = float(max(fx.max() if len(X) else 0.0, *(np.abs(aux[c] - np.round(aux[c])).max() for c in ["y", "w"])))
    S = X[np.round(X.value) == 1].copy()            # расписание после округления
    # 2. ограничения по расписанию
    key = S.groupby("course").size()
    for r in courses.itertuples():
        n = int(key.get(r.course, 0))
        if n != r.hours:
            bad("hours", r.course, abs(n - r.hours))
    for (g, dd, t), n in S.groupby(["group", "day", "slot"]).size().items():
        if n > 1:
            bad("group_clash", f"{g} {dd} {t}", n - 1)
    S = S.merge(courses[["course", "teacher", "lab"]], on="course")
    for (p, dd, t), n in S.groupby(["teacher", "day", "slot"]).size().items():
        if n > 1:
            bad("teacher_clash", f"{p} {dd} {t}", n - 1)
    blocked = set(map(tuple, un[["teacher", "day", "slot"]].values.tolist()))
    for r in S.itertuples():
        if (r.teacher, r.day, r.slot) in blocked:
            bad("teacher_unavailable", f"{r.teacher} {r.day} {r.slot}", 1)
    for (dd, t), n in S.groupby(["day", "slot"]).size().items():
        if n > prm["rooms_total"]:
            bad("rooms", f"{dd} {t}", n - prm["rooms_total"])
    for (dd, t), n in S[S.lab == 1].groupby(["day", "slot"]).size().items():
        if n > prm["rooms_lab"]:
            bad("labs", f"{dd} {t}", n - prm["rooms_lab"])
    for (c, dd), n in S.groupby(["course", "day"]).size().items():
        if n > 1:
            bad("once_per_day", f"{c} {dd}", n - 1)
    # 3. учебные дни, окна и связки big-M
    obj_days = obj_win = 0
    Mday = prm["max_per_day"] if big_m == "tight" else float(big_m)
    for g in groups:
        for dd in days:
            slots = sorted(S[(S.group == g) & (S.day == dd)].slot.tolist())
            n = len(slots)
            a = aux[(aux.group == g) & (aux.day == dd)].iloc[0]
            used = n > 0
            if n > prm["max_per_day"]:
                bad("max_per_day", f"{g} {dd}", n - prm["max_per_day"])
            if 0 < n < prm["min_per_day"]:
                bad("min_per_day", f"{g} {dd}", prm["min_per_day"] - n)
            windows = (slots[-1] - slots[0] + 1 - n) if used else 0
            obj_days += int(used)
            obj_win += windows
            # связки модели на сырых значениях
            zsum = float(X[(X.group == g) & (X.day == dd)].value.sum())
            if zsum - Mday * a.y > TOL * max(1.0, Mday):
                bad("bigM_day", f"{g} {dd}", zsum - Mday * a.y)
            if prm["min_per_day"] * a.y - zsum > TOL:
                bad("min_link", f"{g} {dd}", prm["min_per_day"] * a.y - zsum)
            if round(a.y) != int(used):
                bad("y_semantics", f"{g} {dd}: y={a.y:.3g}, пар {n}", 1)
            if a.w < windows - INT_TOL:
                bad("w_semantics", f"{g} {dd}: w={a.w:.3g}, окон {windows}", windows - a.w)
    late = np.zeros(T)
    for k, v in prm["w_late"].items():
        late[int(k) - 1] = v
    obj_late = float(sum(late[t - 1] for t in S.slot))
    objective = prm["w_window"] * obj_win + prm["w_day"] * obj_days + obj_late
    return {"ok": len(viol) == 0, "violations": viol, "max_integrality_violation": max_frac,
            "objective_recomputed": objective, "windows": obj_win, "study_days": obj_days, "late_penalty": obj_late,
            "pairs": int(len(S))}


if __name__ == "__main__":
    here = Path(__file__).parent
    tag = sys.argv[1] if len(sys.argv) > 1 else "base"
    res = check(here / "data", here / "results" / f"x_raw_{tag}.csv", here / "results" / f"aux_raw_{tag}.csv")
    print(json.dumps(res, ensure_ascii=False, indent=2))
