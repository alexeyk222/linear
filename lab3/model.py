"""ЛР3, вариант 8. MILP-модель расписания занятий малого факультета."""
from __future__ import annotations

import json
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
    groups: list[str]
    days: list[str]
    T: int
    courses: pd.DataFrame          # group, course, hours, lab, teacher
    teachers: list[str]
    avail: np.ndarray              # [teacher, day, slot] 1 = может вести пару
    rooms_total: int
    rooms_lab: int
    max_per_day: int
    min_per_day: int
    w_window: float
    w_day: float
    w_late: np.ndarray             # [slot] штраф за пару в слоте

    def copy(self) -> "Data":
        return Data(list(self.groups), list(self.days), self.T, self.courses.copy(), list(self.teachers),
                    self.avail.copy(), self.rooms_total, self.rooms_lab, self.max_per_day, self.min_per_day,
                    self.w_window, self.w_day, self.w_late.copy())


def from_frames(courses: pd.DataFrame, unavail: pd.DataFrame, prm: dict) -> Data:
    groups = list(dict.fromkeys(courses.group))
    teachers = sorted(set(courses.teacher), key=lambda s: int(s[1:]))
    days, T = prm["days"], prm["slots"]
    avail = np.ones((len(teachers), len(days), T))
    for r in unavail.itertuples():
        if r.teacher in teachers:
            avail[teachers.index(r.teacher), days.index(r.day), r.slot - 1] = 0
    late = np.zeros(T)
    for k, v in prm["w_late"].items():
        late[int(k) - 1] = v
    return Data(groups, days, T, courses.reset_index(drop=True), teachers, avail, prm["rooms_total"],
                prm["rooms_lab"], prm["max_per_day"], prm["min_per_day"], prm["w_window"], prm["w_day"], late)


def load_data(path: Path = DATA) -> Data:
    return from_frames(pd.read_csv(path / "courses.csv"), pd.read_csv(path / "teacher_unavailable.csv"),
                       json.load(open(path / "params.json")))


@dataclass
class Index:
    K: int
    G: int
    D: int
    T: int

    def x(self, k, d, t):
        return (k * self.D + d) * self.T + t

    @property
    def nx(self):
        return self.K * self.D * self.T

    def y(self, g, d):
        return self.nx + g * self.D + d

    def f(self, g, d):
        return self.nx + self.G * self.D + g * self.D + d

    def l(self, g, d):
        return self.nx + 2 * self.G * self.D + g * self.D + d

    def w(self, g, d):
        return self.nx + 3 * self.G * self.D + g * self.D + d

    @property
    def n(self):
        return self.nx + 4 * self.G * self.D


def build(d: Data, big_m: str | float = "tight", disagg: bool = False) -> tuple[LPModel, Index]:
    """big_m: 'tight' — M_t = T - t в связке первой пары и M = max_per_day в связке дня;
              число — одна и та же константа M во всех связках (для эксперимента с big-M).
       disagg: добавить усиливающие неравенства z_gdt <= y_gd (вторая формулировка, доп. задание)."""
    C = d.courses
    G, D, T, K = len(d.groups), len(d.days), d.T, len(C)
    ix = Index(K, G, D, T)
    gi = [d.groups.index(g) for g in C.group]
    pi = [d.teachers.index(p) for p in C.teacher]
    rows, cols, vals, lo, hi, names = [], [], [], [], [], []
    r = 0

    def add(coefs, lo_, hi_, name):
        nonlocal r
        for j, v in coefs:
            rows.append(r); cols.append(j); vals.append(v)
        lo.append(lo_); hi.append(hi_); names.append(name); r += 1

    # (1) недельная нагрузка по каждой дисциплине группы
    for k in range(K):
        add([(ix.x(k, dd, t), 1.0) for dd in range(D) for t in range(T)], C.hours[k], C.hours[k], f"hours[{C.course[k]}]")
    # (2) группа: не более одной пары в слот;  (5) дисциплина: не более одной пары в день
    for g in range(G):
        ks = [k for k in range(K) if gi[k] == g]
        for dd in range(D):
            for t in range(T):
                add([(ix.x(k, dd, t), 1.0) for k in ks], -INF, 1.0, f"group[{d.groups[g]},{dd},{t + 1}]")
    for k in range(K):
        for dd in range(D):
            add([(ix.x(k, dd, t), 1.0) for t in range(T)], -INF, 1.0, f"once[{C.course[k]},{dd}]")
    # (3) преподаватель: не более одной пары в слот (недоступность — верхняя граница x = 0)
    for p in range(len(d.teachers)):
        ks = [k for k in range(K) if pi[k] == p]
        if len(ks) < 2:
            continue
        for dd in range(D):
            for t in range(T):
                add([(ix.x(k, dd, t), 1.0) for k in ks], -INF, 1.0, f"teacher[{d.teachers[p]},{dd},{t + 1}]")
    # (4) аудитории: всего и компьютерные классы
    labs = [k for k in range(K) if C.lab[k] == 1]
    for dd in range(D):
        for t in range(T):
            add([(ix.x(k, dd, t), 1.0) for k in range(K)], -INF, d.rooms_total, f"rooms[{dd},{t + 1}]")
            add([(ix.x(k, dd, t), 1.0) for k in labs], -INF, d.rooms_lab, f"labs[{dd},{t + 1}]")
    # (6) учебный день: 2 <= число пар <= 4, если y = 1; 0, если y = 0
    Mday = d.max_per_day if big_m == "tight" else float(big_m)
    for g in range(G):
        ks = [k for k in range(K) if gi[k] == g]
        for dd in range(D):
            z = [(ix.x(k, dd, t), 1.0) for k in ks for t in range(T)]
            add(z + [(ix.y(g, dd), -Mday)], -INF, 0.0, f"dayM[{d.groups[g]},{dd}]")
            add(z + [(ix.y(g, dd), -float(d.min_per_day))], 0.0, INF, f"dayMin[{d.groups[g]},{dd}]")
            if big_m != "tight":
                add(z, -INF, d.max_per_day, f"dayMax[{d.groups[g]},{dd}]")
            if disagg:
                for t in range(T):
                    add([(ix.x(k, dd, t), 1.0) for k in ks] + [(ix.y(g, dd), -1.0)], -INF, 0.0,
                        f"disagg[{d.groups[g]},{dd},{t + 1}]")
    # (7) окна: f <= t + M_t (1 - z_t);  l >= t z_t;  w >= l - f + 1 - sum_t z_t
    for g in range(G):
        ks = [k for k in range(K) if gi[k] == g]
        for dd in range(D):
            for t in range(T):
                Mt = (T - 1 - t) if big_m == "tight" else float(big_m)      # слоты нумеруются 1..T
                add([(ix.f(g, dd), 1.0)] + [(ix.x(k, dd, t), Mt) for k in ks], -INF, (t + 1) + Mt,
                    f"first[{d.groups[g]},{dd},{t + 1}]")
                add([(ix.l(g, dd), 1.0)] + [(ix.x(k, dd, t), -(t + 1.0)) for k in ks], 0.0, INF,
                    f"last[{d.groups[g]},{dd},{t + 1}]")
            add([(ix.w(g, dd), 1.0), (ix.l(g, dd), -1.0), (ix.f(g, dd), 1.0)]
                + [(ix.x(k, dd, t), 1.0) for k in ks for t in range(T)], 1.0, INF, f"window[{d.groups[g]},{dd}]")
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r, ix.n))
    c = np.zeros(ix.n)
    col_lo = np.zeros(ix.n)
    col_hi = np.ones(ix.n)
    integer = np.zeros(ix.n, bool)
    for k in range(K):
        for dd in range(D):
            for t in range(T):
                j = ix.x(k, dd, t)
                c[j] = d.w_late[t]
                integer[j] = True
                if d.avail[pi[k], dd, t] == 0:
                    col_hi[j] = 0.0
    for g in range(G):
        for dd in range(D):
            c[ix.y(g, dd)] = d.w_day; integer[ix.y(g, dd)] = True
            col_lo[ix.f(g, dd)], col_hi[ix.f(g, dd)] = 1.0, float(T)
            col_lo[ix.l(g, dd)], col_hi[ix.l(g, dd)] = 0.0, float(T)
            c[ix.w(g, dd)] = d.w_window; col_hi[ix.w(g, dd)] = INF
            integer[ix.w(g, dd)] = True        # число окон целое; цель целочисленна
    m = LPModel(c=c, A=A, row_lo=np.array(lo), row_hi=np.array(hi), col_lo=col_lo, col_hi=col_hi,
                maximize=False, integer=integer, row_names=names)
    return m, ix
