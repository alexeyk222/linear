"""ЛР3. Жадная эвристика составления расписания.

Пары ставятся по одной: сначала дисциплины с компьютерным классом, затем у преподавателей
с наименьшей доступностью, затем с большей нагрузкой. Каждая пара ставится в допустимый слот
с наименьшим приростом целевой функции (окна, новый учебный день, поздние пары). На второй стадии
дни с одной парой устраняются переносом этой пары в другой учебный день группы.
"""
from __future__ import annotations

import time

import numpy as np


def day_cost(slots: list[int], d) -> float:
    if not slots:
        return 0.0
    s = sorted(slots)
    windows = s[-1] - s[0] + 1 - len(s)
    return d.w_window * windows + d.w_day + sum(d.w_late[t] for t in s)


def run(d):
    t0 = time.perf_counter()
    C = d.courses
    G, D, T, K = len(d.groups), len(d.days), d.T, len(C)
    gi = np.array([d.groups.index(g) for g in C.group])
    pi = np.array([d.teachers.index(p) for p in C.teacher])
    occ_g = np.full((G, D, T), -1)                 # какая дисциплина стоит у группы
    occ_p = np.zeros((len(d.teachers), D, T), bool)
    rooms = np.zeros((D, T), int)
    labs = np.zeros((D, T), int)
    sched = []                                     # (k, d, t)
    avail_cnt = d.avail.reshape(len(d.teachers), -1).sum(axis=1)
    order = sorted(range(K), key=lambda k: (-C.lab[k], avail_cnt[pi[k]], -C.hours[k]))

    def feasible(k, dd, t):
        g, p = gi[k], pi[k]
        if occ_g[g, dd, t] >= 0 or occ_p[p, dd, t] or d.avail[p, dd, t] == 0:
            return False
        if rooms[dd, t] >= d.rooms_total or (C.lab[k] and labs[dd, t] >= d.rooms_lab):
            return False
        if (occ_g[g, dd] == k).any():               # не более одной пары дисциплины в день
            return False
        return (occ_g[g, dd] >= 0).sum() < d.max_per_day

    def place(k, dd, t, sgn=+1):
        g, p = gi[k], pi[k]
        occ_g[g, dd, t] = k if sgn > 0 else -1
        occ_p[p, dd, t] = sgn > 0
        rooms[dd, t] += sgn
        labs[dd, t] += sgn * int(C.lab[k])

    unplaced = 0
    for k in order:
        for _ in range(int(C.hours[k])):
            g = gi[k]
            best = None
            for dd in range(D):
                cur = [t for t in range(T) if occ_g[g, dd, t] >= 0]
                base = day_cost(cur, d)
                for t in range(T):
                    if feasible(k, dd, t):
                        inc = day_cost(cur + [t], d) - base
                        if best is None or inc < best[0] - 1e-12:
                            best = (inc, dd, t)
            if best is None:
                unplaced += 1
                continue
            place(k, best[1], best[2])
            sched.append((k, best[1], best[2]))
    # стадия 2: дни с одной парой
    moved = 0
    for g in range(G):
        for dd in range(D):
            cur = [t for t in range(T) if occ_g[g, dd, t] >= 0]
            if len(cur) != 1:
                continue
            t0_ = cur[0]; k = occ_g[g, dd, t0_]
            place(k, dd, t0_, -1)
            best = None
            for d2 in range(D):
                c2 = [t for t in range(T) if occ_g[g, d2, t] >= 0]
                if d2 == dd or not c2:
                    continue
                for t in range(T):
                    if feasible(k, d2, t):
                        inc = day_cost(c2 + [t], d) - day_cost(c2, d)
                        if best is None or inc < best[0]:
                            best = (inc, d2, t)
            if best is None:
                place(k, dd, t0_)
                # перенести пару некуда — пробуем перенести в этот день вторую пару из дня, где их >= 3
                best2 = None
                for d2 in range(D):
                    c2 = [t for t in range(T) if occ_g[g, d2, t] >= 0]
                    if d2 == dd or len(c2) < 3:
                        continue
                    for t2 in c2:
                        k2 = occ_g[g, d2, t2]
                        place(k2, d2, t2, -1)
                        for t in range(T):
                            if feasible(k2, dd, t):
                                rest = [x for x in c2 if x != t2]
                                inc = (day_cost(rest, d) - day_cost(c2, d)
                                       + day_cost([t0_, t], d) - day_cost([t0_], d))
                                if best2 is None or inc < best2[0]:
                                    best2 = (inc, k2, d2, t2, t)
                        place(k2, d2, t2)
                if best2 is not None:
                    _, k2, d2, t2, t = best2
                    place(k2, d2, t2, -1); place(k2, dd, t)
                    sched.remove((k2, d2, t2)); sched.append((k2, dd, t))
                    moved += 1
                continue
            place(k, best[1], best[2])
            sched.remove((k, dd, t0_)); sched.append((k, best[1], best[2]))
            moved += 1
    return sched, unplaced, moved, time.perf_counter() - t0
