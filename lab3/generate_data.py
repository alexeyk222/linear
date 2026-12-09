"""ЛР3, вариант 8. Генерация данных: расписание занятий малого факультета (8 групп, 5 дней, 6 пар в день).

Запуск: python generate_data.py  (seed = 10102). Та же функция generate(n_groups, seed) используется
в эксперименте с масштабом.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 10102
OUT = Path(__file__).parent / "data"
DAYS = ["Пн", "Вт", "Ср", "Чт", "Пт"]
SLOTS = 6
COURSES = 5            # дисциплин у каждой группы


def generate(n_groups: int = 8, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n_teach = int(np.ceil(1.25 * n_groups))
    groups = [f"G{g + 1}" for g in range(n_groups)]
    teachers = [f"T{p + 1}" for p in range(n_teach)]
    rows = []
    load = np.zeros(n_teach)
    for g in groups:
        while True:                                   # недельная нагрузка группы 13..16 пар
            h = rng.choice([2, 3, 3, 4], size=COURSES)
            if 13 <= h.sum() <= 16:
                break
        lab = rng.random(COURSES) < 0.25
        if not lab.any():
            lab[rng.integers(COURSES)] = True
        for c in range(COURSES):
            # преподаватель — среди наименее загруженных (нагрузка не более 18 пар)
            cand = [p for p in range(n_teach) if load[p] + h[c] <= 18]
            w = np.array([1.0 / (1.0 + load[p]) for p in cand])
            p = cand[rng.choice(len(cand), p=w / w.sum())]
            load[p] += h[c]
            rows.append({"group": g, "course": f"{g}-C{c + 1}", "hours": int(h[c]),
                         "lab": int(lab[c]), "teacher": teachers[p]})
    courses = pd.DataFrame(rows)
    # недоступность преподавателей: методический день + у части — занятость в отдельные пары
    un = []
    for p, t in enumerate(teachers):
        d = rng.integers(5)
        un += [{"teacher": t, "day": DAYS[d], "slot": s + 1} for s in range(SLOTS)]
        if rng.random() < 0.5:
            d2 = (d + 1 + rng.integers(4)) % 5
            s0 = rng.integers(SLOTS - 1)
            un += [{"teacher": t, "day": DAYS[d2], "slot": s0 + 1}, {"teacher": t, "day": DAYS[d2], "slot": s0 + 2}]
    unavail = pd.DataFrame(un)
    params = {"days": DAYS, "slots": SLOTS, "rooms_total": int(np.ceil(0.75 * n_groups)),
              "rooms_lab": int(np.ceil(n_groups / 4)), "max_per_day": 4, "min_per_day": 2,
              "w_window": 5.0, "w_day": 3.0, "w_late": {"5": 1.0, "6": 2.0}}
    return {"courses": courses, "unavail": unavail, "params": params}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    g = generate()
    g["courses"].to_csv(OUT / "courses.csv", index=False)
    g["unavail"].to_csv(OUT / "teacher_unavailable.csv", index=False)
    json.dump({**g["params"], "seed": SEED, "variant": 8,
               "units": {"hours": "пар в неделю", "rooms": "аудиторий", "weights": "штрафные баллы"}},
              open(OUT / "params.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
