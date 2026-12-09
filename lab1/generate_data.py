"""ЛР1, вариант 8. Генерация данных: 4 линии, 3 смены, 4 продукта, план на одни сутки.

Запуск: python generate_data.py  (seed = 10000 + 100*Q + N = 10102)
Все случайные величины берутся из одного генератора numpy.random.default_rng(SEED)
в фиксированном порядке, поэтому повторный запуск даёт те же файлы.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 10102
OUT = Path(__file__).parent / "data"

LINES = ["L1", "L2", "L3", "L4"]
SHIFTS = ["S1", "S2", "S3"]            # утро, день, ночь
PRODUCTS = ["P1", "P2", "P3", "P4"]
MATERIALS = ["M1", "M2"]               # M1 — гранулят (кг), M2 — комплектующие (комплект)


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)

    # Производительность линии l на продукте p, шт/ч (0 — линия не оснащена под продукт).
    rate = rng.integers(40, 91, size=(4, 4)).astype(float)
    rate[rng.random((4, 4)) < 0.2] = 0.0
    # Каждая линия выпускает хотя бы два продукта, каждый продукт — хотя бы на двух линиях.
    for l in range(4):
        while (rate[l] > 0).sum() < 2:
            p = rng.integers(4)
            rate[l, p] = rng.integers(40, 91)
    for p in range(4):
        while (rate[:, p] > 0).sum() < 2:
            l = rng.integers(4)
            rate[l, p] = rng.integers(40, 91)
    pd.DataFrame(rate, index=LINES, columns=PRODUCTS).rename_axis("line").to_csv(OUT / "rate.csv")

    # Коэффициент эффективности смены (ночная смена медленнее).
    eff = pd.Series([1.00, 0.95, 0.85], index=SHIFTS, name="efficiency").rename_axis("shift")
    eff.to_csv(OUT / "shift_efficiency.csv")

    # Фонд времени линии в смене, ч: 8 ч минус плановое обслуживание.
    maint = rng.choice([0.0, 0.0, 0.0, 0.5, 1.0, 2.0], size=(4, 3))
    hours = 8.0 - maint
    pd.DataFrame(hours, index=LINES, columns=SHIFTS).rename_axis("line").to_csv(OUT / "line_hours.csv")

    # Численность расчёта линии, чел. (на 1 ч работы линии нужно crew_l чел.-ч).
    crew = pd.Series(rng.integers(2, 5, size=4).astype(float), index=LINES, name="crew").rename_axis("line")
    crew.to_csv(OUT / "crew.csv")
    # Фонд рабочего времени операторов в смене, чел.-ч.
    full = float((crew * 8).sum())
    labor = pd.Series(np.round(full * np.array([0.85, 0.80, 0.55])), index=SHIFTS,
                      name="labor_hours").rename_axis("shift")
    labor.to_csv(OUT / "labor.csv")

    # Расход материалов на единицу продукта и суточный запас материалов.
    use = np.round(rng.uniform(0.2, 1.2, size=(2, 4)), 2)
    use[1] = rng.integers(1, 4, size=4)            # комплектующие — целое число на изделие
    pd.DataFrame(use, index=MATERIALS, columns=PRODUCTS).rename_axis("material").to_csv(OUT / "material_use.csv")

    # Цена (для оценки выпуска в стоимостном выражении), руб/шт.
    price = np.round(rng.uniform(300, 900, size=4), -1)

    # Ёмкость рынка (верхняя граница) и контрактный минимум, шт/сут.
    cap_line = np.array([sum(rate[l, p] * hours[l].sum() * 0.93 for l in range(4)) for p in range(4)])
    dmax = np.round(cap_line * rng.uniform(0.30, 0.45, size=4), -1)
    dmin = np.round(dmax * rng.uniform(0.25, 0.40, size=4), -1)
    pd.DataFrame({"price": price, "d_min": dmin, "d_max": dmax}, index=PRODUCTS).rename_axis("product") \
        .to_csv(OUT / "products.csv")

    # Запас материалов на сутки: доля от потребности при выпуске на уровне ёмкости рынка.
    need = use @ dmax
    stock = np.round(need * np.array([0.66, 0.90]), -1)
    pd.Series(stock, index=MATERIALS, name="stock").rename_axis("material").to_csv(OUT / "material_stock.csv")

    json.dump({"seed": SEED, "variant": 8, "N": 2, "Q": 1, "Y": 26,
               "units": {"x": "шт за смену", "rate": "шт/ч", "line_hours": "ч", "crew": "чел.",
                         "labor": "чел.-ч", "material_use": "кг/шт (M1), компл./шт (M2)",
                         "stock": "кг/сут (M1), компл./сут (M2)", "price": "руб/шт",
                         "d_min/d_max": "шт/сут"}},
              open(OUT / "meta.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
