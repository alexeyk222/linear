"""ЛР2, вариант 8. Генерация данных: 4 склада, 6 магазинов, лимиты пропускной способности маршрутов.

Запуск: python generate_data.py  (seed = 10102). Единицы: т/нед, руб/т.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 10102
OUT = Path(__file__).parent / "data"
W = [f"A{i}" for i in range(1, 5)]     # склады
S = [f"B{j}" for j in range(1, 7)]     # магазины


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)
    # координаты на карте 100x100 км
    pw = rng.uniform(0, 100, size=(4, 2))
    ps = rng.uniform(0, 100, size=(6, 2))
    pd.DataFrame(np.r_[pw, ps], index=W + S, columns=["x_km", "y_km"]).rename_axis("node").to_csv(OUT / "coords.csv")
    dist = np.linalg.norm(pw[:, None, :] - ps[None, :, :], axis=2)
    # тариф: погрузка-выгрузка 150 руб/т + 9..13 руб/(т*км) по дороге (округление до 10 руб)
    per_km = rng.uniform(9, 13, size=(4, 6))
    cost = np.round(150 + per_km * dist, -1)
    # спрос магазинов и запасы складов, т/нед
    demand = rng.integers(60, 141, size=6).astype(float)
    share = rng.dirichlet(np.full(4, 6.0))
    supply = np.round(share * demand.sum() * 1.25, 0)
    # пропускная способность маршрутов (лимит рейсов на неделю), т/нед
    cap = np.round(rng.uniform(0.30, 0.85, size=(4, 6)) * demand[None, :], 0)
    pd.DataFrame(cost, index=W, columns=S).rename_axis("from").to_csv(OUT / "cost.csv")
    pd.DataFrame(cap, index=W, columns=S).rename_axis("from").to_csv(OUT / "capacity.csv")
    pd.Series(supply, index=W, name="supply").rename_axis("warehouse").to_csv(OUT / "supply.csv")
    pd.Series(demand, index=S, name="demand").rename_axis("store").to_csv(OUT / "demand.csv")
    json.dump({"seed": SEED, "variant": 8, "units": {"flow": "т/нед", "cost": "руб/т",
                                                     "supply/demand/capacity": "т/нед"}},
              open(OUT / "meta.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
