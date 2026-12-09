"""ЛР3. Запись сырых значений переменных решения в CSV (вход для независимой проверки)."""
from pathlib import Path

import pandas as pd


def save_raw(d, ix, x, x_csv: Path, aux_csv: Path) -> None:
    C = d.courses
    rows = []
    for k in range(ix.K):
        for dd in range(ix.D):
            for t in range(ix.T):
                v = float(x[ix.x(k, dd, t)])
                if v > 1e-9:
                    rows.append((C.group[k], C.course[k], d.days[dd], t + 1, v))
    pd.DataFrame(rows, columns=["group", "course", "day", "slot", "value"]).to_csv(x_csv, index=False)
    aux = [(g, d.days[dd], x[ix.y(gi, dd)], x[ix.f(gi, dd)], x[ix.l(gi, dd)], x[ix.w(gi, dd)])
           for gi, g in enumerate(d.groups) for dd in range(ix.D)]
    pd.DataFrame(aux, columns=["group", "day", "y", "f", "l", "w"]).to_csv(aux_csv, index=False)
