"""Вывод чисел и таблиц в LaTeX: все числа отчёта берутся из расчёта, а не переписываются вручную."""
from __future__ import annotations

import math
from pathlib import Path


def num(x: float, nd: int = 2, sign: bool = False) -> str:
    """Число в русской записи: пробел-разделитель тысяч, запятая перед дробной частью."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "---"
    if isinstance(x, float) and math.isinf(x):
        return r"$+\infty$" if x > 0 else r"$-\infty$"
    if abs(x) < 0.5 * 10 ** (-nd):
        x = 0.0
    s = f"{abs(x):,.{nd}f}".replace(",", " ").replace(".", "{,}")
    s = s.replace(" ", r"\,")
    if x < 0:
        s = r"\ensuremath{-}" + s
    elif sign and x > 0:
        s = r"\ensuremath{+}" + s
    return s


def sci(x: float, nd: int = 1) -> str:
    """Малое число для формулы: 6{,}5\\cdot 10^{-9} (использовать внутри $...$)."""
    x = float(x)
    if x == 0:
        return "0"
    m, e = f"{x:.{nd}e}".split("e")
    return m.replace(".", "{,}") + r"\cdot 10^{" + str(int(e)) + "}"


class Macros:
    """Набор \\newcommand для отчёта: \\Mname{} -> значение."""

    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def __setitem__(self, key: str, value: str) -> None:
        assert key.isalpha(), key
        self.items[key] = value

    def write(self, path: Path) -> None:
        lines = ["% Файл сгенерирован автоматически (run.py). Не редактировать вручную."]
        for k, v in self.items.items():
            lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def table(path: Path, header: list[str], rows: list[list[str]], align: str) -> None:
    out = [f"\\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
