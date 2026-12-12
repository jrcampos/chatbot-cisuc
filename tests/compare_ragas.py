"""
Compares the results CSVs of several Ragas runs over the same questions (the first one is the baseline).

For each run: the mean of each metric (NaN ignored, NaN counted). Against the baseline: the paired mean difference
per metric with a 95% bootstrap interval (questions resampled, seed fixed); an interval that excludes 0 is marked *.
Per topic: the mean of each metric for every run. Questions are matched by their text, so a question the judge
dropped in one run (NaN or missing) only leaves that pair out.

Usage:  python3 tests/compare_ragas.py BASE.csv RUN.csv [RUN.csv ...]
A run is named after the folder of its CSV (OUT/<variant>/ragas_evaluation_results.csv -> <variant>).
Writes compare_ragas.md to COMPARE_OUT (default: ./compare_ragas.md) and prints it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICAS = ["context_precision_topk", "context_recall", "faithfulness", "answer_relevancy", "answer_correctness"]
BOOTSTRAP = 2000


def nome_da_corrida(caminho: Path) -> str:
    return caminho.parent.name or caminho.stem


def carregar(caminho: Path) -> pd.DataFrame:
    """One row per question, indexed by its text (a repeated question gets a counter, so none is lost)."""
    df = pd.read_csv(caminho)
    df["_chave"] = df["user_input"] + "#" + df.groupby("user_input").cumcount().astype(str)
    return df.set_index("_chave")


def intervalo_bootstrap(diferencas: np.ndarray, seed: int = 42) -> tuple[float, float]:
    """95% interval of the mean difference, resampling the question pairs."""
    rng = np.random.default_rng(seed)
    medias = rng.choice(diferencas, size=(BOOTSTRAP, len(diferencas)), replace=True).mean(axis=1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def tabela(cabecalho: list[str], linhas: list[list[object]]) -> list[str]:
    return ["| " + " | ".join(cabecalho) + " |", "|" + "---|" * len(cabecalho)] + ["| " + " | ".join(str(c) for c in l) + " |" for l in linhas] + [""]


def relatorio(nomes: list[str], dfs: list[pd.DataFrame]) -> list[str]:
    metricas = [m for m in METRICAS if all(m in df.columns for df in dfs)]
    L = ["# Comparação Ragas entre corridas", "", f"Base: `{nomes[0]}`. Perguntas por corrida: " + ", ".join(f"{n} {len(d)}" for n, d in zip(nomes, dfs)) + ".", ""]

    L += ["## Média de cada métrica (NaN ignorados)", ""]
    linhas = []
    for nome, df in zip(nomes, dfs):
        linhas.append([nome] + [f"{df[m].mean():.3f} (NaN {int(df[m].isna().sum())})" for m in metricas])
    L += tabela(["Corrida"] + metricas, linhas)

    L += ["## Diferença emparelhada contra a base (média e intervalo bootstrap de 95%)", "",
          "Só entram as perguntas com valor nas duas corridas. * = o intervalo não inclui 0.", ""]
    linhas = []
    for nome, df in list(zip(nomes, dfs))[1:]:
        celulas = []
        for m in metricas:
            par = pd.concat([dfs[0][m], df[m]], axis=1, keys=["base", "run"]).dropna()
            if par.empty:
                celulas.append("–")
                continue
            dif = (par["run"] - par["base"]).to_numpy()
            lo, hi = intervalo_bootstrap(dif)
            celulas.append(f"{dif.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''} (n={len(dif)})")
        linhas.append([nome] + celulas)
    L += tabela(["Corrida vs base"] + metricas, linhas)

    if all("topico" in df.columns for df in dfs):
        L += ["## Média por tópico", ""]
        for m in metricas:
            topicos = sorted(set().union(*(set(df["topico"].dropna()) for df in dfs)))
            linhas = []
            for t in topicos:
                linha = [t]
                for df in dfs:
                    sel = df.loc[df["topico"] == t, m]
                    linha.append(f"{sel.mean():.3f} (n={int(sel.notna().sum())})" if sel.notna().any() else "–")
                linhas.append(linha)
            L += [f"### {m}", ""] + tabela(["Tópico"] + nomes, linhas)
    return L


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    caminhos = [Path(a) for a in argv]
    nomes = [nome_da_corrida(c) for c in caminhos]
    texto = "\n".join(relatorio(nomes, [carregar(c) for c in caminhos]))
    Path(os.environ.get("COMPARE_OUT", "compare_ragas.md")).write_text(texto, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
