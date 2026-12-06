"""
Offline evaluation of the query-understanding planner: runs ONLY the planner and the compiler (one
small-model call per question; no RAG, no generator, no judge) over the ground truth and reports how often it
links the entities a question names, compiles ONE named entity into a set over its whole type, declines or
asks instead of searching, or falls back. Minutes instead of the ~16 h of a Ragas run.

  python3 tests/diagnostics/eval_planner.py run [--out DIR] [--split dev|test|all] [--limit N]
  python3 tests/diagnostics/eval_planner.py compare BASE_DIR RUN_DIR [RUN_DIR ...]
  python3 tests/diagnostics/eval_planner.py split --out FILE [--split dev|test|all]   (ground truth for the Ragas run)

Needs an Ollama with the QU model at OLLAMA_URL (model: QU_MODEL, default llama3.1:8b; QU_TIMEOUT_S, default 30),
the entity index file (preprocessing/structured/entity_index.py output), the English ground truth and corpus.json
(the same files as the other diagnostics). The QU_* switches in the environment are what a run measures: run
twice, with and without a switch, and `compare` (exact McNemar on the paired questions).

--split dev is a fixed stratified sample (by topic, seed 42) of --dev-size questions for tuning; test is the rest.
Nothing is to be tuned on test.

Gold: tests/diagnostics/gold.py (entities named in the question or in the reference answer, by corpus names).
A plan entity counts as a gold entity when the gold entity's names match its name (a group: its id).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "application" / "Orchestrator"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gold  # noqa: E402
from compare_runs import mcnemar  # noqa: E402

DIRETAS = ("clarification", "off_topic", "forbidden")


def amostra_desenvolvimento(qa_pairs: list[dict[str, Any]], tamanho: int, seed: int = 42) -> list[int]:
    """Indices of the development sample: proportional per topic, fixed seed, file order."""
    por_topico: dict[str, list[int]] = {}
    for i, q in enumerate(qa_pairs):
        por_topico.setdefault(q.get("topico", "N/A"), []).append(i)
    rng = random.Random(seed)
    escolhidas: list[int] = []
    for indices in por_topico.values():
        n = min(len(indices), max(1, round(len(indices) * tamanho / len(qa_pairs))))
        escolhidas += rng.sample(indices, n)
    return sorted(escolhidas)[:tamanho]


def selecionar_indices(qa_pairs: list[dict[str, Any]], split: str, dev_size: int) -> list[int]:
    """Indices of the questions of a split: dev (the fixed sample), test (the rest) or all."""
    if split == "all":
        return list(range(len(qa_pairs)))
    dev = set(amostra_desenvolvimento(qa_pairs, dev_size))
    return [i for i in range(len(qa_pairs)) if (i in dev) == (split == "dev")]


def dividir(args: argparse.Namespace) -> int:
    """Writes the ground truth restricted to a split, in the same format, for the Ragas evaluator
    (RAGAS_GROUND_TRUTH_FILE): the dev questions the planner was tuned on are the ones the judge sees."""
    gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    qa = gt["qa_pairs"]
    escolhidas = [qa[i] for i in selecionar_indices(qa, args.split, args.dev_size)]
    saida = Path(args.out)
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps({**gt, "qa_pairs": escolhidas}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(escolhidas)} questions ({args.split}) -> {saida}")
    return 0


def corresponde(ent: gold.Entidade, eid: str, nome: str) -> bool:
    """Is the plan entity (id, name) the gold entity?"""
    if ent.tipo == "grupo":
        return eid.startswith("group:") and eid.split(":", 1)[1] in ent.ficheiros
    prefixo = "person:" if ent.tipo == "pessoa" else "project:"
    return eid.startswith(prefixo) and ent.citada_em(nome)


def avaliar(item: dict[str, Any], qu: Any, por_chave: dict[tuple[str, str], gold.Entidade],
            entidades: list[gold.Entidade]) -> dict[str, Any]:
    """The planner's record for one question. `qu` needs plan(), direct_answer() and compile()."""
    from query_understanding.planner import plan_failure

    t0 = time.perf_counter()
    plano = qu.plan(item["question"])
    segundos = time.perf_counter() - t0
    ouro = [por_chave[(g["tipo"], g["nome"])] for g in gold.ouro(item, entidades)]
    rec: dict[str, Any] = {"question": item["question"], "topico": item.get("topico"),
                           "dificuldade": item.get("dificuldade"), "plan_s": round(segundos, 3), "ouro": len(ouro),
                           "entidades": [], "clausulas": [], "ouro_ligado": 0, "ligadas_certas": 0, "modo_errado": False}
    if plano is None:
        rec.update(caminho="base", motivo=plan_failure.get() or "plan_none")
        return rec
    direta = qu.direct_answer(plano) is not None
    ents = [(e["id"], e["type"], e.get("name") or e["id"]) for e in plano.get("entities", [])]
    clausulas = []
    if not direta:
        clausulas = [{"modo": c.mode, "alvo": c.target, "n": len(c.ids)} for c in qu.compile(plano, False).clauses]
    rec.update(
        caminho="direta" if direta else "qu", motivo=plano["intent"] if direta else "", intent=plano["intent"],
        operation=plano.get("operation"), entidades=[list(e) for e in ents], clausulas=clausulas,
        ouro_ligado=sum(any(corresponde(g, i, n) for i, _, n in ents) for g in ouro),
        ligadas_certas=sum(any(corresponde(g, i, n) for g in ouro) for i, _, n in ents),
        # one named entity whose ONLY clause is a set of its own type; a group question that also lists projects
        # or people has other clauses (or another target), and a set is then the right answer
        modo_errado=len(ents) == 1 and len(clausulas) == 1 and clausulas[0]["modo"] == "set" and clausulas[0]["alvo"] == ents[0][1],
        extractor={k: (plano.get("extractor") or {}).get(k) for k in ("mode", "latency_ms", "prompt_tokens", "output_tokens")},
    )
    return rec


def _pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}% ({n}/{d})" if d else "–"


def resumir(registos: list[dict[str, Any]]) -> list[str]:
    linhas = ["# Avaliação offline do planeador", "",
              "| Grupo | Perguntas | Caminho antigo (fallback) | Direta (pergunta/fora do tema) | Modo errado (1 entidade → conjunto) "
              "| Entidades de ouro ligadas | Ligações certas |", "|---|---|---|---|---|---|---|"]
    grupos = {"TODAS": registos}
    for r in registos:
        grupos.setdefault(r["topico"] or "N/A", []).append(r)
    for nome, rs in grupos.items():
        com_uma = [r for r in rs if len(r["entidades"]) == 1 and r["caminho"] == "qu"]
        ouro, ligado = sum(r["ouro"] for r in rs), sum(r["ouro_ligado"] for r in rs)
        ligadas, certas = sum(len(r["entidades"]) for r in rs), sum(r["ligadas_certas"] for r in rs)
        linhas.append(f"| {nome} | {len(rs)} | {_pct(sum(r['caminho'] == 'base' for r in rs), len(rs))} "
                      f"| {_pct(sum(r['caminho'] == 'direta' for r in rs), len(rs))} "
                      f"| {_pct(sum(r['modo_errado'] for r in com_uma), len(com_uma))} "
                      f"| {_pct(ligado, ouro)} | {_pct(certas, ligadas)} |")
    lat = sorted(r["extractor"]["latency_ms"] for r in registos if r.get("extractor") and r["extractor"].get("latency_ms"))
    linhas += ["", "Motivos do caminho antigo: " + (", ".join(f"{k} {v}" for k, v in Counter(
        r["motivo"] for r in registos if r["caminho"] == "base").most_common()) or "nenhum"),
        "Direta por intenção: " + (", ".join(f"{k} {v}" for k, v in Counter(
            r["motivo"] for r in registos if r["caminho"] == "direta").most_common()) or "nenhuma")]
    if lat:
        linhas.append(f"Chamada do modelo (ms): mediana {statistics.median(lat):.0f}, p95 {lat[int(0.95 * (len(lat) - 1))]:.0f}, "
                      f"máximo {lat[-1]:.0f} (n={len(lat)})")
    return linhas + [""]


SINAIS = {"caminho antigo": lambda r: r["caminho"] == "base", "resposta direta": lambda r: r["caminho"] == "direta",
          "modo errado": lambda r: r["modo_errado"]}


def comparar(nome_base: str, base: list[dict[str, Any]], nome: str, outro: list[dict[str, Any]]) -> list[str]:
    """Paired by question: how many questions got worse / better on each flag, with the exact McNemar p."""
    a, b = {r["question"]: r for r in base}, {r["question"]: r for r in outro}
    comuns = [q for q in a if q in b]
    linhas = [f"## {nome} contra {nome_base} ({len(comuns)} perguntas emparelhadas)", "",
              "| Sinal | Base | Esta corrida | Piorou | Melhorou | p (McNemar) |", "|---|---|---|---|---|---|"]
    for sinal, f in SINAIS.items():
        piora = sum(f(b[q]) and not f(a[q]) for q in comuns)
        melhora = sum(f(a[q]) and not f(b[q]) for q in comuns)
        linhas.append(f"| {sinal} | {sum(f(a[q]) for q in comuns)} | {sum(f(b[q]) for q in comuns)} | {piora} | {melhora} "
                      f"| {mcnemar(piora, melhora):.3f} |")
    ligado = lambda rs: (sum(rs[q]["ouro_ligado"] for q in comuns), sum(rs[q]["ouro"] for q in comuns))  # noqa: E731
    linhas.append("")
    linhas.append(f"Entidades de ouro ligadas: base {_pct(*ligado(a))}, esta corrida {_pct(*ligado(b))}")
    return linhas + [""]


def construir_qu(indice: dict[str, Any], modelo: str, ollama_url: str, timeout_s: float) -> Any:
    from qu_integration import QUSettings, QueryUnderstanding
    from query_understanding.structured import Budget

    definicoes = QUSettings(mode="on", model=modelo, timeout_s=timeout_s, log_query_text=False, provider="ollama",
                            rag_base_url="", budget=Budget())
    qu = QueryUnderstanding(definicoes, ollama_url=ollama_url)
    qu.build_from_index(indice)
    return qu


def ler_registos(pasta: Path) -> list[dict[str, Any]]:
    with (pasta / "planner_eval.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(linha) for linha in fh if linha.strip()]


def correr(args: argparse.Namespace) -> int:
    qa = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))["qa_pairs"]
    indices = selecionar_indices(qa, args.split, args.dev_size)
    if args.limit:
        passo = max(1, len(indices) // args.limit)
        indices = indices[::passo][: args.limit]
    entidades = gold.carregar_entidades(args.corpus)
    por_chave = {(e.tipo, e.nome): e for e in entidades}
    indice = json.loads(Path(args.index).read_text(encoding="utf-8"))
    qu = construir_qu(indice, os.environ.get("QU_MODEL", "llama3.1:8b"), os.environ["OLLAMA_URL"],
                      float(os.environ.get("QU_TIMEOUT_S", "30")))
    saida = Path(args.out)
    saida.mkdir(parents=True, exist_ok=True)
    registos = []
    with (saida / "planner_eval.jsonl").open("w", encoding="utf-8") as fh:
        for n, i in enumerate(indices, 1):
            rec = avaliar(qa[i], qu, por_chave, entidades)
            registos.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{n}/{len(indices)}] {rec['caminho']:6s} {rec.get('intent', rec['motivo'])}", flush=True)
    texto = "\n".join(resumir(registos))
    (saida / "planner_eval.md").write_text(texto, encoding="utf-8")
    print(texto)
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="comando", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default=".local/planner-eval")
    r.add_argument("--index", default=os.environ.get("DIAG_ENTITY_INDEX", ".local/enriched/entity_index.json"))
    r.add_argument("--ground-truth", default=os.environ.get(
        "DIAG_GROUND_TRUTH_FILE", "tests/qa_generation/output/ragas_ground_truth_en.json"))
    r.add_argument("--corpus", default=os.environ.get("DIAG_CORPUS_FILE", "tests/qa_generation/corpus/corpus.json"))
    r.add_argument("--split", choices=("dev", "test", "all"), default="all")
    r.add_argument("--dev-size", type=int, default=100)
    r.add_argument("--limit", type=int, default=0, help="N questions spread over the selection (smoke test)")
    c = sub.add_parser("compare")
    c.add_argument("pastas", nargs="+")
    s = sub.add_parser("split", help="write the ground truth restricted to a split (for the Ragas evaluator)")
    s.add_argument("--out", required=True)
    s.add_argument("--ground-truth", default=os.environ.get(
        "DIAG_GROUND_TRUTH_FILE", "tests/qa_generation/output/ragas_ground_truth_en.json"))
    s.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    s.add_argument("--dev-size", type=int, default=100)
    args = ap.parse_args(argv)
    if args.comando == "run":
        return correr(args)
    if args.comando == "split":
        return dividir(args)
    pastas = [Path(p) for p in args.pastas]
    base = ler_registos(pastas[0])
    texto = "\n".join(l for p in pastas[1:] for l in comparar(pastas[0].name, base, p.name, ler_registos(p)))
    print(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
