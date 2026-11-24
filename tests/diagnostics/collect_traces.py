"""
Collects the per-stage record of the selected questions from POST /chat/diagnostico.

One JSON line per question is appended (and flushed) to <DIAG_OUT_DIR>/traces.jsonl as soon as the
orchestrator answers, so an interrupted run loses nothing and re-running the same command resumes:
questions already recorded with a diagnostic are skipped, failed ones are tried again.

Configuration comes from the environment (config/evaluation.env, scripts/run-diagnostics.sh):
  DIAG_URL                 .../chat/diagnostico of the orchestrator (needs ORCH_DIAGNOSTICS=true there)
  DIAG_GROUND_TRUTH_FILE   path of the ground truth JSON ({"qa_pairs": [...]}), e.g. the English one
  DIAG_OUT_DIR             folder for traces.jsonl and meta.json
  DIAG_SCOPE               cross | all | cross+control
  DIAG_CONTROL_SIZE        non-cross questions sampled when the scope is cross+control
  DIAG_SEED                seed of that sample
  DIAG_GENERATE            true = also generate the answer; false = stop after retrieval (much faster)
  DIAG_LIMIT               0 = every selected question; N = N of them spread over the selection (smoke test)
  DIAG_TIMEOUT / DIAG_RETRIES / DIAG_RETRY_DELAY   per-question request budget and retry policy
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

CRUZADA = "Estrategico"
# The ground truth is ordered by topic and the Estrategico block is generated as 100 person<->project
# questions followed by 50 group<->project ones (tests/qa_generation/README.md).
PESSOA_PROJETO = 100


def rotular(qa_pairs: list[dict[str, Any]]) -> list[str]:
    """Sub-group of each question: pessoa_projeto, grupo_projeto (cross-entity) or controlo."""
    grupos, vistas = [], 0
    for item in qa_pairs:
        if item.get("topico") == CRUZADA:
            grupos.append("pessoa_projeto" if vistas < PESSOA_PROJETO else "grupo_projeto")
            vistas += 1
        else:
            grupos.append("controlo")
    return grupos


def selecionar(qa_pairs: list[dict[str, Any]], escopo: str, tamanho_controlo: int, seed: int, limite: int) -> list[int]:
    """Indices of the questions to collect, in file order. The control sample is proportional per topic."""
    cruzadas = [i for i, q in enumerate(qa_pairs) if q.get("topico") == CRUZADA]
    conjunto_cruzadas = set(cruzadas)
    outras = [i for i in range(len(qa_pairs)) if i not in conjunto_cruzadas]
    if escopo == "cross":
        escolhidas = cruzadas
    elif escopo == "all":
        escolhidas = list(range(len(qa_pairs)))
    elif escopo == "cross+control":
        rng = random.Random(seed)
        por_topico: dict[str, list[int]] = {}
        for i in outras:
            por_topico.setdefault(qa_pairs[i].get("topico", "N/A"), []).append(i)
        proporcao = tamanho_controlo / max(len(outras), 1)
        amostra: list[int] = []
        for grupo in por_topico.values():
            amostra.extend(rng.sample(grupo, min(len(grupo), max(1, round(len(grupo) * proporcao)))))
        escolhidas = cruzadas + amostra[:tamanho_controlo]
    else:
        raise ValueError(f"DIAG_SCOPE must be cross, all or cross+control, got {escopo!r}")
    escolhidas = sorted(escolhidas)
    if limite and limite < len(escolhidas):
        passo = len(escolhidas) / limite
        escolhidas = [escolhidas[int(k * passo)] for k in range(limite)]
    return escolhidas


def ja_recolhidas(caminho: Path) -> set[int]:
    """Indices that already have a diagnostic in traces.jsonl (a failed attempt does not count)."""
    feitas: set[int] = set()
    if caminho.exists():
        for linha in caminho.read_text(encoding="utf-8").splitlines():
            if linha.strip():
                registo = json.loads(linha)
                if registo.get("diagnostico"):
                    feitas.add(registo["idx"])
    return feitas


class DiagnosticoDesligado(RuntimeError):
    pass


def pedir(url: str, pergunta: str, gerar: bool, timeout: int, tentativas: int, espera: int) -> tuple[dict[str, Any] | None, str | None, int]:
    """POST one question. Timeouts, 5xx and dropped connections are retried; a 4xx is not."""
    erro, feitas = None, 0
    for feitas in range(1, tentativas + 2):
        try:
            resp = requests.post(url, json={"pergunta": pergunta, "gerar": gerar}, timeout=timeout)
            if resp.status_code == 404:
                raise DiagnosticoDesligado("the orchestrator answered 404: start it with ORCH_DIAGNOSTICS=true")
            resp.raise_for_status()
            return resp.json(), None, feitas
        except DiagnosticoDesligado:
            raise
        except Exception as e:  # noqa: BLE001 - any failure is recorded, the run goes on
            erro = str(e)
            estado = getattr(getattr(e, "response", None), "status_code", None)
            if (estado is not None and estado < 500) or feitas > tentativas:
                break
            print(f"   [REPETIR {feitas}/{tentativas}] {erro[:120]} (a aguardar {espera}s)", flush=True)
            time.sleep(espera)
    return None, erro, feitas


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "desconhecido"


def main() -> int:
    url = os.environ["DIAG_URL"]
    gt_path = Path(os.environ["DIAG_GROUND_TRUTH_FILE"])
    out_dir = Path(os.environ["DIAG_OUT_DIR"])
    escopo = os.environ["DIAG_SCOPE"]
    gerar = os.environ["DIAG_GENERATE"].strip().lower() == "true"
    timeout, tentativas, espera = int(os.environ["DIAG_TIMEOUT"]), int(os.environ["DIAG_RETRIES"]), int(os.environ["DIAG_RETRY_DELAY"])

    qa_pairs = json.loads(gt_path.read_text(encoding="utf-8"))["qa_pairs"]
    grupos = rotular(qa_pairs)
    selecao = selecionar(qa_pairs, escopo, int(os.environ["DIAG_CONTROL_SIZE"]), int(os.environ["DIAG_SEED"]), int(os.environ["DIAG_LIMIT"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    traces = out_dir / "traces.jsonl"
    feitas = ja_recolhidas(traces)
    pendentes = [i for i in selecao if i not in feitas]

    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"arranques": []}
    meta.update({"escopo": escopo, "n_selecionadas": len(selecao), "gerar": gerar, "url": url,
                 "ground_truth": gt_path.name, "seed": int(os.environ["DIAG_SEED"]),
                 "control_size": int(os.environ["DIAG_CONTROL_SIZE"])})
    meta["arranques"].append({"quando": datetime.now().isoformat(timespec="seconds"), "git": git_sha(), "pendentes": len(pendentes)})
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[DIAG] {len(selecao)} perguntas selecionadas ({escopo}); {len(feitas & set(selecao))} já recolhidas; "
          f"{len(pendentes)} por fazer. Saída: {traces}", flush=True)

    inicio, ok, falhas = time.time(), 0, 0
    with traces.open("a", encoding="utf-8") as saida:
        for k, i in enumerate(pendentes, 1):
            item = qa_pairs[i]
            t0 = time.time()
            try:
                diag, erro, n = pedir(url, item["question"], gerar, timeout, tentativas, espera)
            except DiagnosticoDesligado as e:
                print(f"[ERRO] {e}", flush=True)
                return 2
            registo = {"idx": i, "topico": item.get("topico"), "dificuldade": item.get("dificuldade"), "grupo": grupos[i],
                       "question": item["question"], "ground_truth": item["ground_truth"],
                       "diagnostico": diag, "erro": erro, "tentativas": n}
            saida.write(json.dumps(registo, ensure_ascii=False) + "\n")
            saida.flush()
            ok, falhas = ok + (diag is not None), falhas + (diag is None)
            decorrido = time.time() - inicio
            eta = decorrido / k * (len(pendentes) - k)
            print(f"[{k}/{len(pendentes)}] idx={i} {grupos[i]:15s} {time.time() - t0:5.1f}s "
                  f"{'OK' if diag else 'ERRO: ' + str(erro)[:80]}  (ETA {eta / 60:.0f} min)", flush=True)

    print(f"[DIAG] fim: {ok} ok, {falhas} com erro, em {(time.time() - inicio) / 60:.1f} min", flush=True)
    return 1 if pendentes and ok == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
