"""
CISUC RAG Evaluation — Fase 1b: Validação do Ground Truth.

Verifica se cada par pergunta/ground_truth em ragas_ground_truth.json é
suportado pelo texto de onde foi gerado. Compara apenas contra o texto do
corpus (tests/qa_generation/corpus/corpus.json) — não faz qualquer chamada
ao RAG API, ao Orchestrator ou à Chroma em runtime. Isto é distinto da
avaliação em tests/rag_ravluator.py (Fases 2/3), que compara as RESPOSTAS
DO CHATBOT com este ground_truth; aqui valida-se o próprio ground_truth
antes de ele ser usado como referência nessa avaliação.

Como se sabe que texto gerou cada pergunta: cada par guarda o seu lote
("lote") e os ids dos documentos de origem ("fontes"), gravados por
generate_ground_truth.py. O contexto é reconstruído a partir desses ids,
com a mesma função (texto_para_prompt) e o mesmo limite de caracteres usados
na geração. Se um id não existir no corpus.json atual, ou se o corpus tiver
sido extraído noutra data, o script aborta: validar contra outro corpus daria
vereditos sem sentido.

Cada lote é validado com uma chamada separada ao modelo (o mesmo do
gerador, escolhido por QA_LLM_PROVIDER), desta vez como verificador de factos, não
gerador: recebe o mesmo texto-fonte do lote e as perguntas/respostas
geradas a partir dele, e devolve um veredito por pergunta:

- suportado: a resposta está completa e corretamente fundamentada no texto.
- parcialmente_suportado: parcialmente correta, incompleta ou imprecisa.
- nao_suportado: não fundamentada pelo texto (inventada, errada, sem relação).

Nunca corrige automaticamente — para "parcialmente_suportado" e
"nao_suportado" apenas sugere uma correção em sugestao_correcao, para
revisão manual. "erro_validacao" marca perguntas cujo veredito o modelo não
devolveu (falha de parsing) — tratadas como sinalizadas, não como aprovadas.

Retomável: os vereditos são gravados em <input>_validacao.json após cada
lote, associados a (lote, pergunta). Correr de novo valida só as perguntas
sem veredito (novas, regeneradas ou de um lote interrompido), sem repetir
chamadas já pagas, e descarta vereditos de perguntas que foram retiradas. Nunca escreve em ragas_ground_truth.json — só lê.

Output (em tests/qa_generation/output/, caminhos absolutos — não dependem do
diretório a partir do qual o script é chamado):
- ragas_ground_truth_validacao.json — veredito de cada pergunta, associado a
  (lote, pergunta).
- ragas_ground_truth_sinalizados.json — apenas os pares parcialmente_suportado/
  nao_suportado/erro_validacao, para revisão manual.

Uso:
    python3 tests/qa_generation/validate_ground_truth.py
    python3 tests/qa_generation/validate_ground_truth.py --input tests/qa_generation/output/estrategico.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_DIR))
import generate_ground_truth as ggt  # noqa: E402 — reutiliza corpus, contexto e invocar_llm

OUTPUT_DIR = SCRIPT_DIR / "output"
GROUND_TRUTH_FILE = OUTPUT_DIR / "ragas_ground_truth.json"


def ficheiros_saida(ground_truth_file):
    """Ficheiros de validação e de sinalizados, ao lado do ground truth validado."""
    stem = ground_truth_file.with_suffix("")
    return Path(f"{stem}_validacao.json"), Path(f"{stem}_sinalizados.json")


def ficheiro_uso(ground_truth_file):
    return Path(f"{ground_truth_file.with_suffix('')}_uso_validacao.json")


def carregar_ground_truth(ground_truth_file):
    with ground_truth_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def agrupar_por_lote(qa_pairs, indice):
    """Agrupa os pares pelo lote de origem, pela ordem em que aparecem no ficheiro.

    Aborta (RuntimeError) se algum par não tiver proveniência ou referir um
    documento que não existe no corpus atual.
    """
    lotes = {}
    for idx, par in enumerate(qa_pairs):
        if "lote" not in par or "fontes" not in par:
            raise RuntimeError(
                f"O par {idx} não tem 'lote'/'fontes'. Este ficheiro foi gerado por uma versão "
                "anterior de generate_ground_truth.py, sem proveniência por pergunta."
            )
        em_falta = [f for f in par["fontes"] if f not in indice]
        if em_falta:
            raise RuntimeError(f"O par {idx} refere documentos ausentes do corpus: {em_falta}")
        lote = lotes.setdefault(par["lote"], {
            "lote_id": par["lote"],
            "topico": par["topico"],
            "docs": [indice[f] for f in par["fontes"]],
            "pares": [],
            "indices": [],
        })
        lote["pares"].append(par)
        lote["indices"].append(idx)
    return list(lotes.values())


def verificar_corpus(meta_gt, corpus):
    gerado_com = meta_gt.get("corpus_extraido_em")
    atual = corpus.get("_meta", {}).get("extracted_at")
    if gerado_com and atual and gerado_com != atual:
        raise RuntimeError(
            f"O ground truth foi gerado com o corpus extraído em {gerado_com}, "
            f"mas o corpus.json atual foi extraído em {atual}. Não avançar."
        )


def montar_prompt_validacao(lote):
    contexto = ggt.texto_para_prompt(lote["docs"])

    perguntas_texto = "\n".join(
        f"{i + 1}. Question: {p['question']}\n   Answer: {p['ground_truth']}"
        for i, p in enumerate(lote["pares"])
    )

    system_prompt = """You are a rigorous Fact Checker.
You will receive source documents and a numbered list of question/answer
pairs that were supposedly generated only from those documents.

For each pair, check whether the answer is supported by the documents,
without inventing, extrapolating or using knowledge outside them.

The questions will be asked to an assistant that searches a larger knowledge
base and has never seen these documents. Also consider:
- whether the question has a single correct answer: if the documents (for
  example, a project's complete member list) show that another person or
  project also fits the question and the answer leaves it out, the verdict
  is "parcialmente_suportado";
- if the question or the answer refers to "the text" or "the document"
  instead of naming the entity, or if the answer claims that something does
  not exist or is not mentioned, the verdict is "nao_suportado";
- if the question or the answer is not in English, the verdict is
  "nao_suportado".

Give each pair one verdict:
- "suportado": the answer is complete and correctly grounded in the documents.
- "parcialmente_suportado": partly correct, incomplete or imprecise.
- "nao_suportado": not grounded in the documents (invented, wrong or unrelated).

For "parcialmente_suportado" and "nao_suportado", write the correct answer,
in English and based only on the documents, in "sugestao_correcao". For
"suportado", use null.

Return STRICTLY JSON with this structure, with one verdict per question
given, using the same numbering:
{
    "vereditos": [
        {"numero": 1, "veredito": "suportado", "sugestao_correcao": null}
    ]
}
"""

    human_prompt = f"{contexto}\n\n--- PAIRS TO CHECK ---\n{perguntas_texto}"
    return system_prompt, human_prompt


def validar_lote(lote):
    system_prompt, human_prompt = montar_prompt_validacao(lote)
    resposta = ggt.invocar_llm(system_prompt, human_prompt, papel="validar")
    veredictos_por_numero = {
        v.get("numero"): v for v in resposta.get("vereditos", []) if isinstance(v.get("numero"), int)
    }

    resultados = []
    for i, par in enumerate(lote["pares"]):
        v = veredictos_por_numero.get(i + 1)
        resultados.append({
            "index": lote["indices"][i],
            "lote": lote["lote_id"],
            "topico": par["topico"],
            "dificuldade": par["dificuldade"],
            "question": par["question"],
            "ground_truth": par["ground_truth"],
            "veredito": v.get("veredito", "erro_validacao") if v else "erro_validacao",
            "sugestao_correcao": v.get("sugestao_correcao") if v else None,
            "avisos": par.get("avisos", []),
        })
    return resultados


def chave_par(par):
    return (par.get("lote"), str(par.get("question", "")).strip())


def carregar_resultados(validation_file):
    if validation_file.exists():
        with validation_file.open("r", encoding="utf-8") as f:
            return json.load(f).get("resultados", [])
    return []


def gravar_resultados(validation_file, flagged_file, resultados, qa_pairs):
    """Grava os vereditos pela ordem atual do ground truth, com os índices atuais."""
    posicao = {chave_par(p): i for i, p in enumerate(qa_pairs)}
    resultados = sorted(
        (r for r in resultados if chave_par(r) in posicao), key=lambda r: posicao[chave_par(r)]
    )
    for r in resultados:
        r["index"] = posicao[chave_par(r)]
    with validation_file.open("w", encoding="utf-8") as f:
        json.dump({"resultados": resultados}, f, indent=2, ensure_ascii=False)
    sinalizados = [r for r in resultados if r["veredito"] != "suportado"]
    with flagged_file.open("w", encoding="utf-8") as f:
        json.dump({"total_sinalizados": len(sinalizados), "sinalizados": sinalizados}, f, indent=2, ensure_ascii=False)
    return resultados


def fase_1b_validar_ground_truth(ground_truth_file=GROUND_TRUTH_FILE):
    """Valida as perguntas que ainda não têm veredito.

    Os vereditos ficam associados a (lote, pergunta): correr de novo valida só
    perguntas novas ou regeneradas, e descarta vereditos de perguntas retiradas.
    """
    print("\n--- FASE 1b: VALIDAÇÃO DO GROUND TRUTH ---")
    ggt.verificar_configuracao()
    validation_file, flagged_file = ficheiros_saida(ground_truth_file)
    ground_truth = carregar_ground_truth(ground_truth_file)
    qa_pairs = ground_truth["qa_pairs"]
    corpus = ggt.carregar_corpus()
    verificar_corpus(ground_truth.get("_meta", {}), corpus)
    indice = ggt.indexar_documentos(ggt.construir_documentos(corpus))
    ggt.USO.extend(json.loads(ficheiro_uso(ground_truth_file).read_text(encoding="utf-8"))["chamadas"]
                   if ficheiro_uso(ground_truth_file).exists() else [])

    resultados = gravar_resultados(validation_file, flagged_file, carregar_resultados(validation_file), qa_pairs)
    feitos = {chave_par(r) for r in resultados}
    pendentes = [p for p in qa_pairs if chave_par(p) not in feitos]
    plano = agrupar_por_lote(pendentes, indice) if pendentes else []
    posicao = {chave_par(p): i for i, p in enumerate(qa_pairs)}
    print(f"{len(resultados)} perguntas já validadas; {len(pendentes)} por validar em {len(plano)} lotes.")

    for i, lote in enumerate(plano):
        lote["indices"] = [posicao[chave_par(p)] for p in lote["pares"]]
        print(f" -> A validar lote {i + 1}/{len(plano)} ({lote['lote_id']}, {len(lote['pares'])} perguntas)...")
        try:
            resultados.extend(validar_lote(lote))
            resultados = gravar_resultados(validation_file, flagged_file, resultados, qa_pairs)
        except Exception as e:
            print(f"   [ERRO] Falha no lote {lote['lote_id']}: {e}")
            print("   Os vereditos já obtidos estão gravados. Corre o script de novo para continuar.")
            ggt.gravar_uso(ficheiro_uso(ground_truth_file))
            return

    sinalizados = [r for r in resultados if r["veredito"] != "suportado"]
    print(f"\n✅ VALIDAÇÃO CONCLUÍDA. {len(resultados)} perguntas com veredito.")
    print(f"   Suportadas: {len(resultados) - len(sinalizados)}")
    print(f"   Sinalizadas para revisão: {len(sinalizados)} -> {flagged_file.name}")
    ggt.gravar_uso(ficheiro_uso(ground_truth_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=GROUND_TRUTH_FILE,
                        help="Ground truth a validar; os resultados ficam ao lado, com sufixos _validacao/_sinalizados.")
    parser.add_argument("--modelo", default=None,
                        help="Modelo de validação para esta execução, em vez do configurado.")
    args = parser.parse_args()
    if args.modelo:
        os.environ[ggt.VARIAVEL_MODELO[os.environ.get("QA_LLM_PROVIDER", "vertex")]["validar"]] = args.modelo
    fase_1b_validar_ground_truth(args.input)
