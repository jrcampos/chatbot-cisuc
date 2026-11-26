from query_understanding.qa_metrics import (
    bootstrap_paired,
    coverage,
    extract_facts,
    is_abstention,
    unsupported_facts,
    win_tie_loss,
)

GT = ("O projeto SAPRA foi financiado pela FCT entre 2019 e 2022 e coordenado por Marco Vieira, "
      "com foco em alocação de recursos baseada em popularidade.")


def test_extract_facts_numbers_names_acronyms_keywords():
    f = extract_facts(GT)
    assert {"2019", "2022"} <= set(f["numbers"])
    assert "marco vieira" in f["names"] and "sapra" in f["names"] and "fct" in f["names"]
    assert "popularidade" in f["keywords"] and "recursos" in f["keywords"]
    assert "projeto" not in f["keywords"]          # generic domain words are stopwords


def test_coverage_is_accent_and_case_insensitive():
    ans = "SAPRA (2019-2022), financiado pela fct, coordenado por Marco Vieira; aloca recursos por popularidade."
    c = coverage(extract_facts(GT), ans)
    assert c["names"] == 1.0 and c["numbers"] == 1.0 and c["all"] > 0.8
    assert coverage(extract_facts(GT), "Não sei.")["all"] == 0.0


def test_unsupported_facts_ignore_question_words():
    ctx = "Marco Vieira coordena o SAPRA desde 2019."
    ans = "O SAPRA é coordenado por Marco Vieira desde 2019 e teve 3 milhões de euros da ANI."
    u = unsupported_facts(ans, ctx, question="Quem coordena o SAPRA?")
    assert set(u["unsupported"]) == {"3", "ani"} and u["rate"] > 0


def test_abstention_detection_pt_en():
    assert is_abstention("I'm sorry, but I don't have that information in my current database.")
    assert is_abstention("Lamento, mas não tenho essa informação na minha base de dados.")
    assert not is_abstention("O SAPRA foi financiado pela FCT.")


def test_win_tie_loss_and_bootstrap():
    a = [0.1, 0.5, 0.9, 0.5]
    b = [0.6, 0.5, 0.2, 0.55]
    assert win_tie_loss(a, b, tie=0.1) == {"win": 1, "tie": 2, "loss": 1}
    ci = bootstrap_paired(a, b, n=500, seed=1)
    assert ci["mean_diff"] == round((0.5 + 0 - 0.7 + 0.05) / 4, 4)
    assert ci["ci95"][0] <= ci["mean_diff"] <= ci["ci95"][1]
