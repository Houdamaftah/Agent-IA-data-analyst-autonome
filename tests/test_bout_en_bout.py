"""Test de bout en bout : le benchmark complet avec l'oracle (sans clé API, sans réseau)."""

from agent_analyste.agent import ConfigAgent
from agent_analyste.evaluation.analyse import analyser
from agent_analyste.evaluation.banc import ConfigBanc, executer_banc
from agent_analyste.evaluation.oracle import OracleLLM
from agent_analyste.evaluation.questions import charger_questions


def test_oracle_obtient_100_pourcent(tmp_path):
    questions = charger_questions(ids=["Q01", "Q09", "Q19", "Q23", "Q24", "Q26", "Q30"])
    lignes = executer_banc(
        questions,
        lambda q, sb: OracleLLM(q, sb.dossier_donnees),
        ConfigAgent(),
        ConfigBanc(nom="oracle"),
        dossier_resultats=tmp_path,
        afficher=lambda *_: None,
    )
    echecs = [(r["id"], r["detail"]) for r in lignes if not r["correct"]]
    assert not echecs, echecs

    # Reprise : relancer ne refait pas les questions déjà traitées.
    assert executer_banc(questions, lambda q, sb: OracleLLM(q, sb.dossier_donnees), ConfigAgent(),
                         ConfigBanc(nom="oracle"), dossier_resultats=tmp_path, afficher=lambda *_: None) == []

    rapport = analyser(tmp_path)
    assert "100%" in rapport.read_text(encoding="utf-8")
    assert (tmp_path / "figures" / "reussite_globale.png").exists()
