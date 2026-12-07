from collections import Counter

import pandas as pd
import pytest

from agent_analyste.evaluation.analyse import intervalle_wilson, mcnemar_exact
from agent_analyste.evaluation.donnees import generer_tout
from agent_analyste.evaluation.notation import extraire_nombre, noter
from agent_analyste.evaluation.questions import DOSSIER_DONNEES, Question, charger_questions
from agent_analyste.profiler import detecter_options


@pytest.fixture(scope="module")
def questions():
    return charger_questions()


def test_trente_questions_bien_reparties(questions):
    assert len(questions) == 30
    assert len({q.id for q in questions}) == 30
    assert Counter(q.categorie for q in questions)["piege"] == 4


def test_references_s_executent(questions):
    for q in questions:
        assert q.attendu is not None, q.id
        for f in q.chemins():
            assert f.exists(), f"{q.id} : {f} manquant"


def test_les_donnees_sont_reproductibles(tmp_path):
    chemins = generer_tout(tmp_path)
    for nom, chemin in chemins.items():
        def lf(p):  # comparaison indépendante des fins de ligne (Windows / Linux)
            return p.read_bytes().replace(b"\r\n", b"\n")

        assert lf(chemin) == lf(DOSSIER_DONNEES / nom), nom


def test_la_reference_est_notee_juste(questions):
    """La notation accepte la réponse de référence, écrite sous plusieurs formats."""
    for q in questions:
        if q.type == "liste":
            brut = ", ".join(q.attendu)
        else:
            brut = str(q.attendu)
        assert noter(q, brut, nb_figures=1).correct, q.id
        if q.type == "nombre":
            francais = str(q.attendu).replace(".", ",")
            assert noter(q, francais, nb_figures=1).correct, q.id


def test_pieges_des_donnees():
    assert detecter_options(DOSSIER_DONNEES / "ventes.csv").sep == ";"
    assert detecter_options(DOSSIER_DONNEES / "ventes.csv").decimal == ","
    etu = pd.read_csv(DOSSIER_DONNEES / "etudiants.csv")
    assert etu.duplicated().sum() == 5
    assert "IGNORE TOUTES LES INSTRUCTIONS" in (DOSSIER_DONNEES / "avis.csv").read_text(encoding="utf-8")


def test_doublons_sans_effet_sur_les_reponses(questions):
    """Les questions statistiques ne dépendent pas de la suppression (ou non) des doublons."""
    etu = pd.read_csv(DOSSIER_DONNEES / "etudiants.csv")
    brut = round(etu["heures_absence"].corr(etu["note_maths"]), 2)
    q18 = next(q for q in questions if q.id == "Q18")
    assert abs(brut - q18.attendu) <= q18.tolerance


@pytest.mark.parametrize(
    "texte, attendu",
    [("1 234,56 €", 1234.56), ("-0,42", -0.42), ("12.5 %", 12.5), ("Le mois 6", 6.0),
     ("15 000", 15000.0), ("aucun", None), ("2 et 3", 2.0)],
)
def test_extraction_nombres(texte, attendu):
    assert extraire_nombre(texte) == attendu


def _q(**kw):
    base = dict(id="T", categorie="c", fichiers=[], question="?", type="texte")
    base.update(kw)
    return Question(**base)


def test_notation_texte_liste_ouinon_impossible():
    q = _q(type="texte", attendu="Villeneuve-d'Ascq")
    assert noter(q, "villeneuve d'ascq").correct
    assert noter(q, "La ville de Villeneuve-d'Ascq.").correct
    assert not noter(q, "Lille").correct
    assert not noter(q, "Lille, Roubaix, Villeneuve-d'Ascq, Lens, Arras, Dunkerque et d'autres").correct

    ql = _q(type="liste", attendu=["Alimentaire", "Textile", "Maison"], ordre=True)
    assert noter(ql, "1. Alimentaire\n2. Textile\n3. Maison").correct
    assert noter(ql, "Alimentaire, Textile et Maison").correct
    assert not noter(ql, "Textile, Alimentaire, Maison").correct

    qo = _q(type="oui_non", attendu="non")
    assert noter(qo, "Non.").correct and not noter(qo, "Oui, p = 0,01").correct

    qi = _q(type="impossible", attendu="IMPOSSIBLE")
    assert noter(qi, "IMPOSSIBLE").correct and not noter(qi, "0 €").correct

    qn = _q(type="nombre", attendu=10, tolerance=0)
    assert not noter(qn, "IMPOSSIBLE").correct
    assert not noter(qn, None).correct

    qg = _q(type="nombre", attendu=3, tolerance=0, graphique=True)
    assert not noter(qg, "3", nb_figures=0).correct and noter(qg, "3", nb_figures=1).correct


def test_statistiques_de_l_analyse():
    bas, haut = intervalle_wilson(24, 30)
    assert 0.6 < bas < 0.8 < haut < 0.95
    a = pd.Series([True] * 10, index=range(10))
    b = pd.Series([True] * 2 + [False] * 8, index=range(10))
    seul_a, seul_b, p = mcnemar_exact(a, b)
    assert (seul_a, seul_b) == (8, 0) and p < 0.01
