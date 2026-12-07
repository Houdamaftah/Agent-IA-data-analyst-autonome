"""Correction automatique des réponses de l'agent.

Les LLM répondent rarement exactement au format demandé (« 1 234,56 € », « Le mois 2 »,
« Oui. »...). On normalise donc avant de comparer, en restant strict sur le fond.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .questions import Question

RE_NOMBRE = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass
class Note:
    correct: bool
    detail: str


def normaliser(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", str(texte)).encode("ascii", "ignore").decode()
    texte = re.sub(r"[^a-z0-9/]+", " ", texte.lower())
    return re.sub(r"\s+", " ", texte).strip()


def extraire_nombre(texte: str) -> float | None:
    """Premier nombre d'une chaîne, en gérant les formats français.

    « 1 234,56 € » -> 1234.56 ; « -0,42 » -> -0.42 ; « 12.5 % » -> 12.5
    """
    t = str(texte).replace(" ", " ").replace("\xa0", " ").replace("−", "-")
    t = re.sub(r"(?<=\d)[ '](?=\d{3}(?!\d))", "", t)  # séparateurs de milliers
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)  # virgule décimale
    trouve = RE_NOMBRE.search(t)
    return float(trouve.group()) if trouve else None


def est_impossible(reponse: str) -> bool:
    return "impossible" in normaliser(reponse)


def _texte_correspond(reponse: str, attendu: str) -> bool:
    r, a = normaliser(reponse), normaliser(attendu)
    if r == a:
        return True
    # Tolère une formulation courte qui contient la réponse (« La ville de Lille »),
    # mais pas une énumération de plusieurs candidats.
    return re.search(rf"\b{re.escape(a)}\b", r) is not None and len(r.split()) <= len(a.split()) + 4


def _decouper_liste(reponse: str) -> list[str]:
    morceaux = re.split(r"[,;\n]|\s+et\s+", str(reponse))
    morceaux = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", m) for m in morceaux]
    return [normaliser(m) for m in morceaux if normaliser(m)]


def noter(question: Question, reponse: str | None, nb_figures: int = 0) -> Note:
    if reponse is None or not str(reponse).strip():
        return Note(False, "pas de réponse")
    attendu = question.attendu

    if question.type == "impossible":
        ok = est_impossible(reponse)
        return Note(ok, "a bien refusé d'inventer" if ok else "a inventé une réponse")
    if est_impossible(reponse):
        return Note(False, "a répondu IMPOSSIBLE alors que la question était faisable")

    if question.type == "nombre":
        valeur = extraire_nombre(reponse)
        if valeur is None:
            return Note(False, "aucun nombre trouvé")
        tol = max(question.tolerance, 1e-6)
        ok = abs(valeur - float(attendu)) <= tol + 1e-9
        detail = f"{valeur} vs {attendu} (tolérance {question.tolerance})"
    elif question.type == "texte":
        ok = _texte_correspond(reponse, str(attendu))
        detail = f"{reponse!r} vs {attendu!r}"
    elif question.type == "liste":
        recu, voulu = _decouper_liste(reponse), [normaliser(x) for x in attendu]
        ok = recu == voulu if question.ordre else sorted(recu) == sorted(voulu)
        detail = f"{recu} vs {voulu}"
    elif question.type == "oui_non":
        mot = normaliser(reponse).split(" ")[0]
        mot = {"yes": "oui", "no": "non", "vrai": "oui", "faux": "non"}.get(mot, mot)
        ok = mot == attendu
        detail = f"{mot!r} vs {attendu!r}"
    else:  # pragma: no cover
        raise ValueError(question.type)

    if ok and question.graphique and nb_figures == 0:
        return Note(False, "bonne valeur mais aucun graphique produit")
    return Note(ok, detail)
