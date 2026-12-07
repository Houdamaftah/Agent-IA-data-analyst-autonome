"""Chargement des questions du benchmark et calcul des réponses de référence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

RACINE = Path(__file__).resolve().parents[3]
FICHIER_QUESTIONS = RACINE / "benchmark" / "questions.yaml"
DOSSIER_DONNEES = RACINE / "benchmark" / "donnees"
TYPES = {"nombre", "texte", "liste", "oui_non", "impossible"}


@dataclass
class Question:
    id: str
    categorie: str
    fichiers: list[str]
    question: str
    type: str
    reference: str | None = None
    tolerance: float = 0.0
    ordre: bool = False
    graphique: bool = False
    attendu: object = field(default=None, repr=False)

    def chemins(self, dossier: Path = DOSSIER_DONNEES) -> list[Path]:
        return [dossier / f for f in self.fichiers]


def executer_reference(code: str, dossier: Path = DOSSIER_DONNEES):
    """Exécute le code de référence et renvoie la variable `reponse`, en types Python simples."""
    espace = {"DATA": Path(dossier), "pd": pd, "np": np, "stats": stats}
    exec(code, espace)
    reponse = espace["reponse"]
    if isinstance(reponse, np.generic):
        reponse = reponse.item()
    if isinstance(reponse, (pd.Index, np.ndarray)):
        reponse = list(reponse)
    return reponse


def charger_questions(
    fichier: Path = FICHIER_QUESTIONS, dossier: Path = DOSSIER_DONNEES, ids: list[str] | None = None
) -> list[Question]:
    brutes = yaml.safe_load(Path(fichier).read_text(encoding="utf-8"))
    questions = []
    for b in brutes:
        q = Question(**b)
        if q.type not in TYPES:
            raise ValueError(f"{q.id} : type inconnu {q.type!r}")
        if ids and q.id not in ids:
            continue
        q.attendu = "IMPOSSIBLE" if q.type == "impossible" else executer_reference(q.reference or "", dossier)
        questions.append(q)
    return questions
