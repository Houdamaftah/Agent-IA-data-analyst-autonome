"""Exécution du benchmark : l'agent répond à chaque question, on note, on enregistre.

Les résultats sont ajoutés au fil de l'eau dans `resultats/<nom>.jsonl` (une ligne par
question et par répétition). Si le run est interrompu, relancer la même commande reprend là
où il s'était arrêté.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..agent import AgentAnalyste, ConfigAgent
from ..llm import LLMClient
from ..sandbox import Sandbox, creer_sandbox
from .notation import noter
from .questions import DOSSIER_DONNEES, Question

FabriqueLLM = Callable[[Question, Sandbox], LLMClient]


@dataclass
class ConfigBanc:
    nom: str = "base"
    sandbox: str = "local"
    repetitions: int = 1
    delai_s: float = 60.0
    pause_s: float = 0.0  # pause entre questions (offres gratuites limitées en débit)


def executer_banc(
    questions: list[Question],
    fabrique_llm: FabriqueLLM,
    config_agent: ConfigAgent,
    config: ConfigBanc,
    dossier_resultats: Path = Path("resultats"),
    dossier_donnees: Path = DOSSIER_DONNEES,
    afficher: Callable[[str], None] = print,
) -> list[dict]:
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    fichier = dossier_resultats / f"{config.nom}.jsonl"
    deja_faits = set()
    if fichier.exists():
        for ligne in fichier.read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                r = json.loads(ligne)
                deja_faits.add((r["id"], r["repetition"]))

    lignes = []
    total = len(questions) * config.repetitions
    i = 0
    for rep in range(1, config.repetitions + 1):
        for q in questions:
            i += 1
            if (q.id, rep) in deja_faits:
                afficher(f"[{i}/{total}] {q.id} déjà fait, ignoré")
                continue
            with creer_sandbox(config.sandbox, q.chemins(dossier_donnees), config.delai_s) as sb:
                llm = fabrique_llm(q, sb)
                res = AgentAnalyste(llm, config_agent).executer(q.question, q.chemins(dossier_donnees), sb)
            note = noter(q, res.reponse, len(res.figures))
            erreurs = res.nb_erreurs
            ligne = {
                "config": config.nom,
                "modele": res.modele,
                "profil": config_agent.profil,
                "auto_correction": config_agent.auto_correction,
                "id": q.id,
                "categorie": q.categorie,
                "repetition": rep,
                "question": q.question,
                "attendu": q.attendu,
                "reponse": res.reponse,
                "correct": note.correct,
                "detail": note.detail,
                "statut": res.statut,
                "message_erreur": res.message_erreur,
                "nb_executions": len(res.etapes),
                "nb_erreurs_execution": erreurs,
                "auto_corrige": bool(erreurs and note.correct),
                "nb_figures": len(res.figures),
                "appels_llm": res.appels_llm,
                "tokens_entree": res.tokens_entree,
                "tokens_sortie": res.tokens_sortie,
                "duree_s": round(res.duree_s, 2),
                "explication": res.explication,
                "etapes": [
                    {"code": e.code, "sortie": e.sortie[:2000], "erreur": e.erreur} for e in res.etapes
                ],
            }
            with fichier.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ligne, ensure_ascii=False, default=str) + "\n")
            lignes.append(ligne)
            symbole = "✅" if note.correct else "❌"
            afficher(f"[{i}/{total}] {q.id} {symbole} {note.detail} ({res.duree_s:.1f} s, {len(res.etapes)} exéc.)")
            if config.pause_s:
                time.sleep(config.pause_s)
    return lignes
