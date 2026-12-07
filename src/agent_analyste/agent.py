"""La boucle d'agent.

    question + description des fichiers
            │
            ▼
    ┌──► LLM ──── appelle `executer_python(code)` ───► sandbox ───┐
    │                                                             │
    └──────────── sortie / erreur / graphiques ◄──────────────────┘
            │
            └── appelle `reponse_finale(reponse, explication)` ──► fin

Pas de framework : environ 200 lignes à comprendre de bout en bout.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .llm import LLMClient, LLMResponse
from .profiler import decrire_fichiers
from .prompts import (
    MESSAGE_UTILISATEUR,
    OUTIL_REPONSE,
    OUTILS,
    PROMPT_SYSTEME,
    RELANCE_SANS_OUTIL,
)
from .sandbox import ExecutionResult, Sandbox

Evenement = Callable[[str, dict[str, Any]], None]


@dataclass
class ConfigAgent:
    max_executions: int = 8
    max_appels_llm: int = 16
    profil: bool = True  # décrire les fichiers au LLM (ablation : False)
    auto_correction: bool = True  # pouvoir réessayer après une erreur (ablation : False)
    limite_sortie: int = 4000  # caractères de sortie renvoyés au LLM par exécution
    max_relances: int = 2  # relances si le LLM répond sans utiliser d'outil


@dataclass
class Etape:
    numero: int
    code: str
    sortie: str
    erreur: str | None
    figures: list[str]
    duree_s: float
    delai_depasse: bool = False


@dataclass
class ResultatAgent:
    question: str
    reponse: str | None = None
    explication: str = ""
    etapes: list[Etape] = field(default_factory=list)
    statut: str = "en_cours"  # ok | limite_atteinte | sans_reponse | erreur_llm
    message_erreur: str | None = None
    appels_llm: int = 0
    tokens_entree: int = 0
    tokens_sortie: int = 0
    duree_s: float = 0.0
    modele: str = ""

    @property
    def figures(self) -> list[str]:
        return [f for e in self.etapes for f in e.figures]

    @property
    def nb_erreurs(self) -> int:
        return sum(1 for e in self.etapes if e.erreur)

    def to_dict(self, avec_figures: bool = False) -> dict:
        d = asdict(self)
        if not avec_figures:
            for e in d["etapes"]:
                e["nb_figures"] = len(e.pop("figures"))
        return d


def _tronquer(texte: str, limite: int) -> str:
    if len(texte) <= limite:
        return texte
    moitie = limite // 2
    return texte[:moitie] + f"\n[... {len(texte) - limite} caractères omis ...]\n" + texte[-moitie:]


def formater_resultat(numero: int, res: ExecutionResult, limite: int) -> str:
    """Ce que le LLM voit après une exécution."""
    parties = [f"[Exécution n°{numero} — {res.duree_s:.1f} s]"]
    if res.stdout.strip():
        parties.append("Sortie :\n" + _tronquer(res.stdout.rstrip(), limite))
    elif res.ok:
        parties.append(
            "(Aucune sortie. Utilise print() ou mets une expression en dernière ligne pour voir un résultat.)"
        )
    if res.error:
        parties.append("ERREUR :\n" + _tronquer(res.error, limite))
    if res.figures:
        parties.append(f"Graphiques produits : {len(res.figures)} (capturés et joints au rapport).")
    return "\n".join(parties)


def _message_assistant(reponse: LLMResponse) -> dict:
    return {
        "role": "assistant",
        "content": reponse.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments_bruts or json.dumps(tc.arguments)},
            }
            for tc in reponse.tool_calls
        ],
    }


class AgentAnalyste:
    def __init__(self, llm: LLMClient, config: ConfigAgent | None = None):
        self.llm = llm
        self.config = config or ConfigAgent()

    def executer(
        self,
        question: str,
        fichiers: list[Path],
        sandbox: Sandbox,
        sur_evenement: Evenement | None = None,
    ) -> ResultatAgent:
        """Répond à `question` sur `fichiers`. La sandbox doit déjà être démarrée."""
        cfg = self.config
        notifier = sur_evenement or (lambda *_: None)
        resultat = ResultatAgent(question=question, modele=getattr(self.llm, "nom", "?"))
        debut = time.monotonic()

        messages: list[dict] = [
            {"role": "system", "content": PROMPT_SYSTEME.format(max_executions=cfg.max_executions)},
            {
                "role": "user",
                "content": MESSAGE_UTILISATEUR.format(
                    description_fichiers=decrire_fichiers(fichiers, sandbox.dossier_donnees, cfg.profil),
                    question=question,
                ),
            },
        ]
        executions_restantes = cfg.max_executions
        relances = 0

        while resultat.appels_llm < cfg.max_appels_llm:
            outils = OUTILS if executions_restantes > 0 else [OUTIL_REPONSE]
            notifier("appel_llm", {"numero": resultat.appels_llm + 1})
            try:
                rep = self.llm.chat(messages, outils)
            except Exception as exc:  # noqa: BLE001 - réseau, quota, clé invalide...
                resultat.statut, resultat.message_erreur = "erreur_llm", f"{type(exc).__name__}: {exc}"
                break
            resultat.appels_llm += 1
            resultat.tokens_entree += rep.prompt_tokens
            resultat.tokens_sortie += rep.completion_tokens

            if not rep.tool_calls:
                # Le modèle a répondu en texte libre : on le relance (quelques fois au plus).
                if rep.content:
                    notifier("pensee", {"texte": rep.content})
                if relances >= cfg.max_relances:
                    resultat.statut = "sans_reponse"
                    resultat.explication = rep.content or ""
                    break
                relances += 1
                messages.append({"role": "assistant", "content": rep.content or ""})
                messages.append({"role": "user", "content": RELANCE_SANS_OUTIL})
                continue

            messages.append(_message_assistant(rep))
            reponse_finale = None
            for appel in rep.tool_calls:
                if appel.erreur_json:
                    contenu = f"{appel.erreur_json}. Renvoie un appel d'outil avec un JSON valide."
                elif appel.name == "reponse_finale":
                    reponse_finale = appel
                    contenu = "Réponse enregistrée."
                elif appel.name == "executer_python":
                    if executions_restantes <= 0:
                        contenu = "Limite d'exécutions atteinte : appelle maintenant `reponse_finale`."
                    else:
                        contenu = self._executer_code(appel.arguments.get("code", ""), sandbox, resultat, notifier)
                        executions_restantes -= 1
                        derniere = resultat.etapes[-1]
                        if derniere.erreur and not cfg.auto_correction:
                            executions_restantes = 0
                            contenu += (
                                "\n\nL'exécution a échoué et l'auto-correction est désactivée : "
                                "tu ne peux plus exécuter de code. Appelle `reponse_finale`."
                            )
                        elif executions_restantes == 0:
                            contenu += (
                                "\n\nC'était ta dernière exécution autorisée : appelle maintenant "
                                "`reponse_finale` avec ta meilleure réponse."
                            )
                else:
                    contenu = f"Outil inconnu : {appel.name}. Outils disponibles : executer_python, reponse_finale."
                messages.append({"role": "tool", "tool_call_id": appel.id, "content": contenu})

            if reponse_finale is not None:
                resultat.reponse = str(reponse_finale.arguments.get("reponse", "")).strip()
                resultat.explication = str(reponse_finale.arguments.get("explication", "")).strip()
                resultat.statut = "ok"
                notifier("reponse", {"reponse": resultat.reponse, "explication": resultat.explication})
                break
        else:
            resultat.statut = "limite_atteinte"

        resultat.duree_s = time.monotonic() - debut
        return resultat

    def _executer_code(
        self, code: str, sandbox: Sandbox, resultat: ResultatAgent, notifier: Evenement
    ) -> str:
        numero = len(resultat.etapes) + 1
        notifier("code", {"numero": numero, "code": code})
        res = sandbox.execute(code)
        etape = Etape(numero, code, res.stdout, res.error, res.figures, res.duree_s, res.delai_depasse)
        resultat.etapes.append(etape)
        notifier("execution", {"etape": etape})
        return formater_resultat(numero, res, self.config.limite_sortie)
