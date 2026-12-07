"""« Oracle » : un faux LLM parfait, qui exécute le code de référence de chaque question.

Il ne sert pas à évaluer une IA, mais à vérifier que TOUTE la chaîne fonctionne (sandbox,
chemins des fichiers, boucle d'agent, notation, analyse) sans clé API ni réseau :
`agent-analyste eval --fournisseur oracle` doit obtenir 30/30.
"""

from __future__ import annotations

import re

from ..llm import LLMResponse, appel_outil
from .questions import Question

RE_SORTIE = re.compile(r"Sortie :\n(.*)", re.DOTALL)


class OracleLLM:
    nom = "oracle/references"

    def __init__(self, question: Question, dossier_sandbox: str):
        self.question = question
        self.dossier = dossier_sandbox
        self.tour = 0

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.tour += 1
        q = self.question
        if q.type == "impossible":
            return appel_outil("reponse_finale", reponse="IMPOSSIBLE", explication="Donnée absente.")
        if self.tour == 1:
            code = (
                "from scipy import stats\n"
                f"DATA = Path({self.dossier!r})\n"
                f"{q.reference}\n"
            )
            if q.graphique:
                code += "plt.figure(); plt.plot([0, 1], [0, 1]); plt.title('Graphique')\n"
            code += "print(', '.join(map(str, reponse)) if isinstance(reponse, list) else reponse)"
            return appel_outil("executer_python", code=code)
        dernier = messages[-1]["content"]
        trouve = RE_SORTIE.search(dernier)
        valeur = trouve.group(1).strip().splitlines()[0] if trouve else "?"
        return appel_outil("reponse_finale", reponse=valeur, explication="Calcul de référence.")
