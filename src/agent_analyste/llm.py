"""Accès aux LLM.

Tous les fournisseurs utilisés ici exposent une API compatible OpenAI (Mistral, OpenAI,
Groq, Ollama en local...). Un seul client suffit donc : on change juste l'URL, la clé et
le nom du modèle. L'agent ne dépend que de l'interface `LLMClient`, ce qui permet aussi
de le tester avec un faux LLM scripté (`ScriptedLLM`), sans réseau ni clé.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

# Fournisseurs préconfigurés. Le modèle peut toujours être changé avec --model ou LLM_MODEL.
FOURNISSEURS: dict[str, dict] = {
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "modele": "mistral-small-latest",
        "variable_cle": "MISTRAL_API_KEY",
    },
    "openai": {
        "base_url": None,
        "modele": None,  # à préciser avec LLM_MODEL (ex. le dernier modèle « mini »)
        "variable_cle": "OPENAI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "modele": None,
        "variable_cle": "GROQ_API_KEY",
    },
    "ollama": {  # modèle local, gratuit : `ollama pull qwen3:8b`
        "base_url": "http://localhost:11434/v1",
        "modele": "qwen3:8b",
        "variable_cle": None,
    },
}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    arguments_bruts: str = ""
    erreur_json: str | None = None  # renseigné si le modèle a produit un JSON invalide


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    nom: str

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


@dataclass
class ParametresLLM:
    fournisseur: str
    modele: str
    base_url: str | None
    cle_api: str | None
    temperature: float = 0.0

    @classmethod
    def depuis_env(cls, fournisseur: str | None = None, modele: str | None = None) -> ParametresLLM:
        fournisseur = (fournisseur or os.getenv("LLM_PROVIDER") or "mistral").lower()
        if fournisseur not in FOURNISSEURS:
            raise ValueError(f"Fournisseur inconnu : {fournisseur}. Choix : {', '.join(FOURNISSEURS)}")
        preset = FOURNISSEURS[fournisseur]
        modele = modele or os.getenv("LLM_MODEL") or preset["modele"]
        if not modele:
            raise ValueError(f"Précise le modèle pour « {fournisseur} » (option --model ou LLM_MODEL).")
        cle = os.getenv("LLM_API_KEY") or (os.getenv(preset["variable_cle"]) if preset["variable_cle"] else None)
        if preset["variable_cle"] and not cle:
            raise ValueError(
                f"Clé API manquante : définis {preset['variable_cle']} (ou LLM_API_KEY) dans le fichier .env"
            )
        return cls(
            fournisseur=fournisseur,
            modele=modele,
            base_url=os.getenv("LLM_BASE_URL") or preset["base_url"],
            cle_api=cle,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        )


def _analyser_arguments(brut: str | None) -> tuple[dict, str | None]:
    try:
        valeur = json.loads(brut or "{}")
        return (valeur if isinstance(valeur, dict) else {}), None
    except json.JSONDecodeError as exc:
        return {}, f"Arguments JSON invalides : {exc}"


class OpenAICompatibleClient:
    """Client unique pour toutes les API compatibles OpenAI."""

    def __init__(self, parametres: ParametresLLM):
        from openai import OpenAI  # import tardif : les tests n'en ont pas besoin

        self.parametres = parametres
        self.nom = f"{parametres.fournisseur}/{parametres.modele}"
        self._client = OpenAI(
            api_key=parametres.cle_api or "pas-de-cle",
            base_url=parametres.base_url,
            timeout=180,
            max_retries=4,  # réessais automatiques (limites de débit, erreurs 5xx)
        )

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        reponse = self._client.chat.completions.create(
            model=self.parametres.modele,
            messages=messages,
            tools=tools,
            temperature=self.parametres.temperature,
        )
        message = reponse.choices[0].message
        appels = []
        for tc in message.tool_calls or []:
            args, erreur = _analyser_arguments(tc.function.arguments)
            appels.append(ToolCall(tc.id, tc.function.name, args, tc.function.arguments or "", erreur))
        usage = reponse.usage
        return LLMResponse(
            content=message.content,
            tool_calls=appels,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


class ScriptedLLM:
    """Faux LLM pour les tests : rejoue une liste de réponses.

    Chaque élément est soit une `LLMResponse`, soit une fonction `messages -> LLMResponse`
    (utile pour réagir au résultat d'une exécution précédente).
    """

    def __init__(self, script: list[LLMResponse | Callable[[list[dict]], LLMResponse]], nom: str = "script"):
        self.script = list(script)
        self.nom = nom
        self.appels: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.appels.append([dict(m) for m in messages])
        if not self.script:
            raise RuntimeError("ScriptedLLM : plus de réponses dans le script.")
        etape = self.script.pop(0)
        return etape(messages) if callable(etape) else etape


def appel_outil(nom: str, ident: str = "appel", **arguments) -> LLMResponse:
    """Raccourci pour construire une réponse contenant un appel d'outil (tests, oracle)."""
    brut = json.dumps(arguments, ensure_ascii=False)
    return LLMResponse(tool_calls=[ToolCall(ident, nom, arguments, brut)])


def creer_client(fournisseur: str | None = None, modele: str | None = None) -> LLMClient:
    return OpenAICompatibleClient(ParametresLLM.depuis_env(fournisseur, modele))
