"""Interface en ligne de commande.

    agent-analyste demander ventes.csv -q "Quel rayon rapporte le plus ?" --rapport rapport.html
    agent-analyste eval --nom base
    agent-analyste eval --nom sans_autocorrection --sans-autocorrection
    agent-analyste analyse
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import AgentAnalyste, ConfigAgent
from .sandbox import DockerSandbox, creer_sandbox


def _verifier_sandbox(type_: str) -> None:
    if type_ == "docker" and not DockerSandbox.disponible():
        sys.exit(
            "Sandbox Docker indisponible : lance Docker puis construis l'image avec\n"
            "  docker build -f docker/Dockerfile.sandbox -t agent-analyste-sandbox ."
        )
    if type_ == "local":
        print("⚠️  Sandbox locale : le code généré s'exécute SANS isolation. Utilise --sandbox docker "
              "dès que possible.", file=sys.stderr)


def _config_agent(args) -> ConfigAgent:
    return ConfigAgent(
        max_executions=args.max_executions,
        profil=not getattr(args, "sans_profil", False),
        auto_correction=not getattr(args, "sans_autocorrection", False),
    )


def cmd_demander(args) -> None:
    from .llm import creer_client
    from .rapport import generer_html

    fichiers = [Path(f) for f in args.fichiers]
    for f in fichiers:
        if not f.exists():
            sys.exit(f"Fichier introuvable : {f}")
    _verifier_sandbox(args.sandbox)
    llm = creer_client(args.fournisseur, args.modele)

    def afficher(type_: str, data: dict) -> None:
        if type_ == "code":
            print(f"\n── Code (étape {data['numero']}) " + "─" * 40 + f"\n{data['code']}")
        elif type_ == "execution":
            e = data["etape"]
            if e.sortie.strip():
                print("── Sortie\n" + e.sortie[:1500])
            if e.erreur:
                print("── ERREUR\n" + e.erreur[-1500:])
            if e.figures:
                print(f"── {len(e.figures)} graphique(s) capturé(s)")

    with creer_sandbox(args.sandbox, fichiers) as sb:
        res = AgentAnalyste(llm, _config_agent(args)).executer(args.question, fichiers, sb, afficher)

    print("\n" + "═" * 60)
    if res.statut == "ok":
        print(f"RÉPONSE : {res.reponse}\n\n{res.explication}")
    else:
        print(f"Pas de réponse (statut : {res.statut}). {res.message_erreur or ''}")
    print(f"\n[{res.modele} · {len(res.etapes)} exécution(s) · {res.nb_erreurs} erreur(s) corrigée(s) "
          f"ou non · {res.duree_s:.1f} s · {res.tokens_entree + res.tokens_sortie} tokens]")
    if args.rapport:
        Path(args.rapport).write_text(generer_html(res), encoding="utf-8")
        print(f"Rapport : {args.rapport}")


def cmd_eval(args) -> None:
    from .evaluation.banc import ConfigBanc, executer_banc
    from .evaluation.questions import charger_questions

    ids = [x.strip() for x in args.questions.split(",")] if args.questions else None
    questions = charger_questions(ids=ids)
    _verifier_sandbox(args.sandbox)

    if args.fournisseur == "oracle":
        from .evaluation.oracle import OracleLLM

        def fabrique(q, sb):
            return OracleLLM(q, sb.dossier_donnees)
    else:
        from .llm import creer_client

        client = creer_client(args.fournisseur, args.modele)

        def fabrique(q, sb):
            return client

    nom = args.nom or (args.fournisseur or "base")
    lignes = executer_banc(
        questions,
        fabrique,
        _config_agent(args),
        ConfigBanc(nom=nom, sandbox=args.sandbox, repetitions=args.repetitions, pause_s=args.pause),
        dossier_resultats=Path(args.resultats),
    )
    if lignes:
        reussite = sum(r["correct"] for r in lignes) / len(lignes)
        print(f"\nTaux de réussite sur ce run : {reussite:.0%} ({len(lignes)} réponses)")
    print(f"Résultats ajoutés à {args.resultats}/{nom}.jsonl — lance `agent-analyste analyse`.")


def cmd_analyse(args) -> None:
    from .evaluation.analyse import analyser

    sortie = analyser(Path(args.resultats), args.reference)
    print(f"Rapport d'évaluation : {sortie}")


def cmd_donnees(args) -> None:
    from .evaluation.donnees import generer_tout

    for nom, chemin in generer_tout().items():
        print(f"{nom:15s} -> {chemin}")


def construire_parseur() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent-analyste", description="Agent IA autonome d'analyse de données.")
    sous = p.add_subparsers(dest="commande", required=True)

    def options_llm(sp):
        sp.add_argument("--fournisseur", help="mistral | openai | groq | ollama (défaut : LLM_PROVIDER ou mistral)")
        sp.add_argument("--modele", help="Nom du modèle (défaut : LLM_MODEL ou celui du fournisseur)")
        sp.add_argument("--sandbox", choices=["local", "docker"], default="local")
        sp.add_argument("--max-executions", type=int, default=8)

    d = sous.add_parser("demander", help="Poser une question sur un ou plusieurs fichiers")
    d.add_argument("fichiers", nargs="+")
    d.add_argument("-q", "--question", required=True)
    d.add_argument("--rapport", help="Chemin d'un rapport HTML à générer")
    options_llm(d)
    d.set_defaults(func=cmd_demander)

    e = sous.add_parser("eval", help="Lancer le benchmark")
    options_llm(e)
    e.add_argument("--nom", help="Nom de la configuration (= nom du fichier de résultats)")
    e.add_argument("--questions", help="Sous-ensemble, ex. Q01,Q05,Q18")
    e.add_argument("--repetitions", type=int, default=1)
    e.add_argument("--sans-profil", action="store_true", help="Ablation : ne pas décrire les fichiers")
    e.add_argument("--sans-autocorrection", action="store_true", help="Ablation : pas de nouvel essai après une erreur")
    e.add_argument("--pause", type=float, default=0.0, help="Pause (s) entre questions")
    e.add_argument("--resultats", default="resultats")
    e.set_defaults(func=cmd_eval)

    a = sous.add_parser("analyse", help="Analyser les résultats et produire RESULTATS.md")
    a.add_argument("--resultats", default="resultats")
    a.add_argument("--reference", help="Configuration de référence pour les tests de McNemar")
    a.set_defaults(func=cmd_analyse)

    g = sous.add_parser("donnees", help="Régénérer les jeux de données du benchmark")
    g.set_defaults(func=cmd_donnees)
    return p


def main(argv: list[str] | None = None) -> None:
    for flux in (sys.stdout, sys.stderr):  # consoles Windows : ne jamais planter sur un emoji
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(errors="replace")
    load_dotenv()
    args = construire_parseur().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
