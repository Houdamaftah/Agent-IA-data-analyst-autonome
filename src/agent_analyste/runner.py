"""Exécuteur Python persistant (le « noyau » de la sandbox).

Ce script est autonome (aucun import du paquet) : il tourne soit dans un sous-processus,
soit dans un conteneur Docker. Il lit des requêtes JSON (une par ligne) sur l'entrée
standard, exécute le code dans un espace de noms PERSISTANT (comme un notebook) et renvoie
le résultat en JSON sur un canal dédié.

Requête  : {"code": "..."}
Réponse  : {"stdout": "...", "error": "..." | null, "figures": ["<png base64>", ...]}
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import linecache
import os
import sys
import traceback

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mpl"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # pas d'écran : les figures sont rendues en mémoire
import matplotlib.pyplot as plt  # noqa: E402

LIMITE_SORTIE = 20_000  # caractères renvoyés au maximum (l'agent tronque encore derrière)
NOM_FICHIER_CODE = "<code>"


def _executer(code: str, espace: dict) -> None:
    """Exécute `code` ; si la dernière instruction est une expression, affiche sa valeur
    (comme une cellule Jupyter)."""
    arbre = ast.parse(code, filename=NOM_FICHIER_CODE, mode="exec")
    derniere_expr = None
    if arbre.body and isinstance(arbre.body[-1], ast.Expr):
        derniere_expr = ast.Expression(arbre.body.pop().value)

    exec(compile(arbre, NOM_FICHIER_CODE, "exec"), espace)
    if derniere_expr is not None:
        valeur = eval(compile(derniere_expr, NOM_FICHIER_CODE, "eval"), espace)
        if valeur is not None:
            # Scalaires numpy affichés simplement (6 plutôt que np.int64(6)).
            print(valeur if type(valeur).__module__ == "numpy" and getattr(valeur, "ndim", 1) == 0 else repr(valeur))


def _formater_erreur(exc: BaseException) -> str:
    """Traceback limité au code de l'agent (on masque les cadres internes du runner)."""
    tb = exc.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != NOM_FICHIER_CODE:
        tb = tb.tb_next
    lignes = traceback.format_exception(type(exc), exc, tb if tb is not None else exc.__traceback__)
    return "".join(lignes).strip()


def _capturer_figures() -> list[str]:
    images = []
    for num in plt.get_fignums():
        fig = plt.figure(num)
        tampon = io.BytesIO()
        fig.savefig(tampon, format="png", dpi=100, bbox_inches="tight")
        images.append(base64.b64encode(tampon.getvalue()).decode("ascii"))
    plt.close("all")
    return images


def main() -> None:
    # Canal de protocole = copie du vrai stdout. Le descripteur 1 est ensuite redirigé vers
    # /dev/null : un os.system("echo ...") lancé par l'agent ne peut pas corrompre le protocole.
    canal = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    sys.stdin.reconfigure(encoding="utf-8")

    espace: dict = {"__name__": "__main__"}
    exec(
        "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
        "from pathlib import Path",
        espace,
    )

    for ligne in sys.stdin:
        ligne = ligne.strip()
        if not ligne:
            continue
        code = json.loads(ligne).get("code", "")
        linecache.cache[NOM_FICHIER_CODE] = (len(code), None, code.splitlines(True), NOM_FICHIER_CODE)

        sortie = io.StringIO()
        erreur = None
        with contextlib.redirect_stdout(sortie), contextlib.redirect_stderr(sortie):
            try:
                _executer(code, espace)
            except BaseException as exc:  # noqa: BLE001 - y compris SystemExit / KeyboardInterrupt
                erreur = _formater_erreur(exc)

        texte = sortie.getvalue()
        if len(texte) > LIMITE_SORTIE:
            texte = texte[:LIMITE_SORTIE] + "\n[... sortie tronquée ...]"
        try:
            figures = _capturer_figures()
        except Exception as exc:  # noqa: BLE001
            figures = []
            erreur = (erreur or "") + f"\nImpossible de rendre la figure : {exc}"

        canal.write(json.dumps({"stdout": texte, "error": erreur, "figures": figures}) + "\n")
        canal.flush()


if __name__ == "__main__":
    main()
