"""Génération d'un rapport HTML autonome (graphiques intégrés) à partir d'un résultat."""

from __future__ import annotations

import html
from datetime import datetime

from .agent import ResultatAgent

STYLE = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:900px;margin:2rem auto;
padding:0 1rem;color:#1f2328;line-height:1.55}
h1{font-size:1.5rem;margin-bottom:.2rem} .meta{color:#656d76;font-size:.9rem}
.reponse{background:#eef6ee;border-left:4px solid #2e7d32;padding:1rem 1.2rem;border-radius:6px;margin:1.2rem 0}
.reponse strong{font-size:1.3rem} .echec{background:#fdecea;border-left-color:#c62828}
pre{background:#f6f8fa;padding:.8rem;border-radius:6px;overflow-x:auto;font-size:.85rem}
.erreur{background:#fff4f4;color:#a00} details{margin:.6rem 0} summary{cursor:pointer;font-weight:600}
img{max-width:100%;border:1px solid #d0d7de;border-radius:6px;margin:.5rem 0}
"""


def generer_html(res: ResultatAgent) -> str:
    e = html.escape
    classe = "reponse" if res.statut == "ok" else "reponse echec"
    reponse = e(res.reponse) if res.reponse else f"Pas de réponse ({e(res.statut)})"
    parties = [
        "<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'>",
        f"<title>Analyse — {e(res.question[:60])}</title><style>{STYLE}</style></head><body>",
        f"<h1>{e(res.question)}</h1>",
        f"<p class='meta'>Généré le {datetime.now():%d/%m/%Y à %H:%M} · modèle {e(res.modele)} · "
        f"{len(res.etapes)} exécution(s) · {res.duree_s:.1f} s</p>",
        f"<div class='{classe}'><strong>{reponse}</strong><p>{e(res.explication)}</p></div>",
    ]
    if res.message_erreur:
        parties.append(f"<pre class='erreur'>{e(res.message_erreur)}</pre>")
    for fig in res.figures:
        parties.append(f'<img alt="Graphique produit par l\'agent" src="data:image/png;base64,{fig}">')
    if res.etapes:
        parties.append("<h2>Démarche (code exécuté)</h2>")
    for etape in res.etapes:
        statut = "❌ erreur" if etape.erreur else "✅"
        parties.append(f"<details><summary>Étape {etape.numero} {statut} — {etape.duree_s:.1f} s</summary>")
        parties.append(f"<pre>{e(etape.code)}</pre>")
        if etape.sortie.strip():
            parties.append(f"<pre>{e(etape.sortie)}</pre>")
        if etape.erreur:
            parties.append(f"<pre class='erreur'>{e(etape.erreur)}</pre>")
        parties.append("</details>")
    parties.append("</body></html>")
    return "\n".join(parties)
