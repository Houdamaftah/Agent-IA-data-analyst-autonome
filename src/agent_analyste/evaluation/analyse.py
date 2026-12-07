"""Analyse statistique des résultats du benchmark.

Lit tous les `resultats/*.jsonl` et produit `resultats/RESULTATS.md` + des graphiques :
- taux de réussite par configuration avec intervalle de confiance de Wilson à 95 % ;
- réussite par catégorie de question ;
- test de McNemar (exact) pour comparer deux configurations sur les MÊMES questions :
  c'est le bon test pour des données appariées (un simple écart de pourcentages ne dit pas
  si la différence est due au hasard).
"""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

COULEURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # ordre fixe
ENCRE, ENCRE_SECONDAIRE, GRILLE = "#1f2328", "#656d76", "#e6e6e6"
ORDRE_CATEGORIES = [
    "simple", "filtrage_agregation", "jointure", "statistique", "graphique", "piege", "securite",
]


def intervalle_wilson(succes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = succes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    marge = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - marge), min(1.0, centre + marge))


def mcnemar_exact(a: pd.Series, b: pd.Series) -> tuple[int, int, float]:
    """a, b : succès (booléens) des deux configurations, indexés par question.
    Renvoie (nb gagnées seulement par a, nb gagnées seulement par b, p-value bilatérale)."""
    commun = a.index.intersection(b.index)
    a, b = a.loc[commun].astype(bool), b.loc[commun].astype(bool)
    seul_a, seul_b = int((a & ~b).sum()), int((~a & b).sum())
    if seul_a + seul_b == 0:
        return seul_a, seul_b, 1.0
    return seul_a, seul_b, float(stats.binomtest(seul_a, seul_a + seul_b, 0.5).pvalue)


def charger(dossier: Path) -> pd.DataFrame:
    lignes = []
    for f in sorted(dossier.glob("*.jsonl")):
        lignes += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lignes:
        raise FileNotFoundError(f"Aucun résultat dans {dossier}/ : lance d'abord `agent-analyste eval`.")
    return pd.DataFrame(lignes)


def tableau_global(df: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for config, g in df.groupby("config", sort=False):
        n, ok = len(g), int(g["correct"].sum())
        bas, haut = intervalle_wilson(ok, n)
        avec_erreur = g[g["nb_erreurs_execution"] > 0]
        lignes.append(
            {
                "Configuration": config,
                "Modèle": g["modele"].iloc[0],
                "Réussite": ok / n,
                "IC 95 %": f"[{bas:.0%} ; {haut:.0%}]",
                "n": n,
                "Exécutions / question": g["nb_executions"].mean(),
                "Auto-correction réussie": (avec_erreur["correct"].mean() if len(avec_erreur) else np.nan),
                "Pièges évités": g.loc[g["categorie"] == "piege", "correct"].mean(),
                "Durée moyenne (s)": g["duree_s"].mean(),
                "Tokens / question": (g["tokens_entree"] + g["tokens_sortie"]).mean(),
                "_bas": bas,
                "_haut": haut,
            }
        )
    return pd.DataFrame(lignes)


def _style_axes(ax) -> None:
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.spines["bottom"].set_color(GRILLE)
    ax.tick_params(colors=ENCRE_SECONDAIRE, length=0)
    ax.yaxis.grid(True, color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)


def graphique_global(tab: pd.DataFrame, chemin: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(tab) + 2), 4.2))
    x = np.arange(len(tab))
    err = np.array([tab["Réussite"] - tab["_bas"], tab["_haut"] - tab["Réussite"]])
    ax.bar(x, tab["Réussite"], width=0.5, color=COULEURS[0], edgecolor="white", linewidth=2)
    ax.errorbar(x, tab["Réussite"], yerr=err, fmt="none", ecolor=ENCRE_SECONDAIRE, capsize=4, linewidth=1.2)
    for xi, r in zip(x, tab["Réussite"], strict=True):  # étiquette dans la barre, pour ne pas chevaucher l'IC
        dedans = r > 0.15
        ax.text(xi - 0.12, r - 0.03 if dedans else r + 0.02, f"{r:.0%}", ha="center",
                va="top" if dedans else "bottom", color="white" if dedans else ENCRE, fontsize=10, fontweight="bold")
    ax.set_xticks(x, tab["Configuration"], color=ENCRE)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Taux de réussite par configuration (barres : IC 95 % de Wilson)", color=ENCRE, loc="left")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def graphique_categories(par_cat: pd.DataFrame, chemin: Path) -> None:
    configs = list(par_cat.columns)[: len(COULEURS)]
    cats = list(par_cat.index)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    largeur = 0.8 / len(configs)
    x = np.arange(len(cats))
    for i, c in enumerate(configs):
        ax.bar(x + (i - (len(configs) - 1) / 2) * largeur, par_cat[c], width=largeur,
               color=COULEURS[i], label=c, edgecolor="white", linewidth=2)
    ax.set_xticks(x, [c.replace("_", "\n") for c in cats], color=ENCRE)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Taux de réussite par catégorie de question", color=ENCRE, loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1), labelcolor=ENCRE)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def _fmt(v, pct=False) -> str:
    if isinstance(v, float) and np.isnan(v):
        return "—"
    if pct:
        return f"{v:.0%}"
    return f"{v:,.1f}".replace(",", " ") if isinstance(v, float) else str(v)


def analyser(dossier: Path = Path("resultats"), reference: str | None = None) -> Path:
    df = charger(dossier)
    tab = tableau_global(df)
    configs = list(tab["Configuration"])
    reference = reference if reference in configs else configs[0]

    par_cat = df.pivot_table(index="categorie", columns="config", values="correct", aggfunc="mean")
    par_cat = par_cat.reindex([c for c in ORDRE_CATEGORIES if c in par_cat.index])[configs]

    figs = dossier / "figures"
    figs.mkdir(exist_ok=True)
    graphique_global(tab, figs / "reussite_globale.png")
    graphique_categories(par_cat, figs / "reussite_par_categorie.png")

    md = ["# Résultats du benchmark", "", f"{df['id'].nunique()} questions, {len(configs)} configuration(s).", ""]
    visibles = tab.drop(columns=["_bas", "_haut"])
    md += ["## Vue d'ensemble", "", "| " + " | ".join(visibles.columns) + " |", "|" + "---|" * len(visibles.columns)]
    for _, r in visibles.iterrows():
        cellules = []
        for col, v in r.items():
            pct = col in ("Réussite", "Auto-correction réussie", "Pièges évités")
            cellules.append(_fmt(v, pct) if col not in ("Configuration", "Modèle", "IC 95 %", "n") else str(v))
        md.append("| " + " | ".join(cellules) + " |")
    md += ["", "![Réussite globale](figures/reussite_globale.png)", ""]

    md += ["## Par catégorie", "", "| Catégorie | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]
    for cat, r in par_cat.iterrows():
        md.append(f"| {cat} | " + " | ".join(_fmt(v, True) for v in r) + " |")
    md += ["", "![Réussite par catégorie](figures/reussite_par_categorie.png)", ""]

    if len(configs) > 1:
        md += [f"## Comparaisons appariées (McNemar exact, référence : `{reference}`)", "",
               "| Configuration | Questions réussies seulement par la référence | seulement par l'autre | p-value |",
               "|---|---|---|---|"]
        ref = df[df["config"] == reference].groupby("id")["correct"].mean() >= 0.5
        for c in configs:
            if c == reference:
                continue
            autre = df[df["config"] == c].groupby("id")["correct"].mean() >= 0.5
            a, b, p = mcnemar_exact(ref, autre)
            md.append(f"| {c} | {a} | {b} | {p:.3f} |")
        md += ["", "_Lecture : p < 0,05 → la différence entre les deux configurations est "
               "statistiquement significative ; sinon, elle peut être due au hasard._", ""]

    echecs = df[~df["correct"].astype(bool)]
    if len(echecs):
        md += ["## Échecs (à analyser pour améliorer l'agent)", "", "| Config | Question | Attendu | Réponse | Détail |", "|---|---|---|---|---|"]
        for _, r in echecs.iterrows():
            rep = str(r["reponse"]).replace("|", "/")[:60]
            md.append(f"| {r['config']} | {r['id']} | {r['attendu']} | {rep} | {str(r['detail']).replace('|', '/')[:80]} |")

    sortie = dossier / "RESULTATS.md"
    sortie.write_text("\n".join(md) + "\n", encoding="utf-8")
    return sortie
