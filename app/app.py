"""Interface web : `streamlit run app/app.py`"""

from __future__ import annotations

import base64
import shutil
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent_analyste.agent import AgentAnalyste, ConfigAgent
from agent_analyste.evaluation.questions import DOSSIER_DONNEES
from agent_analyste.llm import FOURNISSEURS, creer_client
from agent_analyste.rapport import generer_html
from agent_analyste.sandbox import DockerSandbox, creer_sandbox

load_dotenv()
st.set_page_config(page_title="Agent analyste de données", page_icon="📊", layout="wide")

EXEMPLES = {
    "ventes.csv + magasins.csv": (
        ["ventes.csv", "magasins.csv"],
        "Quelle ville a le meilleur chiffre d'affaires par m² ? Trace le CA par ville.",
    ),
    "etudiants.csv": (
        ["etudiants.csv"],
        "L'absentéisme a-t-il un effet significatif sur la note de maths ? Illustre avec un nuage de points.",
    ),
    "meteo.csv": (["meteo.csv"], "Compare les précipitations mensuelles des 5 stations sur un graphique."),
}

# ─── Barre latérale : réglages ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Réglages")
    fournisseur = st.selectbox("Fournisseur LLM", list(FOURNISSEURS), index=0)
    modele = st.text_input("Modèle (vide = défaut)", value="")
    docker_ok = DockerSandbox.disponible()
    sandbox = st.radio(
        "Sandbox",
        ["docker", "local"] if docker_ok else ["local"],
        help="Docker : isolation réelle (pas de réseau, lecture seule). Local : aucune isolation.",
    )
    if not docker_ok:
        st.caption("Docker indisponible ou image non construite : exécution locale sans isolation.")
    max_exec = st.slider("Exécutions de code max.", 1, 15, 8)
    profil = st.toggle("Décrire les fichiers au LLM (profilage)", value=True)

st.title("📊 Agent IA analyste de données")
st.caption("Dépose des fichiers, pose une question en français : l'agent écrit, exécute et corrige "
           "son propre code Python, puis te répond avec des graphiques.")

# ─── Fichiers ──────────────────────────────────────────────────────────────────────────
col_fichiers, col_exemple = st.columns([2, 1])
with col_fichiers:
    televerses = st.file_uploader("Fichiers CSV ou Excel", type=["csv", "xlsx", "xls"], accept_multiple_files=True)
with col_exemple:
    exemple = st.selectbox("…ou un jeu de démonstration", ["(aucun)", *EXEMPLES])

question_defaut = EXEMPLES[exemple][1] if exemple in EXEMPLES else ""
question = st.text_area("Ta question", value=question_defaut, height=80)
lancer = st.button("Analyser", type="primary", use_container_width=True)


def _image(b64: str) -> bytes:
    return base64.b64decode(b64)


if lancer:
    dossier = Path(tempfile.mkdtemp(prefix="televerses_"))
    try:
        if televerses:
            fichiers = []
            for f in televerses:
                chemin = dossier / Path(f.name).name
                chemin.write_bytes(f.getvalue())
                fichiers.append(chemin)
        elif exemple in EXEMPLES:
            fichiers = [DOSSIER_DONNEES / n for n in EXEMPLES[exemple][0]]
        else:
            st.warning("Ajoute au moins un fichier (ou choisis un jeu de démonstration).")
            st.stop()
        if not question.strip():
            st.warning("Écris une question.")
            st.stop()

        try:
            llm = creer_client(fournisseur, modele or None)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        statut = st.status("L'agent travaille…", expanded=True)

        def sur_evenement(type_: str, data: dict) -> None:
            if type_ == "appel_llm":
                statut.write(f"🧠 Réflexion (appel n°{data['numero']})…")
            elif type_ == "code":
                statut.code(data["code"], language="python")
            elif type_ == "execution":
                e = data["etape"]
                if e.erreur:
                    statut.error(e.erreur.splitlines()[-1] + " → l'agent va corriger")
                elif e.sortie.strip():
                    statut.text(e.sortie[:800])
                for fig in e.figures:
                    statut.image(_image(fig))

        config = ConfigAgent(max_executions=max_exec, profil=profil)
        with creer_sandbox(sandbox, fichiers) as sb:
            res = AgentAnalyste(llm, config).executer(question, fichiers, sb, sur_evenement)
        statut.update(label=f"Terminé en {res.duree_s:.1f} s · {len(res.etapes)} exécution(s)",
                      state="complete" if res.statut == "ok" else "error", expanded=False)

        if res.statut == "ok":
            st.success(f"**Réponse : {res.reponse}**")
            st.write(res.explication)
        else:
            st.error(f"Pas de réponse ({res.statut}). {res.message_erreur or res.explication}")

        for fig in res.figures:
            st.image(_image(fig))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Exécutions", len(res.etapes))
        c2.metric("Erreurs corrigées", res.nb_erreurs)
        c3.metric("Appels au LLM", res.appels_llm)
        c4.metric("Tokens", res.tokens_entree + res.tokens_sortie)

        st.download_button("📄 Télécharger le rapport HTML", generer_html(res),
                           file_name="rapport_analyse.html", mime="text/html")
        with st.expander("Voir tout le code exécuté"):
            for e in res.etapes:
                st.markdown(f"**Étape {e.numero}** {'❌' if e.erreur else '✅'}")
                st.code(e.code, language="python")
    finally:
        shutil.rmtree(dossier, ignore_errors=True)
