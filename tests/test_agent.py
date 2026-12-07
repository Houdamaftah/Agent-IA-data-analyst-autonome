from agent_analyste.agent import AgentAnalyste, ConfigAgent
from agent_analyste.llm import LLMResponse, ScriptedLLM, ToolCall, appel_outil
from agent_analyste.rapport import generer_html
from agent_analyste.sandbox import SubprocessSandbox


def _executer(llm, fichiers, config=None, question="Q ?"):
    with SubprocessSandbox(fichiers, delai_s=15) as sb:
        return AgentAnalyste(llm, config or ConfigAgent()).executer(question, fichiers, sb), llm


def test_auto_correction_apres_erreur(csv_ventes):
    def corrige(messages):
        assert "KeyError" in messages[-1]["content"]  # l'agent a bien reçu l'erreur
        return appel_outil("executer_python", "c2", code="df = pd.read_csv(DOSSIER + '/ventes.csv', sep=';', decimal=',')\ndf['montant'].sum()")

    def conclut(messages):
        assert "60" in messages[-1]["content"]
        return appel_outil("reponse_finale", "c3", reponse="60", explication="Somme de la colonne montant.")

    llm = ScriptedLLM([
        lambda m: appel_outil(
            "executer_python", "c1",
            code=f"DOSSIER = {m[1]['content'].split('Chemin : `')[1].split('/ventes.csv')[0]!r}\n"
                 "df = pd.read_csv(DOSSIER + '/ventes.csv', sep=';', decimal=',')\ndf['Montant'].sum()",
        ),
        corrige,
        conclut,
    ])
    res, _ = _executer(llm, [csv_ventes])
    assert res.statut == "ok" and res.reponse == "60"
    assert len(res.etapes) == 2 and res.nb_erreurs == 1


def test_profil_dans_le_prompt(csv_ventes):
    llm = ScriptedLLM([appel_outil("reponse_finale", reponse="x", explication="y")])
    _executer(llm, [csv_ventes])
    contenu = llm.appels[0][1]["content"]
    assert "Lecture recommandée" in contenu and "montant" in contenu

    llm2 = ScriptedLLM([appel_outil("reponse_finale", reponse="x", explication="y")])
    _executer(llm2, [csv_ventes], ConfigAgent(profil=False))
    assert "Lecture recommandée" not in llm2.appels[0][1]["content"]


def test_sans_auto_correction_bloque_apres_erreur(csv_ventes):
    llm = ScriptedLLM([
        appel_outil("executer_python", "c1", code="1/0"),
        appel_outil("executer_python", "c2", code="print('ne doit pas tourner')"),
        appel_outil("reponse_finale", "c3", reponse="?", explication="..."),
    ])
    res, llm = _executer(llm, [csv_ventes], ConfigAgent(auto_correction=False))
    assert len(res.etapes) == 1
    assert "auto-correction est désactivée" in llm.appels[1][-1]["content"]
    assert "Limite d'exécutions" in llm.appels[2][-1]["content"]


def test_relance_si_le_modele_repond_en_texte(csv_ventes):
    llm = ScriptedLLM([
        LLMResponse(content="Je pense que c'est 60."),
        appel_outil("reponse_finale", reponse="60", explication="ok"),
    ])
    res, llm = _executer(llm, [csv_ventes])
    assert res.statut == "ok"
    assert llm.appels[1][-1]["role"] == "user"


def test_abandon_apres_trop_de_relances(csv_ventes):
    llm = ScriptedLLM([LLMResponse(content="bla")] * 3)
    res, _ = _executer(llm, [csv_ventes], ConfigAgent(max_relances=2))
    assert res.statut == "sans_reponse" and res.reponse is None


def test_limite_d_executions(csv_ventes):
    llm = ScriptedLLM([appel_outil("executer_python", f"c{i}", code="1") for i in range(2)]
                      + [appel_outil("reponse_finale", reponse="1", explication="ok")])
    res, llm = _executer(llm, [csv_ventes], ConfigAgent(max_executions=2))
    assert len(res.etapes) == 2
    assert "dernière exécution" in llm.appels[2][-1]["content"]
    assert res.statut == "ok"


def test_json_invalide(csv_ventes):
    llm = ScriptedLLM([
        LLMResponse(tool_calls=[ToolCall("c1", "executer_python", {}, "{code: ", "Arguments JSON invalides")]),
        appel_outil("reponse_finale", reponse="ok", explication="ok"),
    ])
    res, llm = _executer(llm, [csv_ventes])
    assert "JSON" in llm.appels[1][-1]["content"]
    assert res.statut == "ok"


def test_erreur_reseau_du_llm(csv_ventes):
    class LLMEnPanne:
        nom = "panne"

        def chat(self, messages, tools):
            raise ConnectionError("API injoignable")

    res, _ = _executer(LLMEnPanne(), [csv_ventes])
    assert res.statut == "erreur_llm" and "API injoignable" in res.message_erreur


def test_messages_respectent_le_format_outils(csv_ventes):
    llm = ScriptedLLM([
        appel_outil("executer_python", "id1", code="print(1)"),
        appel_outil("reponse_finale", "id2", reponse="1", explication="ok"),
    ])
    _executer(llm, [csv_ventes])
    msgs = llm.appels[1]
    assert msgs[-2]["role"] == "assistant" and msgs[-2]["tool_calls"][0]["id"] == "id1"
    assert msgs[-1] == {"role": "tool", "tool_call_id": "id1", "content": msgs[-1]["content"]}


def test_rapport_html(csv_ventes):
    llm = ScriptedLLM([
        appel_outil("executer_python", code="plt.plot([1, 2]); print('<b>')"),
        appel_outil("reponse_finale", reponse="42", explication="Parce que."),
    ])
    res, _ = _executer(llm, [csv_ventes], question="Combien <vraiment> ?")
    page = generer_html(res)
    assert "data:image/png;base64," in page
    assert "Combien &lt;vraiment&gt; ?" in page and "&lt;b&gt;" in page
