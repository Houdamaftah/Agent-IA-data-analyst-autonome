import os
import subprocess
from pathlib import Path

import pytest

from agent_analyste.sandbox import DockerSandbox, SubprocessSandbox


@pytest.fixture
def sb(tmp_path):
    f = tmp_path / "petit.csv"
    f.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    with SubprocessSandbox([f], delai_s=15) as s:
        yield s


def test_execution_et_derniere_expression(sb):
    r = sb.execute("x = 21\nx * 2")
    assert r.ok and r.stdout.strip() == "42"


def test_etat_persistant(sb):
    sb.execute("compteur = 1")
    sb.execute("compteur += 1")
    assert sb.execute("print(compteur)").stdout.strip() == "2"


def test_fichiers_accessibles(sb):
    r = sb.execute(f"pd.read_csv('{sb.dossier_donnees}/petit.csv')['b'].sum()")
    assert r.stdout.strip() == "6"


def test_erreur_avec_traceback_lisible(sb):
    r = sb.execute("y = 1\nz = y / 0")
    assert not r.ok
    assert "ZeroDivisionError" in r.error and "z = y / 0" in r.error
    assert "runner.py" not in r.error  # cadres internes masqués


def test_capture_des_graphiques(sb):
    r = sb.execute("plt.plot([1, 2, 3]); plt.title('t')")
    assert len(r.figures) == 1
    assert len(sb.execute("1").figures) == 0  # figures fermées après capture


def test_sortie_systeme_ne_casse_pas_le_protocole(sb):
    sb.execute("import os; os.system('echo pollution')")
    assert sb.execute("print('ok')").stdout.strip() == "ok"


def test_delai_depasse_puis_redemarrage(tmp_path):
    with SubprocessSandbox([], delai_s=10) as s:
        s.execute("1")  # attendre le démarrage (lent sous Windows)
        s.execute("garde = 1")
        r = s.execute("while True: pass")
        assert r.delai_depasse and not r.ok
        r = s.execute("print('vivant')")
        assert r.stdout.strip() == "vivant"
        assert "NameError" in s.execute("garde").error  # état réinitialisé


def test_plantage_du_processus(sb):
    r = sb.execute("import os; os._exit(1)")
    assert not r.ok and "arrêté brutalement" in r.error
    assert sb.execute("print(5)").stdout.strip() == "5"


def test_sys_exit_est_capture(sb):
    r = sb.execute("import sys; sys.exit(3)")
    assert "SystemExit" in r.error
    assert sb.execute("print('toujours là')").ok


def test_commande_docker_durcie(tmp_path):
    s = DockerSandbox([], image="img")
    s._preparer_dossier()
    try:
        cmd = s._commande()
        for option in ("--network", "--read-only", "--memory", "--pids-limit", "--cap-drop"):
            assert option in cmd
        assert cmd[cmd.index("--network") + 1] == "none"
        assert any(c.endswith(":/data:ro") for c in cmd)
        assert s.dossier_donnees == "/data"
    finally:
        s.close()


def _docker_pret() -> bool:
    try:
        return DockerSandbox.disponible() and subprocess.run(["docker", "info"], capture_output=True).returncode == 0
    except OSError:
        return False


@pytest.mark.skipif(not _docker_pret() or os.getenv("CI") == "true", reason="Docker/image sandbox indisponible")
def test_docker_isolation_reelle(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("a\n1\n", encoding="utf-8")
    with DockerSandbox([Path(f)], delai_s=30) as s:
        assert s.execute("pd.read_csv('/data/d.csv').shape").stdout.strip() == "(1, 1)"
        reseau = s.execute("import urllib.request; urllib.request.urlopen('http://example.com', timeout=3)")
        assert not reseau.ok
        ecriture = s.execute("open('/data/d.csv', 'a').write('x')")
        assert "Permission" in ecriture.error or "Read-only" in ecriture.error
