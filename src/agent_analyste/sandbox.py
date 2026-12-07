"""Bacs à sable d'exécution du code écrit par l'agent.

Deux implémentations partagent le même protocole (voir `runner.py`) :

- `SubprocessSandbox` : un sous-processus Python local. Pratique pour développer, mais
  AUCUNE isolation réelle : le code a les mêmes droits que toi.
- `DockerSandbox` : un conteneur sans réseau, en lecture seule, avec limites de mémoire,
  de CPU et de processus. À utiliser dès que le code vient d'un LLM.

Dans les deux cas : état persistant entre exécutions, délai maximal par exécution, et
redémarrage automatique (état perdu) en cas de dépassement ou de plantage.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

CHEMIN_RUNNER = Path(__file__).with_name("runner.py")
IMAGE_DOCKER_PAR_DEFAUT = "agent-analyste-sandbox"


@dataclass
class ExecutionResult:
    stdout: str = ""
    error: str | None = None
    figures: list[str] = field(default_factory=list)  # PNG encodés en base64
    duree_s: float = 0.0
    delai_depasse: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None


class Sandbox(ABC):
    """Interface commune. S'utilise comme gestionnaire de contexte :

    >>> with SubprocessSandbox([Path("ventes.csv")]) as sb:
    ...     sb.execute("print(1 + 1)").stdout
    '2\\n'
    """

    def __init__(self, fichiers: list[Path] | None = None, delai_s: float = 60.0):
        self.fichiers = [Path(f) for f in (fichiers or [])]
        self.delai_s = delai_s
        self._dossier_hote: Path | None = None
        self._proc: subprocess.Popen | None = None
        self._file_sortie: queue.Queue[str | None] = queue.Queue()

    # --- à fournir par les sous-classes -------------------------------------------------
    @property
    @abstractmethod
    def dossier_donnees(self) -> str:
        """Chemin du dossier de données TEL QUE LE VOIT le code exécuté."""

    @abstractmethod
    def _commande(self) -> list[str]:
        """Commande qui lance le runner."""

    def _tuer(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.kill()

    def _cwd(self) -> str | None:
        return None

    # --- cycle de vie --------------------------------------------------------------------
    def _preparer_dossier(self) -> None:
        """Copie les fichiers de données dans un dossier temporaire dédié."""
        racine = Path(os.environ.get("AGENT_SANDBOX_TMP", Path.cwd() / ".sandbox_tmp"))
        racine.mkdir(parents=True, exist_ok=True)
        self._dossier_hote = Path(tempfile.mkdtemp(prefix="sb_", dir=racine))
        (self._dossier_hote / "donnees").mkdir()
        (self._dossier_hote / "travail").mkdir()
        for f in self.fichiers:
            shutil.copy2(f, self._dossier_hote / "donnees" / f.name)

    def start(self) -> Sandbox:
        if self._dossier_hote is None:
            self._preparer_dossier()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        self._proc = subprocess.Popen(
            self._commande(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            cwd=self._cwd(),
            env=env,
        )
        self._file_sortie = queue.Queue()
        threading.Thread(target=self._lire_sortie, args=(self._proc, self._file_sortie), daemon=True).start()
        return self

    @staticmethod
    def _lire_sortie(proc: subprocess.Popen, file: queue.Queue) -> None:
        assert proc.stdout is not None
        for ligne in proc.stdout:
            file.put(ligne)
        file.put(None)  # fin de flux : le processus est mort

    def _redemarrer(self) -> None:
        self._tuer()
        self.start()

    def execute(self, code: str) -> ExecutionResult:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None
        debut = time.monotonic()
        try:
            self._proc.stdin.write(json.dumps({"code": code}) + "\n")
            self._proc.stdin.flush()
            ligne = self._file_sortie.get(timeout=self.delai_s)
        except queue.Empty:
            self._redemarrer()
            return ExecutionResult(
                error=(
                    f"Délai dépassé ({self.delai_s:.0f} s) : exécution interrompue. "
                    "L'environnement a été redémarré, toutes les variables sont perdues."
                ),
                duree_s=time.monotonic() - debut,
                delai_depasse=True,
            )
        except (BrokenPipeError, OSError):
            ligne = None

        if ligne is None:
            self._redemarrer()
            return ExecutionResult(
                error=(
                    "Le processus d'exécution s'est arrêté brutalement (mémoire insuffisante, "
                    "sortie forcée...). L'environnement a été redémarré, les variables sont perdues."
                ),
                duree_s=time.monotonic() - debut,
            )
        data = json.loads(ligne)
        return ExecutionResult(
            stdout=data.get("stdout", ""),
            error=data.get("error"),
            figures=data.get("figures", []),
            duree_s=time.monotonic() - debut,
        )

    def close(self) -> None:
        self._tuer()
        if self._proc is not None:
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if self._dossier_hote is not None:
            shutil.rmtree(self._dossier_hote, ignore_errors=True)
            self._dossier_hote = None

    def __enter__(self) -> Sandbox:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()


class SubprocessSandbox(Sandbox):
    """Sous-processus local : rapide, sans dépendance, mais SANS isolation de sécurité."""

    @property
    def dossier_donnees(self) -> str:
        assert self._dossier_hote is not None, "Appelle start() d'abord."
        return (self._dossier_hote / "donnees").as_posix()

    def _commande(self) -> list[str]:
        return [sys.executable, "-I", str(CHEMIN_RUNNER)]

    def _cwd(self) -> str | None:
        return str(self._dossier_hote / "travail") if self._dossier_hote else None


class DockerSandbox(Sandbox):
    """Conteneur Docker durci : pas de réseau, système de fichiers en lecture seule,
    données montées en lecture seule, limites mémoire/CPU/processus, aucun privilège."""

    def __init__(
        self,
        fichiers: list[Path] | None = None,
        delai_s: float = 60.0,
        image: str = IMAGE_DOCKER_PAR_DEFAUT,
        memoire: str = "1g",
        cpus: str = "1",
    ):
        super().__init__(fichiers, delai_s)
        self.image = image
        self.memoire = memoire
        self.cpus = cpus
        self._nom = ""

    @property
    def dossier_donnees(self) -> str:
        return "/data"

    def _commande(self) -> list[str]:
        assert self._dossier_hote is not None
        self._nom = f"agent-sb-{uuid.uuid4().hex[:10]}"
        return [
            "docker", "run", "-i", "--rm",
            "--name", self._nom,
            "--network", "none",              # aucun accès réseau (pas d'exfiltration)
            "--read-only",                    # système de fichiers non modifiable...
            "--tmpfs", "/tmp:rw,size=256m,mode=1777",  # ...sauf un /tmp limité
            "--memory", self.memoire,
            "--memory-swap", self.memoire,
            "--cpus", self.cpus,
            "--pids-limit", "128",            # pas de fork bomb
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "-v", f"{(self._dossier_hote / 'donnees').resolve()}:/data:ro",
            "-w", "/tmp",
            self.image,
        ]

    def _tuer(self) -> None:
        if self._nom:
            subprocess.run(["docker", "kill", self._nom], capture_output=True, check=False)
        super()._tuer()

    @staticmethod
    def disponible(image: str = IMAGE_DOCKER_PAR_DEFAUT) -> bool:
        """Vrai si Docker répond et que l'image de la sandbox est construite."""
        if shutil.which("docker") is None:
            return False
        r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False)
        return r.returncode == 0


def creer_sandbox(type_: str, fichiers: list[Path], delai_s: float = 60.0) -> Sandbox:
    if type_ == "docker":
        return DockerSandbox(fichiers, delai_s=delai_s)
    if type_ == "local":
        return SubprocessSandbox(fichiers, delai_s=delai_s)
    raise ValueError(f"Type de sandbox inconnu : {type_!r} (attendu : 'local' ou 'docker')")
