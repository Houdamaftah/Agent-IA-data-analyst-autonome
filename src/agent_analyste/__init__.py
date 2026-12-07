"""Agent IA autonome d'analyse de données."""

from .agent import AgentAnalyste, ConfigAgent, ResultatAgent
from .sandbox import DockerSandbox, SubprocessSandbox, creer_sandbox

__all__ = [
    "AgentAnalyste",
    "ConfigAgent",
    "ResultatAgent",
    "DockerSandbox",
    "SubprocessSandbox",
    "creer_sandbox",
]
__version__ = "0.1.0"
