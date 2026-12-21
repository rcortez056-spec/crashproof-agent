"""crashproof-agent: a tool-using agent loop that survives bad model output."""

from .agent import Agent, AgentResult, ModelError, Tool

__version__ = "0.1.0"
__all__ = ["Agent", "AgentResult", "ModelError", "Tool", "__version__"]
