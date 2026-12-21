"""context-compactor: shrink a chat history to fit a token budget."""
from .core import (
    CompactError,
    check_facts,
    compact,
    estimate_tokens,
    message_tokens,
    total_tokens,
)

__version__ = "0.1.0"

__all__ = [
    "CompactError",
    "check_facts",
    "compact",
    "estimate_tokens",
    "message_tokens",
    "total_tokens",
    "__version__",
]
