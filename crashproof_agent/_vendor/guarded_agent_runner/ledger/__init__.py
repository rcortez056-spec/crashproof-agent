# Copied unchanged from rcortez056-spec/agent-action-ledger, actionledger/__init__.py, at commit 04e2084.
"""agent-action-ledger: a tamper-evident log of what AI agents did."""

from .chain import GENESIS
from .ledger import Ledger, LedgerError
from .verify import Problem, VerifyResult, verify_file

__all__ = ["Ledger", "LedgerError", "verify_file", "VerifyResult", "Problem", "GENESIS"]
__version__ = "0.1.0"
