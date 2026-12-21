"""Run a team of agents through a duplicate guard, a loop watchdog and a tamper-evident ledger."""

from .guard import GuardEngine, StateStore
from .ledger import GENESIS, Ledger, LedgerError, VerifyResult, verify_file
from .runner import Act, Ctx, Done, Handoff, RunHalted, RunResult, Runner
from .watchdog import Finding, Watchdog

__version__ = "0.1.0"

__all__ = [
    "Act", "Ctx", "Done", "Finding", "GENESIS", "GuardEngine", "Handoff", "Ledger",
    "LedgerError", "RunHalted", "RunResult", "Runner", "StateStore", "VerifyResult",
    "Watchdog", "__version__", "verify_file",
]
