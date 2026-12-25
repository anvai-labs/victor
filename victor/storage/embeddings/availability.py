"""One notice when the optional embedding packages are missing.

Several components try embeddings on every turn and fall back to keywords when they
fail. A package that is not installed stays that way for the whole process, so the user
needs to hear it once, not from every component on every turn.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_notified = False


def _import_failure(error: Optional[BaseException]) -> Optional[ImportError]:
    """Return the innermost ``ImportError`` in the explicit cause chain, if any."""
    found: Optional[ImportError] = None
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, ImportError):
            found = error
        error = error.__cause__
    return found


def explain_missing_embeddings(error: BaseException) -> bool:
    """Tell the user once that embedding packages are missing.

    Args:
        error: What a component caught while using embeddings.

    Returns:
        True when a package could not be imported, so the caller has nothing to add.
        False for any other failure, which the caller should report itself.
    """
    global _notified
    failure = _import_failure(error)
    if failure is None:
        return False
    with _lock:
        first = not _notified
        _notified = True
    if first:
        logger.warning(
            "Semantic matching is off because an optional package could not be loaded (%s). "
            "Victor matches by keywords instead. "
            "To turn it on: pip install 'victor-ai[embeddings]'",
            failure,
        )
    else:
        logger.debug("Embeddings are still unavailable: %s", failure)
    return True
