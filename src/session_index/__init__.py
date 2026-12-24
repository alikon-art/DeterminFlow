"""Rebuildable SQL projections of durable Session and dependency JSON sources.

Importing this package neither opens a database nor scans source history.
"""

from .models import DataRootMismatch, IndexIncomplete, IndexNotInitialized, SessionIndexError
from .store import SessionIndexStore

__all__ = [
    "SessionIndexStore", "SessionIndexError", "IndexNotInitialized", "DataRootMismatch", "IndexIncomplete",
]
