"""Disposable stores for commit tests and rollback for ordinary index queries."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import shutil
import sqlite3
from types import SimpleNamespace

import pytest

from src.session_index import SessionIndexStore
from src.session_index.store import ROOT_ID_FILE


@dataclass
class _Settings:
    sqlite_path: Path


@contextmanager
def _database(tmp_path):
    settings = _Settings(sqlite_path=tmp_path / "df.sqlite")

    @contextmanager
    def connect(config):
        connection = sqlite3.connect(config.sqlite_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    yield SimpleNamespace(settings=settings, connect=connect, root=tmp_path / "data")


@pytest.fixture
def database(tmp_path):
    """Use real commits and a separate file for DDL and restart tests."""
    with _database(tmp_path) as value:
        yield value


@pytest.fixture
def store(database):
    value = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    value.initialize()
    return value


@pytest.fixture(scope="module")
def prepared_index_database(tmp_path_factory):
    with _database(tmp_path_factory.mktemp("session-index-schema")) as value:
        SessionIndexStore(value.settings, value.root, connection_factory=value.connect).initialize()
        yield value


class _RollbackCase(Exception):
    pass


@pytest.fixture
def rollback_store(prepared_index_database, tmp_path):
    """Batch sequential reads/writes in one real transaction and roll it back."""
    database = prepared_index_database
    # The schema keeps the same logical root ID while each test owns its files.
    shutil.copy2(database.root / ROOT_ID_FILE, tmp_path / ROOT_ID_FILE)
    value = SessionIndexStore(database.settings, tmp_path, connection_factory=database.connect)
    with pytest.raises(_RollbackCase):
        with value._offline_batch():
            yield value
            raise _RollbackCase


@pytest.fixture
def validating_store(tmp_path):
    def unexpected_connection(_settings):
        pytest.fail("invalid input attempted to open a database connection")

    settings = _Settings(tmp_path / "unused.sqlite")
    return SessionIndexStore(settings, tmp_path, connection_factory=unexpected_connection)
