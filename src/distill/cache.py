from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


DEFAULT_CACHE_PATH = Path(".distill/cache.sqlite3")
SCHEMA_VERSION = 2


class CacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class CacheEntry:
    cache_key: str
    status: str
    exit_code: int
    image_id: str
    config_fingerprint: str
    runner_version: str
    verified_at: str
    network_mode: str
    verified: bool
    cleanup_succeeded: bool


def _ensure_cache_directory(path: Path) -> None:
    """Create missing components privately, leaving existing paths unchanged.

    Like other path-based operations, chmod can race with replacement by an
    actor who can write to the parent directory.
    """
    try:
        path.mkdir(mode=0o700)
    except FileNotFoundError:
        if path.parent == path:
            raise
        _ensure_cache_directory(path.parent)
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            return
    except FileExistsError:
        return
    # Correct umask restrictions before creating any children.
    if os.chmod in os.supports_follow_symlinks:
        os.chmod(path, 0o700, follow_symlinks=False)
    else:
        os.chmod(path, 0o700)


class ResultCache:
    def __init__(self, path: Path = DEFAULT_CACHE_PATH) -> None:
        self.path = path
        try:
            _ensure_cache_directory(path.parent)
            if path.parent.is_symlink() or path.is_symlink():
                raise CacheError("Cache database path must not be a symbolic link.")
            with self._connection() as connection:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, SCHEMA_VERSION):
                    raise CacheError(f"Unsupported cache schema version: {version}")
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS results (
                        cache_key TEXT PRIMARY KEY,
                        status TEXT NOT NULL CHECK(status IN ('PASS', 'FAIL')),
                        exit_code INTEGER NOT NULL,
                        image_id TEXT NOT NULL,
                        config_fingerprint TEXT NOT NULL,
                        runner_version TEXT NOT NULL,
                        verified_at TEXT NOT NULL,
                        network_mode TEXT NOT NULL CHECK(network_mode = 'none'),
                        verified INTEGER NOT NULL CHECK(verified = 1),
                        cleanup_succeeded INTEGER NOT NULL CHECK(cleanup_succeeded = 1),
                        CHECK((status = 'PASS' AND exit_code = 0) OR
                              (status = 'FAIL' AND exit_code != 0))
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS prefixes (
                        cache_key TEXT NOT NULL,
                        prefix_index INTEGER NOT NULL,
                        prefix_hash TEXT NOT NULL,
                        PRIMARY KEY(cache_key, prefix_index),
                        FOREIGN KEY(cache_key) REFERENCES results(cache_key)
                    )"""
                )
                connection.execute("CREATE INDEX IF NOT EXISTS prefixes_by_hash ON prefixes(prefix_hash)")
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            if path.exists():
                os.chmod(path, 0o600)
        except (OSError, sqlite3.DatabaseError) as error:
            raise CacheError(f"Could not initialize result cache: {error}") from error

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.execute("PRAGMA busy_timeout = 5000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get(self, cache_key: str) -> CacheEntry | None:
        try:
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT cache_key, status, exit_code, image_id, config_fingerprint, runner_version, verified_at, "
                    "network_mode, verified, cleanup_succeeded "
                    "FROM results WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
        except sqlite3.DatabaseError as error:
            raise CacheError(f"Could not read result cache: {error}") from error
        if row is None:
            return None
        entry = CacheEntry(*row)
        if entry.network_mode != "none" or not entry.verified or not entry.cleanup_succeeded:
            raise CacheError("Cached result does not meet verification and cleanup requirements.")
        if (entry.status == "PASS" and entry.exit_code != 0) or (entry.status == "FAIL" and entry.exit_code == 0):
            raise CacheError("Cached result status and oracle exit code disagree.")
        return entry

    def put(
        self,
        *,
        cache_key: str,
        status: str,
        exit_code: int | None,
        image_id: str,
        config_fingerprint: str,
        runner_version: str,
        network_mode: str,
        verified: bool,
        cleanup_succeeded: bool,
        prefix_hashes: tuple[str, ...] = (),
    ) -> bool:
        if network_mode != "none" or not verified or not cleanup_succeeded:
            return False
        if status not in {"PASS", "FAIL"} or exit_code is None:
            return False
        if (status == "PASS" and exit_code != 0) or (status == "FAIL" and exit_code == 0):
            return False
        verified_at = datetime.now(timezone.utc).isoformat()
        try:
            with self._connection() as connection:
                connection.execute(
                    """INSERT INTO results (
                        cache_key, status, exit_code, image_id, config_fingerprint,
                        runner_version, verified_at, network_mode, verified, cleanup_succeeded
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        status = excluded.status,
                        exit_code = excluded.exit_code,
                        image_id = excluded.image_id,
                        config_fingerprint = excluded.config_fingerprint,
                        runner_version = excluded.runner_version,
                        verified_at = excluded.verified_at,
                        network_mode = excluded.network_mode,
                        verified = excluded.verified,
                        cleanup_succeeded = excluded.cleanup_succeeded""",
                    (
                        cache_key,
                        status,
                        exit_code,
                        image_id,
                        config_fingerprint,
                        runner_version,
                        verified_at,
                        network_mode,
                        int(verified),
                        int(cleanup_succeeded),
                    ),
                )
                connection.execute("DELETE FROM prefixes WHERE cache_key = ?", (cache_key,))
                connection.executemany(
                    "INSERT INTO prefixes (cache_key, prefix_index, prefix_hash) VALUES (?, ?, ?)",
                    ((cache_key, index, value) for index, value in enumerate(prefix_hashes, start=1)),
                )
        except sqlite3.DatabaseError as error:
            raise CacheError(f"Could not write result cache: {error}") from error
        return True

    def clear(self) -> int:
        try:
            with self._connection() as connection:
                connection.execute("DELETE FROM prefixes")
                cursor = connection.execute("DELETE FROM results")
                return cursor.rowcount
        except sqlite3.DatabaseError as error:
            raise CacheError(f"Could not clear result cache: {error}") from error

    def count(self) -> int:
        try:
            with self._connection() as connection:
                return int(connection.execute("SELECT COUNT(*) FROM results").fetchone()[0])
        except sqlite3.DatabaseError as error:
            raise CacheError(f"Could not count cached results: {error}") from error

    def has_prefix(self, prefix_hash: str) -> bool:
        try:
            with self._connection() as connection:
                return connection.execute(
                    "SELECT 1 FROM prefixes WHERE prefix_hash = ? LIMIT 1", (prefix_hash,)
                ).fetchone() is not None
        except sqlite3.DatabaseError as error:
            raise CacheError(f"Could not query cached prefixes: {error}") from error
