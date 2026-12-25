from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from distill.cache import CacheError, ResultCache


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.cache = ResultCache(Path(self.temporary_directory.name) / ".distill" / "cache.sqlite3")

    def put(self, **overrides) -> bool:
        values = {
            "cache_key": "key-1",
            "status": "PASS",
            "exit_code": 0,
            "image_id": "sha256:image",
            "config_fingerprint": "config-hash",
            "runner_version": "week2-v1",
            "network_mode": "none",
            "verified": True,
            "cleanup_succeeded": True,
        }
        values.update(overrides)
        return self.cache.put(**values)

    def test_stores_and_reads_verified_success(self) -> None:
        self.assertTrue(self.put(prefix_hashes=("prefix-a", "prefix-b")))
        entry = self.cache.get("key-1")
        self.assertEqual(entry.status, "PASS")
        self.assertEqual(entry.exit_code, 0)
        self.assertEqual(entry.image_id, "sha256:image")
        self.assertTrue(entry.verified)
        self.assertTrue(entry.cleanup_succeeded)
        self.assertTrue(self.cache.has_prefix("prefix-a"))
        self.assertTrue(self.cache.has_prefix("prefix-b"))
        self.assertFalse(self.cache.has_prefix("unknown-prefix"))
        self.assertEqual(self.cache.count(), 1)

    def test_completed_oracle_failure_is_stored_only_as_failure(self) -> None:
        self.assertTrue(self.put(status="FAIL", exit_code=1))
        self.assertEqual(self.cache.get("key-1").status, "FAIL")
        self.assertFalse(self.put(status="PASS", exit_code=1))
        self.assertFalse(self.put(status="FAIL", exit_code=0))

    def test_ineligible_runs_are_not_stored(self) -> None:
        self.assertFalse(self.put(network_mode="bridge"))
        self.assertFalse(self.put(verified=False))
        self.assertFalse(self.put(cleanup_succeeded=False))
        self.assertFalse(self.put(status="TIMEOUT", exit_code=None))
        self.assertEqual(self.cache.count(), 0)

    def test_clear_removes_entries(self) -> None:
        self.put()
        self.assertEqual(self.cache.clear(), 1)
        self.assertIsNone(self.cache.get("key-1"))

    def test_symlink_cache_path_is_rejected(self) -> None:
        target = Path(self.temporary_directory.name) / "outside.db"
        link = Path(self.temporary_directory.name) / "cache-link.db"
        target.touch()
        link.symlink_to(target)
        with self.assertRaises(CacheError):
            ResultCache(link)

    def test_new_cache_directory_is_restricted(self) -> None:
        parent_mode = self.cache.path.parent.stat().st_mode & 0o777
        self.assertEqual(parent_mode, 0o700)

    def test_existing_shared_parent_permissions_are_preserved(self) -> None:
        shared_parent = Path(self.temporary_directory.name) / "shared-cache-dir"
        shared_parent.mkdir()
        shared_parent.chmod(0o755)
        database = shared_parent / "cache.sqlite3"

        ResultCache(database)

        self.assertEqual(shared_parent.stat().st_mode & 0o777, 0o755)
        self.assertEqual(database.stat().st_mode & 0o777, 0o600)

    def test_database_file_permissions_are_restricted(self) -> None:
        mode = self.cache.path.stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_restrictive_umask_does_not_block_new_cache_directory(self) -> None:
        cache_directory = Path(self.temporary_directory.name) / "restricted-umask-cache"
        database = cache_directory / "cache.sqlite3"
        previous_umask = os.umask(0o777)
        try:
            ResultCache(database)
        finally:
            os.umask(previous_umask)

        self.assertEqual(cache_directory.stat().st_mode & 0o777, 0o700)
        self.assertEqual(database.stat().st_mode & 0o777, 0o600)

    def test_nested_cache_directories_are_private_under_umasks(self) -> None:
        root = Path(self.temporary_directory.name)
        for mask in (0o022, 0o777):
            with self.subTest(umask=oct(mask)):
                first = root / f"nested-{mask:o}"
                second = first / "middle"
                database = second / "inner" / "cache.sqlite3"
                previous_umask = os.umask(mask)
                try:
                    cache = ResultCache(database)
                    self.assertTrue(cache.put(
                        cache_key="key", status="PASS", exit_code=0, image_id="image",
                        config_fingerprint="config", runner_version="week4-crlf-v1",
                        network_mode="none", verified=True, cleanup_succeeded=True,
                    ))
                    self.assertEqual(cache.get("key").status, "PASS")
                finally:
                    os.umask(previous_umask)
                for directory in (first, second, database.parent):
                    self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
                self.assertEqual(database.stat().st_mode & 0o777, 0o600)

    def test_existing_ancestors_keep_permissions(self) -> None:
        existing = Path(self.temporary_directory.name) / "existing"
        existing.mkdir()
        existing.chmod(0o755)
        database = existing / "new" / "nested" / "cache.sqlite3"
        ResultCache(database)
        self.assertEqual(existing.stat().st_mode & 0o777, 0o755)
        for directory in (database.parent.parent, database.parent):
            self.assertEqual(directory.stat().st_mode & 0o777, 0o700)

    def test_existing_custom_cache_directory_is_unchanged(self) -> None:
        existing = Path(self.temporary_directory.name) / "shared"
        existing.mkdir()
        existing.chmod(0o750)
        database = existing / "cache.sqlite3"
        ResultCache(database)
        self.assertEqual(existing.stat().st_mode & 0o777, 0o750)
        self.assertEqual(database.stat().st_mode & 0o777, 0o600)

    def test_directory_creation_failure_preserves_existing_parent(self) -> None:
        existing = Path(self.temporary_directory.name) / "shared"
        existing.mkdir()
        existing.chmod(0o755)
        database = existing / "new" / "cache.sqlite3"
        with patch.object(Path, "mkdir", side_effect=PermissionError("access denied")):
            with self.assertRaisesRegex(CacheError, "Could not initialize result cache:.*access denied"):
                ResultCache(database)
        self.assertEqual(existing.stat().st_mode & 0o777, 0o755)
        self.assertFalse(database.exists())


if __name__ == "__main__":
    unittest.main()
