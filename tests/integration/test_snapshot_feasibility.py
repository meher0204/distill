from __future__ import annotations

import subprocess
import unittest
import uuid

from tests.integration.test_docker_replay import docker_available
from distill.runner import resolve_image


def _docker(arguments: list[str], timeout: int = 15) -> subprocess.CompletedProcess[str]:
    command = ["docker", *arguments]
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return subprocess.CompletedProcess(command, 125, "", str(error))


def _container_has_label(name: str, label: str, value: str) -> bool:
    result = _docker(
        ["inspect", "--format", f'{{{{ index .Config.Labels "{label}" }}}}', name]
    )
    return result.returncode == 0 and result.stdout.strip() == value


def _image_has_label(image_id: str, label: str, value: str) -> bool:
    result = _docker(
        ["image", "inspect", "--format", f'{{{{ index .Config.Labels "{label}" }}}}', image_id]
    )
    return result.returncode == 0 and result.stdout.strip() == value


@unittest.skipUnless(docker_available(), "Docker engine is unavailable")
class DockerSnapshotFeasibilityTests(unittest.TestCase):
    def test_commit_preserves_filesystem_marker(self) -> None:
        token = uuid.uuid4().hex
        label = "com.distill.snapshot-feasibility"
        container_name = f"distill-snapshot-{token}"
        restored_name = f"distill-snapshot-restored-{token}"
        container_creation_attempted = False
        container_created = False
        restored_creation_attempted = False
        restored_created = False
        snapshot_creation_attempted = False
        snapshot_created = False
        image = resolve_image(
            "debian:bookworm-slim", network_enabled=True, timeout_seconds=30
        )

        try:
            container_creation_attempted = True
            started = _docker(
                [
                    "run", "--detach", "--rm", "--name", container_name,
                    "--label", f"{label}={token}",
                    "--network", "none", "--cap-drop", "ALL", "--user", "65534:65534",
                    "--workdir", "/tmp", "--env", "HOME=/tmp", "--platform", image.platform,
                    image.image_id, "sleep", "infinity",
                ],
                timeout=30,
            )
            container_created = started.returncode == 0
            self.assertEqual(started.returncode, 0, started.stderr)
            wrote_file = _docker(["exec", container_name, "/usr/bin/touch", "/tmp/snapshot-marker"], timeout=10)
            self.assertEqual(wrote_file.returncode, 0, wrote_file.stderr)

            snapshot_creation_attempted = True
            committed = _docker(
                [
                    "commit", "--change", f"LABEL {label}={token}", container_name,
                ],
                timeout=60,
            )
            self.assertEqual(committed.returncode, 0, committed.stderr)
            image_id = committed.stdout.strip()
            self.assertTrue(image_id.startswith("sha256:"), committed.stdout)
            snapshot_created = _image_has_label(image_id, label, token)
            self.assertTrue(snapshot_created, "committed image is missing its ownership label")

            restored_creation_attempted = True
            restored = _docker(
                [
                    "run", "--detach", "--rm", "--name", restored_name,
                    "--label", f"{label}={token}",
                    "--network", "none", "--cap-drop", "ALL", "--user", "65534:65534",
                    "--workdir", "/tmp", "--env", "HOME=/tmp", "--platform", image.platform,
                    image_id, "sleep", "infinity",
                ],
                timeout=30,
            )
            restored_created = restored.returncode == 0
            self.assertEqual(restored.returncode, 0, restored.stderr)
            file_check = _docker(
                ["exec", restored_name, "/bin/bash", "-c", "test -f /tmp/snapshot-marker"],
                timeout=10,
            )
            self.assertEqual(file_check.returncode, 0, file_check.stderr)
        finally:
            # Names and image IDs are removed only after their random ownership
            # labels have been verified. A collision is left untouched.
            for name, created, attempted in (
                (container_name, container_created, container_creation_attempted),
                (restored_name, restored_created, restored_creation_attempted),
            ):
                if attempted and (created or _container_has_label(name, label, token)):
                    # Recheck ownership even after a successful create in case
                    # the name was replaced outside this test.
                    if not _container_has_label(name, label, token):
                        continue
                    _docker(["rm", "--force", name])
            image_list = (
                _docker(["image", "ls", "--quiet", "--no-trunc", "--filter", f"label={label}={token}"])
                if snapshot_creation_attempted
                else subprocess.CompletedProcess(["docker", "image", "ls"], 0, "", "")
            )
            if image_list.returncode == 0 and (snapshot_created or snapshot_creation_attempted):
                for owned_image_id in set(image_list.stdout.splitlines()):
                    if owned_image_id and _image_has_label(owned_image_id, label, token):
                        _docker(["image", "rm", owned_image_id], timeout=30)


if __name__ == "__main__":
    unittest.main()
