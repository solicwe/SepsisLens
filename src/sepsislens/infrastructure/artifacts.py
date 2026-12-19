"""Model artifact integrity: every file a model loads is pinned by SHA-256.

A model folder holds its files plus `manifest.json`. Loading verifies each listed file
against its recorded hash and refuses to continue on any difference, so a swapped,
truncated or retrained file can never be scored silently.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

MANIFEST = "manifest.json"


class ArtifactIntegrityError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ArtifactManifest:
    model_id: str
    kind: str
    files: Mapping[str, str]                  # file name -> sha256
    threshold: float
    calibrator: Optional[str] = None          # file name of the calibrator, listed in `files`
    description: str = ""
    extra: Mapping = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(model_id=self.model_id, kind=self.kind, files=dict(self.files),
                    threshold=self.threshold, calibrator=self.calibrator,
                    description=self.description, extra=dict(self.extra))


def load_manifest(directory: Path) -> ArtifactManifest:
    path = Path(directory) / MANIFEST
    if not path.is_file():
        raise ArtifactIntegrityError(f"No manifest.json in {directory}")
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return ArtifactManifest(
            model_id=data["model_id"], kind=data["kind"], files=dict(data["files"]),
            threshold=float(data["threshold"]), calibrator=data.get("calibrator"),
            description=data.get("description", ""), extra=data.get("extra", {}))
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactIntegrityError(f"Malformed manifest in {directory}: {exc}") from exc


def verify(directory: Path, manifest: Optional[ArtifactManifest] = None) -> ArtifactManifest:
    """Check every pinned file. Raises ArtifactIntegrityError naming the first problem."""
    directory = Path(directory)
    manifest = manifest or load_manifest(directory)
    if not manifest.files:
        raise ArtifactIntegrityError("Manifest pins no files")
    if not 0.0 <= manifest.threshold <= 1.0:
        raise ArtifactIntegrityError("Manifest threshold must be within [0, 1]")
    if manifest.calibrator and manifest.calibrator not in manifest.files:
        raise ArtifactIntegrityError("Calibrator file is not pinned in the manifest")
    for name, expected in manifest.files.items():
        if Path(name).name != name:
            raise ArtifactIntegrityError(f"Manifest file name must not contain a path: {name}")
        path = directory / name
        if not path.is_file():
            raise ArtifactIntegrityError(f"Artifact file missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ArtifactIntegrityError(
                f"SHA-256 mismatch for {name}: expected {expected[:12]}…, found {actual[:12]}…")
    return manifest


def write_manifest(directory: Path, *, model_id: str, kind: str, file_names: list[str], threshold: float,
                   calibrator: Optional[str] = None, description: str = "", extra: Optional[Mapping] = None
                   ) -> ArtifactManifest:
    directory = Path(directory)
    manifest = ArtifactManifest(
        model_id=model_id, kind=kind, files={name: sha256_file(directory / name) for name in file_names},
        threshold=float(threshold), calibrator=calibrator, description=description, extra=dict(extra or {}))
    (directory / MANIFEST).write_text(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    return manifest


def fingerprint(directory: Path, file_names: list[str]) -> str:
    """Short identity of the scoring files (name + bytes), stored with every score."""
    digest = hashlib.sha256()
    for name in file_names:
        digest.update(name.encode())
        with (Path(directory) / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()[:16]
