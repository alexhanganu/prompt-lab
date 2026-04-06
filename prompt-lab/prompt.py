"""
prompt_lab/prompt.py
Core Prompt class with Git-like versioning.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────

@dataclass
class PromptVersion:
    """Immutable snapshot of a single prompt version."""
    version: str                   # e.g. "v1", "v2", "abc1234"
    template: str                  # Raw template text (use {{var}} placeholders)
    metadata: Dict[str, Any]       # Arbitrary key-value pairs
    created_at: str                # ISO-8601 timestamp
    parent_version: Optional[str]  # Version this was derived from
    commit_message: str            # Human-readable change note
    sha: str                       # Content hash (hex, 8 chars)
    metrics: Dict[str, Any]        # Evaluation results attached after the fact


# ─────────────────────────────────────────────────────────────
# Storage backend (SQLite)
# ─────────────────────────────────────────────────────────────

class _Store:
    """Lightweight SQLite store for prompt versions."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS prompts (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT    NOT NULL,
                version       TEXT    NOT NULL,
                template      TEXT    NOT NULL,
                metadata      TEXT    NOT NULL DEFAULT '{}',
                created_at    TEXT    NOT NULL,
                parent_version TEXT,
                commit_message TEXT   NOT NULL DEFAULT '',
                sha           TEXT    NOT NULL,
                metrics       TEXT    NOT NULL DEFAULT '{}',
                UNIQUE(name, version)
            );
        """)
        self._conn.commit()

    # ── write ──────────────────────────────────────────────────

    def save(self, name: str, pv: PromptVersion):
        self._conn.execute(
            """
            INSERT INTO prompts
                (name, version, template, metadata, created_at,
                 parent_version, commit_message, sha, metrics)
            VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT(name, version) DO UPDATE SET
                template=excluded.template,
                metadata=excluded.metadata,
                metrics=excluded.metrics,
                commit_message=excluded.commit_message
            """,
            (
                name, pv.version, pv.template,
                json.dumps(pv.metadata), pv.created_at,
                pv.parent_version, pv.commit_message,
                pv.sha, json.dumps(pv.metrics),
            ),
        )
        self._conn.commit()

    def update_metrics(self, name: str, version: str, metrics: Dict[str, Any]):
        self._conn.execute(
            "UPDATE prompts SET metrics=? WHERE name=? AND version=?",
            (json.dumps(metrics), name, version),
        )
        self._conn.commit()

    # ── read ───────────────────────────────────────────────────

    def load(self, name: str, version: str) -> Optional[PromptVersion]:
        row = self._conn.execute(
            "SELECT * FROM prompts WHERE name=? AND version=?", (name, version)
        ).fetchone()
        return self._row_to_pv(row) if row else None

    def load_latest(self, name: str) -> Optional[PromptVersion]:
        row = self._conn.execute(
            "SELECT * FROM prompts WHERE name=? ORDER BY id DESC LIMIT 1",
            (name,),
        ).fetchone()
        return self._row_to_pv(row) if row else None

    def load_all(self, name: str) -> List[PromptVersion]:
        rows = self._conn.execute(
            "SELECT * FROM prompts WHERE name=? ORDER BY id DESC", (name,)
        ).fetchall()
        return [self._row_to_pv(r) for r in rows]

    def list_prompts(self) -> List[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT name FROM prompts ORDER BY name"
        ).fetchall()
        return [r["name"] for r in rows]

    @staticmethod
    def _row_to_pv(row) -> PromptVersion:
        return PromptVersion(
            version=row["version"],
            template=row["template"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            parent_version=row["parent_version"],
            commit_message=row["commit_message"],
            sha=row["sha"],
            metrics=json.loads(row["metrics"]),
        )


# Module-level shared store (lazy init)
_default_store: Optional[_Store] = None


def _get_store(db_path: Optional[str] = None) -> _Store:
    global _default_store
    if db_path:
        return _Store(Path(db_path))
    if _default_store is None:
        default_path = Path(os.environ.get("PROMPT_LAB_DB", "prompt_lab.db"))
        _default_store = _Store(default_path)
    return _default_store


# ─────────────────────────────────────────────────────────────
# Prompt class
# ─────────────────────────────────────────────────────────────

class Prompt:
    """
    A versioned prompt template.

    Parameters
    ----------
    name : str
        Unique identifier for this prompt (e.g. "biomarker_extraction").
    template : str
        The prompt text.  Use ``{{variable}}`` for interpolation slots.
    version : str, optional
        Explicit version tag.  When omitted a short content hash is used.
    metadata : dict, optional
        Arbitrary key-value pairs stored alongside the version.
    commit_message : str, optional
        Human-readable description of this version.
    db_path : str, optional
        Path to the SQLite database.  Defaults to ``prompt_lab.db`` in
        the working directory (or the ``PROMPT_LAB_DB`` env var).
    load : bool
        If *True* and *version* is given, load that version from the store
        instead of creating a new one.

    Examples
    --------
    >>> p = Prompt(
    ...     name="summarizer",
    ...     template="Summarize: {{text}}",
    ...     commit_message="initial version",
    ... )
    >>> rendered = p.render(text="Hello world")
    """

    def __init__(
        self,
        name: str,
        template: str = "",
        version: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        commit_message: str = "new version",
        db_path: Optional[str] = None,
        load: bool = False,
    ):
        self._store = _get_store(db_path)
        self.name = name

        if load:
            # Load existing version from store
            v = version or "__latest__"
            if v == "__latest__":
                pv = self._store.load_latest(name)
            else:
                pv = self._store.load(name, v)
            if pv is None:
                raise KeyError(
                    f"Prompt '{name}' version '{v}' not found in store."
                )
            self._current = pv
        else:
            sha = _sha(template)
            ver = version or f"v{len(self._store.load_all(name)) + 1}"
            # Derive parent from latest existing version
            existing = self._store.load_latest(name)
            parent = existing.version if existing else None
            pv = PromptVersion(
                version=ver,
                template=template,
                metadata=metadata or {},
                created_at=_now(),
                parent_version=parent,
                commit_message=commit_message,
                sha=sha,
                metrics={},
            )
            self._store.save(name, pv)
            self._current = pv

    # ── properties ─────────────────────────────────────────────

    @property
    def version(self) -> str:
        return self._current.version

    @property
    def template(self) -> str:
        return self._current.template

    @property
    def sha(self) -> str:
        return self._current.sha

    @property
    def metrics(self) -> Dict[str, Any]:
        return dict(self._current.metrics)

    # ── rendering ──────────────────────────────────────────────

    def render(self, **kwargs) -> str:
        """Render the template with the provided variables.

        Raises ``KeyError`` if a required variable is missing.
        """
        text = self.template
        missing = [v for v in self.variables if v not in kwargs]
        if missing:
            raise KeyError(
                f"Missing template variables: {missing}. "
                f"Required: {self.variables}"
            )
        for k, v in kwargs.items():
            text = text.replace(f"{{{{{k}}}}}", str(v))
        return text

    @property
    def variables(self) -> List[str]:
        """Return all ``{{variable}}`` names in the template."""
        return list(dict.fromkeys(re.findall(r"\{\{(\w+)\}\}", self.template)))

    # ── versioning ─────────────────────────────────────────────

    def commit(
        self,
        template: str,
        commit_message: str = "update",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "Prompt":
        """Create and persist a new version of this prompt.

        Returns a *new* Prompt pointing at the new version.
        """
        existing = self._store.load_all(self.name)
        ver = f"v{len(existing) + 1}"
        sha = _sha(template)
        pv = PromptVersion(
            version=ver,
            template=template,
            metadata=metadata or self._current.metadata,
            created_at=_now(),
            parent_version=self._current.version,
            commit_message=commit_message,
            sha=sha,
            metrics={},
        )
        self._store.save(self.name, pv)
        # Return new Prompt instance at this version
        new_p = object.__new__(Prompt)
        new_p._store = self._store
        new_p.name = self.name
        new_p._current = pv
        return new_p

    def checkout(self, version: str) -> "Prompt":
        """Return a Prompt pointing at a specific version."""
        pv = self._store.load(self.name, version)
        if pv is None:
            raise KeyError(f"Version '{version}' not found for prompt '{self.name}'.")
        new_p = object.__new__(Prompt)
        new_p._store = self._store
        new_p.name = self.name
        new_p._current = pv
        return new_p

    def history(self, verbose: bool = False) -> str:
        """Return a formatted version history string."""
        versions = self._store.load_all(self.name)
        if not versions:
            return f"No history found for '{self.name}'."

        lines = [f"Prompt: {self.name}", "=" * 40]
        for i, pv in enumerate(versions):
            marker = "✓ CURRENT" if pv.version == self._current.version else ""
            acc = ""
            if pv.metrics.get("accuracy") is not None:
                acc = f"  accuracy={pv.metrics['accuracy']:.2f}"
            line = (
                f"{pv.version:<8}  {pv.created_at[:10]}  "
                f"{pv.sha}  {pv.commit_message:<30}{acc}  {marker}"
            )
            lines.append(line.rstrip())
            if verbose:
                lines.append(f"  └─ template: {pv.template[:80].strip()!r}...")
        return "\n".join(lines)

    def attach_metrics(self, metrics: Dict[str, Any]):
        """Persist evaluation metrics to the current version."""
        self._current.metrics.update(metrics)
        self._store.update_metrics(self.name, self._current.version, self._current.metrics)

    # ── export / import ────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self._current) | {"name": self.name}

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], db_path: Optional[str] = None) -> "Prompt":
        store = _get_store(db_path)
        pv = PromptVersion(**{k: v for k, v in data.items() if k != "name"})
        store.save(data["name"], pv)
        p = object.__new__(cls)
        p._store = store
        p.name = data["name"]
        p._current = pv
        return p

    def __repr__(self) -> str:
        return (
            f"Prompt(name={self.name!r}, version={self.version!r}, "
            f"sha={self.sha!r})"
        )


# ─────────────────────────────────────────────────────────────
# Convenience loader
# ─────────────────────────────────────────────────────────────

def load_prompt(name: str, version: Optional[str] = None, db_path: Optional[str] = None) -> Prompt:
    """Load a prompt from the store.

    Parameters
    ----------
    name : str
        Prompt name.
    version : str, optional
        Version tag.  Loads latest if omitted.
    db_path : str, optional
        Path to the SQLite database.
    """
    return Prompt(name=name, version=version, load=True, db_path=db_path)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
