"""Persistent state, per-turn undo snapshots, and OpenAI-format JSONL session logs."""
from dataclasses import dataclass, field
import datetime
import json
import os
import re
import shutil
import uuid

from .context import is_within_dir

_SESSION_ID_RX = re.compile(r"^[A-Za-z0-9._-]+$")


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _make_session_id(suffix: str = "") -> str:
    return f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}{suffix}"


def _read_json(path: str, default):
    if not os.path.isfile(path):
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        return default


def _write_json_atomic(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def default_task_state() -> dict:
    return {
        "goal": "",
        "decisions": [],
        "verified_facts": [],
        "files_touched": [],
        "open_errors": [],
        "next_step": "",
        "updated_at": _now_iso(),
    }


@dataclass
class TurnSnapshot:
    """Tracks files modified or created during a single agent turn for /undo."""
    turn_id: int
    backup_dir: str
    modified_backups: dict = field(default_factory=dict)  # abs_path -> backup_path
    created_files: list = field(default_factory=list)     # abs_path list


class StateStore:
    def __init__(
        self,
        workspace: str,
        state_dir_name: str = ".agent_state",
        session_id: str | None = None,
        permissions_path: str | None = None,
    ):
        self.workspace = os.path.abspath(workspace)
        self.root = os.path.join(self.workspace, state_dir_name)
        self.sessions_dir = os.path.join(self.root, "sessions")
        self.backups_root = os.path.join(self.root, "backups")
        self.task_state_path = os.path.join(self.root, "task_state.json")
        # Never auto-trust permissions.json inside a writable workspace; caller passes a trusted path or stays in-memory.
        self.permissions_path = permissions_path
        for p in (self.root, self.sessions_dir, self.backups_root):
            if os.path.islink(p) or not is_within_dir(self.workspace, p):
                raise PermissionError(f"Refusing to use symlinked/escaped state path: {p}")
        os.makedirs(self.sessions_dir, exist_ok=True)
        os.makedirs(self.backups_root, exist_ok=True)
        self._ensure_git_exclude(state_dir_name)

        self.session_id = ""
        self.session_path = ""
        self.session_index_path = os.path.join(self.sessions_dir, "index.json")
        self.snapshots: list[TurnSnapshot] = []
        self._active_snapshot: TurnSnapshot | None = None
        self.session_created_files: set[str] = set()
        self.switch_session(session_id or _make_session_id())
        self.allowed_patterns: set[str] = self._load_permissions()

    def _ensure_git_exclude(self, state_dir_name: str) -> None:
        """Keep state_dir_name out of git status/commits without touching tracked .gitignore."""
        git_dir = os.path.join(self.workspace, ".git")
        info_dir = os.path.join(git_dir, "info")
        exclude_path = os.path.join(info_dir, "exclude")
        if os.path.islink(git_dir) or not os.path.isdir(git_dir):
            return
        if os.path.islink(info_dir) or not os.path.isdir(info_dir) or os.path.islink(exclude_path):
            return
        entry = state_dir_name.rstrip("/") + "/"
        try:
            existing = ""
            if os.path.isfile(exclude_path):
                with open(exclude_path, encoding="utf-8", errors="ignore") as f:
                    existing = f.read()
            lines = {ln.strip() for ln in existing.splitlines()}
            if entry in lines or state_dir_name.rstrip("/") in lines:
                return
            prefix = "\n" if existing and not existing.endswith("\n") else ""
            with open(exclude_path, "a", encoding="utf-8") as f:
                f.write(f"{prefix}{entry}\n")
        except OSError:
            pass

    def switch_session(self, session_id: str) -> str:
        """Point store at session_id and reset per-session undo/snapshot tracking."""
        prev = self.session_id
        self.session_id = session_id
        self.session_path = os.path.join(self.sessions_dir, f"{session_id}.jsonl")
        self.snapshots = []
        self._active_snapshot = None
        self.session_created_files = set()
        return prev

    def new_session(self, suffix: str = "") -> str:
        """Start a fresh session JSONL log while keeping the previous session on disk."""
        return self.switch_session(_make_session_id(suffix))

    # ---------- Task state (structured handover, fights context rot) ----------
    def load_task_state(self) -> dict:
        data = _read_json(self.task_state_path, None)
        base = default_task_state()
        if isinstance(data, dict):
            base.update(data)
        return base

    def save_task_state(self, state: dict) -> None:
        state = dict(state)
        state["updated_at"] = _now_iso()
        _write_json_atomic(self.task_state_path, state)

    def record_file_touched(self, abs_path: str) -> None:
        st = self.load_task_state()
        rel = os.path.relpath(abs_path, self.workspace)
        if rel not in st["files_touched"]:
            st["files_touched"].append(rel)
            st["files_touched"] = st["files_touched"][-30:]
            self.save_task_state(st)

    # ---------- Permissions (allow-always patterns, stored outside workspace & scoped per workspace) ----------
    def _workspace_key(self) -> str:
        return os.path.realpath(self.workspace)

    def _load_permissions(self) -> set[str]:
        if not self.permissions_path:
            return set()
        data = _read_json(self.permissions_path, {})
        if not isinstance(data, dict):
            return set()
        by_ws = data.get("by_workspace")
        if isinstance(by_ws, dict):
            return set(by_ws.get(self._workspace_key(), []))
        return set()

    def is_workspace_trusted(self, fingerprint: str | None = None) -> bool:
        if not self.permissions_path:
            return True
        data = _read_json(self.permissions_path, {})
        if not isinstance(data, dict):
            return False
        ws_key = self._workspace_key()
        if fingerprint:
            fps = data.get("trusted_fingerprints")
            return isinstance(fps, dict) and fps.get(ws_key) == fingerprint
        trusted = data.get("trusted_workspaces")
        return isinstance(trusted, list) and ws_key in trusted

    def trust_workspace(self, fingerprint: str | None = None) -> None:
        if not self.permissions_path:
            return
        try:
            os.makedirs(os.path.dirname(self.permissions_path) or ".", exist_ok=True)
            data = _read_json(self.permissions_path, {})
            if not isinstance(data, dict):
                data = {}
            ws_key = self._workspace_key()
            trusted = set(data.get("trusted_workspaces") or []) if isinstance(data.get("trusted_workspaces"), list) else set()
            trusted.add(ws_key)
            data["trusted_workspaces"] = sorted(trusted)
            if fingerprint:
                fps = data.get("trusted_fingerprints") if isinstance(data.get("trusted_fingerprints"), dict) else {}
                fps[ws_key] = fingerprint
                data["trusted_fingerprints"] = fps
            _write_json_atomic(self.permissions_path, data)
        except OSError:
            pass

    def allow_pattern(self, pattern: str) -> None:
        self.allowed_patterns.add(pattern)
        if not self.permissions_path:
            return
        try:
            os.makedirs(os.path.dirname(self.permissions_path) or ".", exist_ok=True)
            data = _read_json(self.permissions_path, {})
            if not isinstance(data, dict):
                data = {}
            by_ws = data.get("by_workspace") if isinstance(data.get("by_workspace"), dict) else {}
            by_ws[self._workspace_key()] = sorted(self.allowed_patterns)
            data["by_workspace"] = by_ws
            _write_json_atomic(self.permissions_path, data)
        except OSError:
            pass  # e.g., read-only config mount in sandbox; keep in-memory for this session

    # ---------- Per-turn snapshots for /undo ----------
    def begin_turn_snapshot(self, turn_id: int) -> None:
        base = os.path.join(self.backups_root, f"{self.session_id}_t{turn_id:04d}")
        bdir = base
        existing = {s.backup_dir for s in self.snapshots}
        seq = 2
        while bdir in existing or os.path.exists(bdir):
            bdir = f"{base}_{seq}"
            seq += 1
        self._active_snapshot = TurnSnapshot(turn_id=turn_id, backup_dir=bdir)

    def backup_before_write(self, abs_path: str) -> None:
        snap = self._active_snapshot
        if snap is None:
            return
        if abs_path in snap.modified_backups or abs_path in snap.created_files:
            return
        if os.path.islink(abs_path):
            return  # do not follow or back up symlink targets
        if os.path.lexists(abs_path):
            os.makedirs(snap.backup_dir, exist_ok=True)
            safe_name = f"{len(snap.modified_backups):03d}_{os.path.basename(abs_path)}.bak"
            dest = os.path.join(snap.backup_dir, safe_name)
            shutil.copy2(abs_path, dest)
            snap.modified_backups[abs_path] = dest
        else:
            snap.created_files.append(abs_path)
            self.session_created_files.add(abs_path)

    def finish_turn_snapshot(self) -> None:
        snap = self._active_snapshot
        if snap and (snap.modified_backups or snap.created_files):
            self.snapshots.append(snap)
        self._active_snapshot = None

    def undo_last_turn(self) -> tuple[bool, str]:
        if not self.snapshots:
            return False, "Nothing to undo in this session."
        snap = self.snapshots.pop()
        restored, removed = [], []
        for orig, bak in snap.modified_backups.items():
            if os.path.islink(orig) or not is_within_dir(self.workspace, orig):
                continue
            if os.path.isfile(bak):
                os.makedirs(os.path.dirname(orig), exist_ok=True)
                shutil.copy2(bak, orig)
                restored.append(os.path.relpath(orig, self.workspace))
        for created in snap.created_files:
            if not os.path.islink(created) and os.path.isfile(created) and is_within_dir(self.workspace, created):
                os.remove(created)
                removed.append(os.path.relpath(created, self.workspace))
            self.session_created_files.discard(created)
        if os.path.isdir(snap.backup_dir):
            shutil.rmtree(snap.backup_dir, ignore_errors=True)
        return True, f"Undid turn {snap.turn_id}: restored {restored or 'none'}, removed {removed or 'none'}."

    # ---------- Session JSONL logging & /resume (feeds future SFT/DPO!) ----------
    def log_message(self, message: dict, meta: dict | None = None) -> None:
        rec = {"ts": _now_iso(), "session": self.session_id, "message": message}
        if meta:
            rec["meta"] = meta
        with open(self.session_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _first_user_preview(self, session_id: str, max_chars: int = 44) -> str:
        path = os.path.join(self.sessions_dir, f"{session_id}.jsonl")
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    msg = rec.get("message") or {}
                    if msg.get("role") == "user" and msg.get("content"):
                        txt = " ".join(str(msg["content"]).split())
                        if txt.startswith("[Fresh session handover"):
                            continue
                        return txt[:max_chars] + ("…" if len(txt) > max_chars else "")
        except (OSError, ValueError):
            pass
        return ""

    def list_sessions(self) -> list[str]:
        if not os.path.isdir(self.sessions_dir):
            return []
        files = sorted(f[:-6] for f in os.listdir(self.sessions_dir) if f.endswith(".jsonl"))
        return [sid for sid in files if self._first_user_preview(sid) or os.path.getsize(os.path.join(self.sessions_dir, f"{sid}.jsonl")) > 100]

    def load_session_titles(self) -> dict[str, str]:
        data = _read_json(self.session_index_path, {})
        return data if isinstance(data, dict) else {}

    def save_session_title(self, title: str, session_id: str | None = None) -> str:
        sid = session_id or self.session_id
        clean = " ".join(str(title or "").replace('"', "").replace("'", "").splitlines()).strip(" .:-")
        if len(clean) > 48:
            clean = clean[:48].rstrip()
        if not clean:
            return ""
        titles = self.load_session_titles()
        titles[sid] = clean
        _write_json_atomic(self.session_index_path, titles)
        return clean

    def list_sessions_with_titles(self) -> list[tuple[str, str]]:
        """Return [(session_id, title), ...] newest first (falls back to first user prompt)."""
        titles = self.load_session_titles()
        out: list[tuple[str, str]] = []
        for sid in reversed(self.list_sessions()):
            out.append((sid, titles.get(sid) or self._first_user_preview(sid)))
        return out

    def _session_file_path(self, session_id: str) -> str:
        sid = (session_id or "").strip()
        if not sid or ".." in sid or not _SESSION_ID_RX.match(sid):
            raise FileNotFoundError(f"Invalid session id: {session_id}")
        fp = os.path.realpath(os.path.join(self.sessions_dir, f"{sid}.jsonl"))
        if not is_within_dir(self.sessions_dir, fp):
            raise FileNotFoundError(f"Invalid session id: {session_id}")
        return fp

    def resolve_session_id(self, query: str) -> str:
        q = (query or "").strip()
        if not q:
            return ""
        sessions = self.list_sessions()
        if q in sessions:
            return q
        ql = q.lower()
        titles = self.load_session_titles()
        matches = [sid for sid in reversed(sessions) if ql in sid.lower() or ql in titles.get(sid, "").lower()]
        if matches:
            return matches[0]
        return ""

    def load_session_messages(self, session_id: str) -> list[dict]:
        path = self._session_file_path(session_id)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Session not found: {session_id}")
        msgs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "message" in rec:
                    msgs.append(rec["message"])
        return msgs
