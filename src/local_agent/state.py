"""Persistent state, per-turn undo snapshots, and OpenAI-format JSONL session logs."""
from dataclasses import dataclass, field
import datetime
import json
import os
import shutil
import uuid


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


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
    def __init__(self, workspace: str, state_dir_name: str = ".agent_state", session_id: str | None = None):
        self.workspace = os.path.abspath(workspace)
        self.root = os.path.join(self.workspace, state_dir_name)
        self.sessions_dir = os.path.join(self.root, "sessions")
        self.backups_root = os.path.join(self.root, "backups")
        self.task_state_path = os.path.join(self.root, "task_state.json")
        self.permissions_path = os.path.join(self.root, "permissions.json")
        os.makedirs(self.sessions_dir, exist_ok=True)
        os.makedirs(self.backups_root, exist_ok=True)

        self.session_id = session_id or f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.session_path = os.path.join(self.sessions_dir, f"{self.session_id}.jsonl")
        self.snapshots: list[TurnSnapshot] = []
        self._active_snapshot: TurnSnapshot | None = None
        self.session_created_files: set[str] = set()
        self.allowed_patterns: set[str] = self._load_permissions()

    def new_session(self) -> str:
        """Start a fresh session JSONL log while keeping the previous session on disk."""
        prev = self.session_id
        self.session_id = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.session_path = os.path.join(self.sessions_dir, f"{self.session_id}.jsonl")
        self.snapshots = []
        self._active_snapshot = None
        self.session_created_files = set()
        return prev

    # ---------- Task state (structured handover, fights context rot) ----------
    def load_task_state(self) -> dict:
        if os.path.exists(self.task_state_path):
            try:
                with open(self.task_state_path, encoding="utf-8") as f:
                    data = json.load(f)
                base = default_task_state()
                base.update(data if isinstance(data, dict) else {})
                return base
            except (ValueError, OSError):
                pass
        return default_task_state()

    def save_task_state(self, state: dict) -> None:
        state = dict(state)
        state["updated_at"] = _now_iso()
        tmp = self.task_state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.task_state_path)

    def record_file_touched(self, abs_path: str) -> None:
        st = self.load_task_state()
        rel = os.path.relpath(abs_path, self.workspace)
        if rel not in st["files_touched"]:
            st["files_touched"].append(rel)
            st["files_touched"] = st["files_touched"][-30:]
            self.save_task_state(st)

    # ---------- Permissions (allow-always patterns) ----------
    def _load_permissions(self) -> set[str]:
        if os.path.exists(self.permissions_path):
            try:
                with open(self.permissions_path, encoding="utf-8") as f:
                    data = json.load(f)
                return set(data.get("allowed_patterns", []))
            except (ValueError, OSError):
                pass
        return set()

    def allow_pattern(self, pattern: str) -> None:
        self.allowed_patterns.add(pattern)
        tmp = self.permissions_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"allowed_patterns": sorted(self.allowed_patterns)}, f, indent=2)
        os.replace(tmp, self.permissions_path)

    # ---------- Per-turn snapshots for /undo ----------
    def begin_turn_snapshot(self, turn_id: int) -> None:
        bdir = os.path.join(self.backups_root, f"{self.session_id}_t{turn_id:04d}")
        self._active_snapshot = TurnSnapshot(turn_id=turn_id, backup_dir=bdir)

    def backup_before_write(self, abs_path: str) -> None:
        snap = self._active_snapshot
        if snap is None:
            return
        if abs_path in snap.modified_backups or abs_path in snap.created_files:
            return
        if os.path.exists(abs_path):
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
            if os.path.exists(bak):
                os.makedirs(os.path.dirname(orig), exist_ok=True)
                shutil.copy2(bak, orig)
                restored.append(os.path.relpath(orig, self.workspace))
        for created in snap.created_files:
            if os.path.exists(created):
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

    def list_sessions(self) -> list[str]:
        if not os.path.isdir(self.sessions_dir):
            return []
        files = sorted(f[:-6] for f in os.listdir(self.sessions_dir) if f.endswith(".jsonl"))
        return files

    def load_session_messages(self, session_id: str) -> list[dict]:
        path = os.path.join(self.sessions_dir, f"{session_id}.jsonl")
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
