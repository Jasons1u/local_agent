"""Lightweight background shell job manager (stdout/stderr persisted to disk)."""
import atexit
from dataclasses import dataclass
import os
import signal
import subprocess
import time
import uuid

from .context import prune_dir

_SAFE_ENV_KEYS = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM",
    "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR",
    "XDG_RUNTIME_DIR", "DISPLAY", "WAYLAND_DISPLAY",
    "VIRTUAL_ENV", "PYTHONPATH", "PWD", "SHLVL",
)


def safe_subprocess_env() -> dict[str, str]:
    """Return a minimal allowlisted environment so secrets/tokens do not leak into shell tools."""
    return {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}


@dataclass
class BgJob:
    job_id: str
    command: str
    pid: int
    log_path: str
    started_at: float
    proc: subprocess.Popen


class JobManager:
    def __init__(self, logs_dir: str, workspace: str, max_logs: int = 40, max_total_bytes: int = 20 * 1024 * 1024):
        self.logs_dir = logs_dir
        self.workspace = workspace
        self.max_logs = max_logs
        self.max_total_bytes = max_total_bytes
        os.makedirs(self.logs_dir, exist_ok=True)
        self.jobs: dict[str, BgJob] = {}
        atexit.register(self.shutdown)

    def _prune_logs(self) -> None:
        active = {j.log_path for j in self.jobs.values() if j.proc.poll() is None}
        prune_dir(self.logs_dir, ".log", self.max_logs, self.max_total_bytes, protected=active)

    def start(self, command: str, popen_args: list[str] | None = None) -> BgJob:
        self._prune_logs()
        jid = uuid.uuid4().hex[:8]
        log_path = os.path.join(self.logs_dir, f"{jid}.log")
        log_f = open(log_path, "w", encoding="utf-8", errors="replace")
        try:
            proc = subprocess.Popen(
                popen_args if popen_args is not None else command,
                shell=(popen_args is None),
                cwd=self.workspace,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=safe_subprocess_env(),
                start_new_session=True,
            )
        finally:
            log_f.close()  # child inherits fd
        job = BgJob(job_id=jid, command=command, pid=proc.pid, log_path=log_path, started_at=time.time(), proc=proc)
        self.jobs[jid] = job
        return job

    def _status_str(self, job: BgJob) -> str:
        rc = job.proc.poll()
        return "running" if rc is None else f"exit {rc}"

    def tail(self, job_id: str, max_chars: int = 2500) -> str:
        job = self.jobs.get(job_id)
        if not job:
            return f"Error: unknown job_id '{job_id}'."
        st = self._status_str(job)
        elapsed = round(time.time() - job.started_at, 1)
        read_bytes = max_chars * 4 + 256
        truncated_bytes = 0
        try:
            with open(job.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                if size > read_bytes:
                    truncated_bytes = size - read_bytes
                    f.seek(truncated_bytes)
                else:
                    f.seek(0)
                txt = f.read(read_bytes).decode("utf-8", errors="replace")
        except OSError:
            txt = ""
        omitted = truncated_bytes + max(0, len(txt) - max_chars)
        txt = txt[-max_chars:]
        if omitted > 0:
            txt = f"... [truncated {omitted} chars] ...\n" + txt
        body = txt.strip() or "(no output yet)"
        return f"Job {job_id} [{st}, {elapsed}s] cmd={job.command[:80]}\n{body}"

    def kill(self, job_id: str) -> str:
        job = self.jobs.get(job_id)
        if not job:
            return f"Error: unknown job_id '{job_id}'."
        if job.proc.poll() is not None:
            return f"Job {job_id} already finished ({self._status_str(job)})."
        try:
            os.killpg(os.getpgid(job.proc.pid), signal.SIGTERM)
        except OSError:
            job.proc.terminate()
        try:
            job.proc.wait(timeout=0.2)
            return f"Terminated job {job_id} (pid {job.pid})."
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(job.proc.pid), signal.SIGKILL)
            except OSError:
                job.proc.kill()
            return f"Killed job {job_id} (pid {job.pid}) with SIGKILL after SIGTERM timeout."

    def shutdown(self) -> None:
        for jid, job in list(self.jobs.items()):
            if job.proc.poll() is None:
                try:
                    self.kill(jid)
                except OSError:
                    pass

    def list_jobs(self) -> list[dict]:
        rows = []
        for jid, job in self.jobs.items():
            rows.append({
                "job_id": jid,
                "status": self._status_str(job),
                "pid": job.pid,
                "elapsed_s": round(time.time() - job.started_at, 1),
                "command": job.command[:80],
            })
        return rows
