"""Lightweight background shell job manager (stdout/stderr persisted to disk)."""
from dataclasses import dataclass
import os
import signal
import subprocess
import time
import uuid


@dataclass
class BgJob:
    job_id: str
    command: str
    pid: int
    log_path: str
    started_at: float
    proc: subprocess.Popen


class JobManager:
    def __init__(self, logs_dir: str, workspace: str):
        self.logs_dir = logs_dir
        self.workspace = workspace
        os.makedirs(self.logs_dir, exist_ok=True)
        self.jobs: dict[str, BgJob] = {}

    def start(self, command: str) -> BgJob:
        jid = uuid.uuid4().hex[:8]
        log_path = os.path.join(self.logs_dir, f"{jid}.log")
        log_f = open(log_path, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            command,
            shell=True,
            cwd=self.workspace,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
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
        try:
            with open(job.log_path, encoding="utf-8", errors="replace") as f:
                txt = f.read()
        except OSError:
            txt = ""
        if len(txt) > max_chars:
            txt = f"... [truncated {len(txt) - max_chars} chars] ...\n" + txt[-max_chars:]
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
        return f"Sent SIGTERM to job {job_id} (pid {job.pid})."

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
