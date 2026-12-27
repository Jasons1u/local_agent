"""Lazy ephemeral QEMU/KVM Netbox VM for quarantined network/download/testing tasks.

Runs with NO host workspace mounted, a hard-capped thin qcow2 overlay off base.qcow2,
and deletes the overlay automatically on stop() or process exit.

Note: Default QEMU user-mode networking (slirp) allows outbound internet and can reach
host loopback via 10.0.2.2 unless blocked externally (e.g., host firewall or slirp4netns).
"""
import atexit
import hashlib
import os
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time

from .context import truncate_middle

_DEFAULT_VM_DIR = os.path.expanduser("~/.local/share/local_agent/vm")
_MAX_COPY_BYTES = 25 * 1024 * 1024
_NETBOX_STREAM_CAP_BYTES = 512 * 1024


def _drain_bounded(stream, sink: list[bytes], cap: int = _NETBOX_STREAM_CAP_BYTES) -> None:
    """Drain SSH stdout/stderr without letting huge output exhaust host RAM."""
    head = bytearray()
    tail = bytearray()
    half = max(1, cap // 2)
    omitted = 0
    try:
        while True:
            chunk = stream.read(16384)
            if not chunk:
                break
            if len(head) < half:
                need = half - len(head)
                head.extend(chunk[:need])
                rest = chunk[need:]
            else:
                rest = chunk
            if rest:
                omitted += max(0, len(tail) + len(rest) - half)
                tail.extend(rest)
                if len(tail) > half:
                    del tail[:-half]
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    if omitted > 0:
        marker = f"\n\n... [stream truncated {omitted} bytes] ...\n\n".encode("utf-8")
        sink.append(bytes(head) + marker + bytes(tail))
    else:
        sink.append(bytes(head) + bytes(tail))


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _dir_size_mb(path: str) -> float:
    total = 0
    try:
        for r, _, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(r, fn))
                except OSError:
                    pass
    except OSError:
        pass
    return total / (1024 * 1024)


class NetboxVM:
    def __init__(
        self,
        vm_dir: str | None = None,
        ram_mb: int = 1024,
        cpus: int = 2,
        disk_cap: str = "10G",
        max_copy_bytes: int = _MAX_COPY_BYTES,
        boot_timeout_s: float = 45.0,
    ):
        self.vm_dir = vm_dir or os.environ.get("LOCAL_AGENT_VM_DIR") or _DEFAULT_VM_DIR
        self.base_img = os.path.join(self.vm_dir, "base.qcow2")
        self.ssh_key = os.path.join(self.vm_dir, "id_ed25519")
        self.runs_dir = os.path.join(self.vm_dir, "runs")
        self.ram_mb = int(ram_mb)
        self.cpus = int(cpus)
        self.disk_cap = str(disk_cap)
        self.max_copy_bytes = int(max_copy_bytes)
        self.boot_timeout_s = float(boot_timeout_s)

        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._run_dir: str | None = None
        self._overlay: str | None = None
        self._known_hosts: str | None = None
        self._serial_log: str | None = None
        self._ssh_port: int | None = None
        atexit.register(self._atexit_stop)

    def available(self) -> bool:
        """Return True if QEMU/KVM binaries, /dev/kvm, and provisioned base image are ready."""
        for tool in ("qemu-system-x86_64", "qemu-img", "ssh"):
            if not shutil.which(tool):
                return False
        if not (os.path.isfile(self.base_img) and os.path.isfile(self.ssh_key)):
            return False
        return os.access("/dev/kvm", os.R_OK | os.W_OK)

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def state_label(self) -> str:
        if self.is_running():
            return "running"
        return "ready" if self.available() else "off"

    def prune_stale_runs(self) -> int:
        if not os.path.isdir(self.runs_dir):
            return 0
        removed = 0
        for name in os.listdir(self.runs_dir):
            if not name.startswith("netbox."):
                continue
            d = os.path.join(self.runs_dir, name)
            if not os.path.isdir(d) or d == self._run_dir:
                continue
            pid_file = os.path.join(d, "qemu.pid")
            alive = False
            if os.path.isfile(pid_file):
                try:
                    with open(pid_file, encoding="utf-8") as f:
                        alive = _pid_alive(int(f.read().strip()))
                except (OSError, ValueError):
                    alive = False
            if not alive:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        return removed

    def _ssh_opts(self) -> list[str]:
        return [
            "-i", self.ssh_key,
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={self._known_hosts}",
            "-o", "LogLevel=ERROR",
            "-o", "ConnectTimeout=2",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
            "-p", str(self._ssh_port),
        ]

    def _ensure_started_locked(self) -> None:
        if self.is_running():
            return
        if not self.available():
            raise RuntimeError(
                "Netbox VM is not set up. Install qemu-system-x86 qemu-utils cloud-image-utils curl openssh-client "
                "and run: ./scripts/local-agent-vm --setup"
            )
        self.prune_stale_runs()
        os.makedirs(self.runs_dir, exist_ok=True)
        run_dir = tempfile.mkdtemp(prefix="netbox.", dir=self.runs_dir)
        overlay = os.path.join(run_dir, "overlay.qcow2")
        pid_file = os.path.join(run_dir, "qemu.pid")
        known_hosts = os.path.join(run_dir, "known_hosts")
        serial_log = os.path.join(run_dir, "serial.log")
        ssh_port = _pick_free_port()

        try:
            subprocess.run(
                ["qemu-img", "create", "-f", "qcow2", "-b", self.base_img, "-F", "qcow2", overlay, self.disk_cap],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            cmd = [
                "qemu-system-x86_64",
                "-enable-kvm",
                "-cpu", "host",
                "-smp", str(self.cpus),
                "-m", str(self.ram_mb),
                "-display", "none",
                "-serial", f"file:{serial_log}",
                "-pidfile", pid_file,
                "-drive", f"file={overlay},if=virtio,format=qcow2,cache=writeback",
                "-netdev", f"user,id=net0,hostfwd=tcp:127.0.0.1:{ssh_port}-:22",
                "-device", "virtio-net-pci,netdev=net0",
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise

        self._proc = proc
        self._run_dir = run_dir
        self._overlay = overlay
        self._known_hosts = known_hosts
        self._serial_log = serial_log
        self._ssh_port = ssh_port

        deadline = time.monotonic() + self.boot_timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = ""
                try:
                    with open(serial_log, encoding="utf-8", errors="replace") as f:
                        tail = f.read()[-800:]
                except OSError:
                    pass
                self._stop_locked()
                raise RuntimeError(f"Netbox QEMU exited unexpectedly.\n{tail}")
            try:
                res = subprocess.run(
                    ["ssh", *self._ssh_opts(), "agent@127.0.0.1", "true"],
                    capture_output=True,
                    timeout=5,
                )
                if res.returncode == 0:
                    return
            except (OSError, subprocess.SubprocessError):
                pass
            time.sleep(0.5)

        self._stop_locked()
        raise RuntimeError(f"Timed out waiting for Netbox VM SSH after {self.boot_timeout_s:.0f}s.")

    def ensure_started(self) -> None:
        """Start the Netbox VM lazily if it is not already running."""
        with self._lock:
            self._ensure_started_locked()

    def run(self, command: str, timeout_s: int = 120, max_output_chars: int = 14000) -> str:
        cmd = str(command or "").strip()
        if not cmd:
            return "Error: empty netbox command."
        with self._lock:
            try:
                self._ensure_started_locked()
            except RuntimeError as e:
                return f"Error: {e}"
            try:
                proc = subprocess.Popen(
                    ["ssh", *self._ssh_opts(), "agent@127.0.0.1", cmd],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
            except (OSError, subprocess.SubprocessError) as e:
                return f"Error running netbox command: {e}"
            out_sink: list[bytes] = []
            err_sink: list[bytes] = []
            t_out = threading.Thread(target=_drain_bounded, args=(proc.stdout, out_sink), daemon=True)
            t_err = threading.Thread(target=_drain_bounded, args=(proc.stderr, err_sink), daemon=True)
            t_out.start()
            t_err.start()
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait()
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
                return f"Error: netbox command timed out after {timeout_s}s."
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
        stdout = (out_sink[0] if out_sink else b"").decode("utf-8", errors="replace")
        stderr = (err_sink[0] if err_sink else b"").decode("utf-8", errors="replace")
        out = (stdout or "") + (("\n[stderr]\n" + stderr) if stderr else "")
        out = out.strip()
        header = f"[Quarantined Netbox VM (exit {rc}) — untrusted external content]"
        if not out:
            return f"{header}\n(no output)"
        return f"{header}\n{truncate_middle(out, max_output_chars)}"

    def fetch_url(self, url: str, timeout_s: int = 20, max_output_chars: int = 14000) -> str:
        """Fetch a public http(s) URL inside the quarantined Netbox VM and return extracted text."""
        from .docs import html_to_text, is_public_http_url

        target = str(url or "").strip()
        ok, reason = is_public_http_url(target)
        if not ok:
            return f"Error: {reason}"
        q = shlex.quote(target)
        cmd = (
            f"curl -fsSL --proto '=http,https' --max-redirs 5 --max-time {int(timeout_s)} "
            f"--max-filesize 2000000 -A 'local-agent-docs/1.0' -- {q}"
        )
        raw = self.run(cmd, timeout_s=int(timeout_s) + 10, max_output_chars=max(max_output_chars * 4, 60000))
        if raw.startswith("Error:"):
            return raw
        header, _, body = raw.partition("\n")
        if "<html" in body[:800].lower() or "<body" in body[:2000].lower():
            body = html_to_text(body)
        return f"{header}\n{truncate_middle(body.strip(), max_output_chars)}"

    def inspect_file(self, remote_path: str) -> tuple[bool, str, int, str]:
        """Return (ok, error_or_empty, size_bytes, sha256_hex) for a regular non-symlink file in the Netbox VM."""
        rp = str(remote_path or "").strip()
        if not rp:
            return False, "missing remote_path.", 0, ""
        if not self.is_running():
            return False, "Netbox VM is not running.", 0, ""
        q = shlex.quote(rp)
        probe = (
            f"test -f {q} && test ! -L {q} && "
            f"stat -c %s {q} && sha256sum {q} | awk '{{print $1}}'"
        )
        with self._lock:
            try:
                res = subprocess.run(
                    ["ssh", *self._ssh_opts(), "agent@127.0.0.1", probe],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            except (OSError, subprocess.SubprocessError) as e:
                return False, f"failed to inspect remote file: {e}", 0, ""
        if res.returncode != 0:
            return False, f"remote path '{rp}' is missing, a symlink, or not a regular file.", 0, ""
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        if len(lines) < 2:
            return False, f"unexpected stat output for '{rp}'.", 0, ""
        try:
            size = int(lines[0])
        except ValueError:
            return False, f"invalid file size for '{rp}'.", 0, ""
        digest = lines[1].lower()
        if size > self.max_copy_bytes:
            return False, f"remote file too large ({size} bytes; max {self.max_copy_bytes} bytes).", size, digest
        return True, "", size, digest

    def read_file_bytes(self, remote_path: str, expected_sha256: str = "") -> tuple[bytes, str]:
        """Stream a verified regular file's bytes from the running Netbox VM."""
        ok, err, _, probed_sha = self.inspect_file(remote_path)
        if not ok:
            raise RuntimeError(err)
        want_sha = (expected_sha256 or "").strip().lower()
        if want_sha and probed_sha and probed_sha != want_sha:
            raise RuntimeError("SHA256 changed since approval — aborting copy_out.")
        q = shlex.quote(remote_path.strip())
        with self._lock:
            try:
                res = subprocess.run(
                    ["ssh", *self._ssh_opts(), "agent@127.0.0.1", f"cat -- {q}"],
                    capture_output=True,
                    timeout=60,
                )
            except (OSError, subprocess.SubprocessError) as e:
                raise RuntimeError(f"failed to copy file from Netbox VM: {e}") from e
        if res.returncode != 0:
            raise RuntimeError(f"failed to read remote file ({res.returncode}).")
        data = res.stdout or b""
        if len(data) > self.max_copy_bytes:
            raise RuntimeError(f"file exceeded max size ({self.max_copy_bytes} bytes).")
        actual_sha = hashlib.sha256(data).hexdigest()
        if want_sha and actual_sha != want_sha:
            raise RuntimeError("SHA256 changed since approval — aborting copy_out.")
        if probed_sha and actual_sha != probed_sha:
            raise RuntimeError("SHA256 mismatch while copying file from Netbox VM.")
        return data, actual_sha

    def status(self) -> str:
        state = self.state_label()
        parts = [f"netbox={state}", f"vm_dir={self.vm_dir}"]
        if os.path.isfile(self.base_img):
            parts.append(f"base={os.path.getsize(self.base_img) / (1024 * 1024):.1f}MB")
        else:
            parts.append("base=missing")
        if self.is_running() and self._run_dir:
            parts.append(f"overlay={_dir_size_mb(self._run_dir):.1f}MB (cap {self.disk_cap}, ram {self.ram_mb}MB)")
        return " ".join(parts)

    def _stop_locked(self) -> bool:
        was_running = self.is_running()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=2.0)
        if self._run_dir and os.path.isdir(self._run_dir):
            shutil.rmtree(self._run_dir, ignore_errors=True)
        self._proc = None
        self._run_dir = None
        self._overlay = None
        self._known_hosts = None
        self._serial_log = None
        self._ssh_port = None
        return was_running

    def stop(self) -> str:
        with self._lock:
            was = self._stop_locked()
        return "Stopped Netbox VM and wiped ephemeral overlay." if was else "Netbox VM is not running."

    def _atexit_stop(self) -> None:
        try:
            if self._proc is not None or self._run_dir is not None:
                with self._lock:
                    self._stop_locked()
        except Exception:
            pass
