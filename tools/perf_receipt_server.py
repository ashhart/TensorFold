"""Child-server lifecycle helpers for tools/perf_receipt.py without stdout pipe deadlocks."""
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def read_log_tail(log_file, max_chars=600, max_bytes=4096):
    """Return the final UTF-8 characters of a binary server log file in bounded memory."""
    log_file.flush()
    log_file.seek(0, os.SEEK_END)
    end = log_file.tell()
    log_file.seek(max(0, end - max_bytes))
    return log_file.read(max_bytes).decode("utf-8", errors="replace")[-max_chars:]


def close_log(proc):
    """Close any temporary log file attached to a child server process."""
    log_file = getattr(proc, "_tf_log_file", None)
    if log_file is None:
        return
    try:
        log_file.close()
    finally:
        proc._tf_log_file = None


def _terminate_and_wait(proc):
    """Stop and reap the child while keeping its diagnostic log open."""
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def stop_server(proc):
    """Gracefully terminate a child server process and release its temporary log file."""
    if proc is None:
        return
    try:
        _terminate_and_wait(proc)
    finally:
        close_log(proc)


def start_server(binary, model, port, extra_args, timeout_s=300, poll_s=0.5):
    """Launch tensorfold-native on loopback with file-backed output and wait for /health."""
    cmd = [str(binary), "serve", str(model), "--host", "127.0.0.1", "--port", str(port), "--prompt-cache-gib", "0"]
    cmd.extend(extra_args)
    log_file = tempfile.TemporaryFile(mode="w+b")
    proc = None
    stopped = False
    try:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        proc._tf_log_file = log_file
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                reason = f"server exited early ({proc.returncode})"
                break
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return proc, url
            except (urllib.error.URLError, OSError):
                time.sleep(poll_s)
        else:
            reason = f"server did not become healthy within {timeout_s}s"
        _terminate_and_wait(proc)
        stopped = True
        out = read_log_tail(log_file)
        raise RuntimeError(f"{reason}: {out}")
    except BaseException:
        try:
            if proc is not None and not stopped:
                _terminate_and_wait(proc)
        finally:
            try:
                log_file.close()
            finally:
                if proc is not None:
                    proc._tf_log_file = None
        raise
