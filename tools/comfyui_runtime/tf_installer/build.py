import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .archive import extract_archive, verify_hash
from .network import download
from .pins import InstallError, MAX_SOURCE_BYTES, MAX_SOURCE_EXTRACTED_BYTES, SOURCE_REVISION, SOURCE_PATCH_SHA256, SOURCE_ROOT, SOURCE_SHA256, SOURCE_URL, ZIG_VERSION

MAX_LOG_BYTES = 64 * 1024 * 1024


def host_platform(backend):
    architecture = platform.machine().lower()
    aliases = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
    if platform.system() != "Linux" or architecture not in aliases or backend != "cuda":
        raise InstallError("Media companions currently support Linux x86_64/aarch64 with CUDA only. No files were downloaded or built.")
    return "linux-" + aliases[architecture]


def executable(value, name):
    selected = value or shutil.which(name)
    if not selected:
        raise InstallError(f"{name} was not found; supply its executable path.")
    try:
        path = Path(selected).expanduser().resolve(strict=True)
    except (OSError, TypeError, ValueError) as error:
        raise InstallError(f"{name} executable path could not be resolved.") from error
    if not path.is_file() or not os.access(path, os.X_OK):
        raise InstallError(f"{name} is not an executable file.")
    return str(path)


def _positive_timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise InstallError("Command timeout must be a positive finite number.")
    try:
        value = float(timeout)
    except OverflowError as error:
        raise InstallError("Command timeout must be a positive finite number.") from error
    if not math.isfinite(value) or value <= 0:
        raise InstallError("Command timeout must be a positive finite number.")
    return value


def stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired as error:
        raise InstallError("Could not stop the installation subprocess group after SIGKILL.") from error


def run_command(arguments, cwd, log, timeout=3600, expected=0, environment=None):
    if not isinstance(arguments, (list, tuple)) or not arguments or any(not isinstance(arg, str) or not arg for arg in arguments):
        raise InstallError("Command arguments must be a non-empty sequence of strings.")
    timeout = _positive_timeout(timeout)
    if type(expected) is not int:
        raise InstallError("Expected exit code must be an integer.")
    log = Path(log)
    environment = None if environment is None else {**os.environ, **environment}
    with log.open("wb") as output:
        try:
            process = subprocess.Popen(arguments, cwd=cwd, env=environment, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            raise InstallError(f"Could not start {Path(arguments[0]).name}: {error}") from error
        deadline = time.monotonic() + timeout
        failed = False
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline or log.stat().st_size > MAX_LOG_BYTES:
                    raise InstallError(f"{Path(arguments[0]).name} exceeded its time or log-size limit.")
                time.sleep(0.1)
            if log.stat().st_size > MAX_LOG_BYTES:
                raise InstallError(f"{Path(arguments[0]).name} exceeded its time or log-size limit.")
            if process.returncode != expected:
                with log.open("rb") as source:
                    source.seek(max(0, log.stat().st_size - 8192))
                    detail = source.read().decode("utf-8", "replace")
                raise InstallError(f"{Path(arguments[0]).name} exited {process.returncode}:\n{detail}")
        except BaseException:
            failed = True
            raise
        finally:
            try:
                stop_process_group(process)
            except (OSError, InstallError) as error:
                if not failed:
                    raise
                print(f"TensorFold subprocess cleanup failed: {error}", file=sys.stderr)
    with log.open("rb") as source:
        text = source.read(65536).decode("utf-8", "replace").strip()
    return text + ("\n[output truncated]" if log.stat().st_size > 65536 else "")


def check_toolchain(zig, nvcc, work, run=run_command):
    zig = executable(zig, "zig")
    nvcc = executable(nvcc, "nvcc")
    actual = run([zig, "version"], work, work / "zig-version.log", timeout=15)
    if actual != ZIG_VERSION:
        raise InstallError(f"Pinned media source requires Zig {ZIG_VERSION}, found {actual!r}.")
    run([nvcc, "--version"], work, work / "nvcc-version.log", timeout=15)
    return zig, nvcc


def prepare_source(work, checkout=None, archive=None, fetch=download, run=run_command):
    if checkout and archive:
        raise InstallError("Select only one of --source-checkout and --source-archive.")
    if checkout:
        try:
            path = Path(checkout).expanduser().resolve(strict=True)
        except (OSError, TypeError, ValueError) as error:
            raise InstallError("Source checkout path could not be resolved.") from error
        if not path.is_dir():
            raise InstallError("Source checkout must be an existing directory.")
        git = executable(None, "git")
        bare = work / "source-bare.git"
        if bare.exists():
            shutil.rmtree(bare)
        run([git, "init", "--bare", "-q", str(bare)], work, work / "source-init.log", timeout=15)
        bare_git = [git, "--no-replace-objects", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-C", str(bare)]
        run(
            bare_git + ["-c", "fetch.fsckObjects=true", "-c", "transfer.fsckObjects=true",
                        "fetch", "--no-tags", "--no-recurse-submodules", "--depth=1", path.as_uri(), "HEAD"],
            work, work / "source-fetch.log", timeout=120,
        )
        run(bare_git + ["update-ref", "--no-deref", "HEAD", "FETCH_HEAD"], work, work / "source-ref.log", timeout=15)
        revision = run(bare_git + ["rev-parse", "HEAD"], work, work / "source-head.log", timeout=15)
        index_env = {"GIT_INDEX_FILE": str(work / "source-check.index")}
        run(bare_git + ["read-tree", "HEAD"], work, work / "source-read-tree.log", timeout=30, environment=index_env)
        dirty = run(
            [git, "--no-replace-objects", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
             f"--git-dir={bare}", f"--work-tree={path}", "status", "--porcelain=v1", "--untracked-files=all"],
            work, work / "source-status.log", timeout=30, environment=index_env,
        )
        if revision != SOURCE_REVISION or dirty:
            raise InstallError(f"Source checkout must be clean and exactly {SOURCE_REVISION}.")
        source_archive = work / "source.tar"
        run(
            bare_git + ["archive", "--format=tar", f"--prefix={SOURCE_ROOT}/", f"--output={source_archive}", "HEAD"],
            work, work / "source-archive.log", timeout=120,
        )
    else:
        if archive:
            try:
                source_archive = Path(archive).expanduser().resolve(strict=True)
            except (OSError, TypeError, ValueError) as error:
                raise InstallError("Pinned source archive path could not be resolved.") from error
        else:
            source_archive = fetch(SOURCE_URL, work / "source.tar.gz", MAX_SOURCE_BYTES)
        if not source_archive.is_file() or source_archive.stat().st_size > MAX_SOURCE_BYTES:
            raise InstallError("Pinned source archive is missing or too large.")
        verify_hash(source_archive, SOURCE_SHA256)
    source, _ = extract_archive(source_archive, work / "source-unpacked", SOURCE_ROOT, MAX_SOURCE_EXTRACTED_BYTES)
    zig_file = source / ".zig-version"
    if zig_file.is_symlink() or not zig_file.is_file():
        raise InstallError("Source .zig-version is missing or unsafe.")
    try:
        zig_text = zig_file.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as error:
        raise InstallError("Source .zig-version could not be read as ASCII.") from error
    if zig_text != ZIG_VERSION:
        raise InstallError("Source .zig-version differs from the reviewed toolchain pin.")
    return source


def apply_media_patch(source, work, run=run_command):
    try:
        source_patch = Path(__file__).with_name("moss-comfy.patch").resolve(strict=True)
    except OSError as error:
        raise InstallError("Bundled media source patch is missing.") from error
    verify_hash(source_patch, SOURCE_PATCH_SHA256)
    git = executable(None, "git")
    environment = {"GIT_CEILING_DIRECTORIES": str(source.parent.resolve())}
    run([git, "apply", "--check", str(source_patch)], source, work / "media-patch-check.log", timeout=30, environment=environment)
    run([git, "apply", str(source_patch)], source, work / "media-patch.log", timeout=30, environment=environment)


def build_media(source, work, candidate, zig, nvcc, run=run_command):
    apply_media_patch(source, work, run)
    prefix = work / "built"
    options = ["-j2", f"-Dnvcc={nvcc}", "-Dsm=121", "--prefix", str(prefix), "--cache-dir", str(work / "zig-cache")]
    environment = {"ZIG_GLOBAL_CACHE_DIR": str(work / "zig-global-cache")}
    run([zig, "build", "moss-image-cuda", *options], source, work / "moss-build.log", timeout=7200, environment=environment)
    origin = prefix / "bin/tf-moss-image"
    target = candidate / "media/bin/tf-moss-image"
    if origin.is_symlink() or not origin.is_file() or origin.stat().st_size == 0:
        raise InstallError("Build did not produce a regular MOSS companion.")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(origin, target)
    target.chmod(0o755)
    usage = run([str(target)], work, work / "moss-probe.log", timeout=20, expected=2)
    if "tf-moss-image TRANSFORMER_DIR CASE OUT_DIR" not in usage:
        raise InstallError("MOSS companion does not expose the reviewed invocation contract.")
    return {"moss": target}
