import subprocess
from pathlib import Path

import pytest

from tensorfold_web import tooleval


def executable(tmp_path, name):
    path = tmp_path / name
    path.write_text("stand-in executable")
    path.chmod(0o755)
    return path


def symlink_or_skip(link, target, **kwargs):
    try:
        link.symlink_to(target, **kwargs)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable on this host")


@pytest.mark.parametrize("location", ["environment", "candidate", "symlink"])
def test_search_skips_executable_directories_and_uses_a_file(tmp_path, monkeypatch, location):
    directory = tmp_path / "directory"
    directory.mkdir(mode=0o755)
    wrong = directory
    if location == "symlink":
        wrong = tmp_path / "directory-link"
        symlink_or_skip(wrong, directory, target_is_directory=True)
    good = executable(tmp_path, "tool-eval-bench")
    monkeypatch.setattr(tooleval.shutil, "which", lambda name: None)
    monkeypatch.setenv("TOOL_EVAL_BENCH", str(wrong) if location != "candidate" else "")
    monkeypatch.setattr(tooleval, "CANDIDATES", (str(wrong), str(good)))
    assert tooleval.find() == str(good)


def test_directory_only_search_reports_the_tool_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(tooleval.shutil, "which", lambda name: None)
    monkeypatch.setenv("TOOL_EVAL_BENCH", str(tmp_path))
    monkeypatch.setattr(tooleval, "CANDIDATES", (str(tmp_path),))
    assert tooleval.find() is None


@pytest.mark.parametrize("linked", [False, True], ids=["regular", "symlink"])
def test_executable_files_and_file_symlinks_are_still_found(tmp_path, monkeypatch, linked):
    good = executable(tmp_path, "tool")
    if linked:
        link = tmp_path / "tool-link"
        symlink_or_skip(link, good)
        good = link
    monkeypatch.setenv("TOOL_EVAL_BENCH", str(good))
    monkeypatch.setattr(tooleval.shutil, "which", lambda name: None)
    monkeypatch.setattr(tooleval, "CANDIDATES", ())
    assert tooleval.find() == str(good)


def test_uv_fallback_also_skips_directories(tmp_path, monkeypatch):
    directory = tmp_path / "directory"
    directory.mkdir(mode=0o755)
    good = executable(tmp_path, "uv")
    monkeypatch.setattr(tooleval.shutil, "which", lambda name: None)
    monkeypatch.setattr(tooleval, "UV_CANDIDATES", (str(directory), str(good)))
    monkeypatch.setattr(tooleval, "find", lambda: "tool-eval-bench")
    monkeypatch.setattr(tooleval, "version", lambda exe: tooleval.VERSION)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    assert tooleval.install(run)["version"] == tooleval.VERSION
    assert calls == [[str(good), "tool", "install", f"tool-eval-bench=={tooleval.VERSION}"]]


def test_uv_directory_alone_does_not_start_an_install(tmp_path, monkeypatch):
    monkeypatch.setattr(tooleval.shutil, "which", lambda name: None)
    monkeypatch.setattr(tooleval, "UV_CANDIDATES", (str(tmp_path),))
    calls = []
    with pytest.raises(RuntimeError, match="uv is needed"):
        tooleval.install(lambda *args, **kwargs: calls.append(args))
    assert calls == []


@pytest.mark.parametrize("failure", [OSError, NotImplementedError])
@pytest.mark.parametrize("kind", ["directory", "file"])
def test_unsupported_symlink_cases_skip_cleanly(tmp_path, monkeypatch, failure, kind):
    def unavailable(*args, **kwargs):
        raise failure("symlinks unavailable")

    monkeypatch.setattr(Path, "symlink_to", unavailable)
    with pytest.raises(pytest.skip.Exception, match="symlink creation is unavailable"):
        if kind == "directory":
            test_search_skips_executable_directories_and_uses_a_file(tmp_path, monkeypatch, "symlink")
        else:
            test_executable_files_and_file_symlinks_are_still_found(tmp_path, monkeypatch, True)
