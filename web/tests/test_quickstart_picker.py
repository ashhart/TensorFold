"""Tests for hardware-ranked quick-start model recommendations, CLI commands, and safety guards."""

from __future__ import annotations

import json
import math
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest

from tensorfold_web.quickstart_picker import (
    CODING_AGENTS,
    MAX_NESTING_DEPTH,
    HardwareProfile,
    build_quickstart_plan,
    check_nesting_depth,
    render_quickstart_html,
    sanitize_finite_float,
)


@dataclass
class FakeCatalogEntry:
    """Minimal duck-typed catalog entry matching tensorfold_web.catalog.Entry fields."""

    id: str
    name: str
    tags: list[str]
    backends: list[str]
    size_bytes: int | None = None
    workspace_bytes: int | None = None
    speed_hint: str = "medium"
    installed: bool = False
    revision: str | None = None


class CustomMapping(Mapping):
    """Non-dict Mapping used to verify depth validation covers arbitrary Mapping implementations."""

    def __init__(self, inner: dict):
        self._inner = inner

    def __getitem__(self, key):
        return self._inner[key]

    def __iter__(self):
        return iter(self._inner)

    def __len__(self):
        return len(self._inner)


def _assert_shipped_cli_command(command: str, expected_subcommands: set[str]) -> list[list[str]]:
    segments = [part.strip() for part in command.split("&&")]
    parsed: list[list[str]] = []
    for segment in segments:
        tokens = shlex.split(segment)
        assert len(tokens) >= 3
        assert tokens[0] == "tensorfold"
        assert tokens[1] in expected_subcommands, f"Unsupported subcommand: {tokens[1]}"
        assert tokens[1] != "run"
        parsed.append(tokens)
    return parsed


def test_hardware_ranking_and_shipped_cli_commands_on_48gb_unified_mac():
    plan = build_quickstart_plan(ram_gb=48, backend="mlx", chip="Apple M4 Max", unified_memory=True)
    assert plan.hardware.known_memory is True
    assert plan.hardware.tight_ram is False
    assert plan.hardware.effective_memory_gb == 48.0
    assert plan.best_overall is not None and plan.best_coding is not None and plan.fastest is not None
    assert plan.best_overall.model_id == "TensorFold/Qwen3.8-27B-MLX-4bit"
    assert plan.best_overall.fit_badge == "Fits easily"
    assert plan.best_coding.model_id == "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit"
    assert plan.best_coding.fit_badge == "Fits easily"
    assert plan.fastest.model_id == "mlx-community/Qwen3.5-2B-MLX-4bit"
    assert plan.fastest.fit_badge == "Fits easily"

    # Uninstalled checkpoints emit pull followed by chat using the exact repo ID (and pinned revision on pull).
    assert plan.best_overall.run_command == (
        "tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit && tensorfold chat TensorFold/Qwen3.8-27B-MLX-4bit"
    )
    assert plan.fastest.pull_command == (
        "tensorfold pull mlx-community/Qwen3.5-2B-MLX-4bit@93760be4f1f69842a46bc13dbdc0f19e291392a3"
    )
    assert plan.fastest.chat_command == "tensorfold chat mlx-community/Qwen3.5-2B-MLX-4bit"
    assert plan.fastest.serve_command == "tensorfold serve mlx-community/Qwen3.5-2B-MLX-4bit"
    assert "tensorfold run " not in plan.best_overall.run_command
    assert plan.best_coding.agent_commands == {
        "claude-code": "tensorfold setup claude-code --model TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
        "codex": "tensorfold setup codex --model TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
        "cursor": "tensorfold setup cursor --model TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
        "opencode": "tensorfold setup opencode --model TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
    }

    # Verify generated commands match subcommands actually dispatched by shipped server/CLI sources.
    repo_root = Path(__file__).resolve().parents[2]
    server_main = (repo_root / "zig/src/server/main.zig").read_text(encoding="utf-8")
    cli_zig = (repo_root / "zig/src/cli/cli.zig").read_text(encoding="utf-8")
    setup_zig = (repo_root / "zig/src/cli/setup_agents.zig").read_text(encoding="utf-8")
    assert "\"chat\"" in server_main and "\"serve\"" in server_main
    assert "\"pull\"" in cli_zig and "\"setup\"" in cli_zig
    assert "\"--model\"" in setup_zig
    for pick in (plan.best_overall, plan.best_coding, plan.fastest):
        _assert_shipped_cli_command(pick.run_command, {"pull", "chat"})
        _assert_shipped_cli_command(pick.serve_command, {"serve"})
        for slug, cmd in pick.agent_commands.items():
            tokens = _assert_shipped_cli_command(cmd, {"setup"})[0]
            assert tokens == ["tensorfold", "setup", slug, "--model", pick.model_id]


def test_installed_checkpoint_emits_direct_chat_without_pull():
    plan = build_quickstart_plan(
        ram_gb=24,
        backend="mlx",
        chip="Apple M4",
        unified_memory=True,
        catalog=[
            FakeCatalogEntry(
                id="mlx-community/Qwen3.5-2B-MLX-4bit",
                name="Qwen3.5-2B",
                tags=["chat", "code", "fast"],
                backends=["mlx", "cuda"],
                size_bytes=2 * 1024**3,
                workspace_bytes=1 * 1024**3,
                speed_hint="fastest",
                installed=True,
            ),
        ],
    )
    assert plan.best_overall is not None
    assert plan.best_overall.run_command == "tensorfold chat mlx-community/Qwen3.5-2B-MLX-4bit"


def test_tight_ram_under_16gb_recommends_compact_model_with_notice():
    plan = build_quickstart_plan(ram_gb=8, backend="mlx", chip="Apple M2", unified_memory=True)
    assert plan.hardware.tight_ram is True
    assert any("16 GB" in notice for notice in plan.notices)
    assert plan.best_overall is not None
    assert plan.best_overall.alias == "qwen3.5-2b"
    assert plan.best_overall.fit_badge == "Fits easily"
    large = next(item for item in plan.ranked if item.alias == "qwen3.8-27b")
    assert large.fit_level == "needs_more_ram"
    assert large.needs_ram_gb is not None and large.needs_ram_gb >= 32


def test_discrete_cuda_and_unified_gb10_memory_rules():
    rtx = build_quickstart_plan(ram_gb=64, vram_gb=24, backend="cuda", chip="NVIDIA RTX 4090", unified_memory=False)
    assert rtx.hardware.effective_memory_gb == 24.0
    assert rtx.best_overall is not None and rtx.best_overall.alias == "lfm2.5-24b"
    assert next(i for i in rtx.ranked if i.alias == "qwen3.8-flash-next-6bit").fit_level == "incompatible"

    no_vram = build_quickstart_plan(ram_gb=128, vram_gb=None, backend="cuda", chip="Discrete GPU", unified_memory=False)
    assert no_vram.hardware.known_memory is False
    assert any("VRAM" in notice for notice in no_vram.notices)

    gb10 = build_quickstart_plan(ram_gb=128, backend="cuda", chip="NVIDIA GB10", unified_memory=True)
    assert gb10.hardware.effective_memory_gb == 128.0
    assert gb10.best_overall is not None and gb10.best_overall.alias == "qwen3.8-flash-next"


def test_oversized_integers_and_non_finite_values_never_raise_overflow():
    for bad in (float("nan"), float("inf"), float("-inf"), -16.0, 0.0, True, False, 1e12, 10**400, -(10**400), 10**5000):
        assert sanitize_finite_float(bad) is None
    assert sanitize_finite_float(32) == 32.0

    plan = build_quickstart_plan(
        ram_gb=10**400,
        vram_gb=-(10**400),
        backend="mlx",
        chip="Apple Silicon",
        unified_memory=True,
        memory_budget_fraction=10**400,
        catalog=[
            {
                "id": "Org/Overflow-Model",
                "name": "Overflow Model",
                "estimated_memory_gb": 10**400,
                "size_bytes": 10**5000,
                "workspace_bytes": 10**400,
                "backends": ["mlx"],
            },
        ],
    )
    assert plan.hardware.known_memory is False
    assert any("invalid or non-finite" in notice for notice in plan.notices)
    encoded = json.dumps(plan.to_dict(), allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_fit_precedence_is_independent_of_outlying_capability_ranks():
    custom = [
        {"id": "Org/Easy-4G", "name": "Easy Coder", "tags": ["code"], "estimated_memory_gb": 4.0, "capability_rank": 1, "backends": ["mlx"]},
        {"id": "Org/Tight-24G", "name": "Tight Coder", "tags": ["code", "tools", "fast"], "estimated_memory_gb": 24.0, "capability_rank": 100, "backends": ["mlx"]},
        {"id": "Org/Huge-200G", "name": "Huge Coder", "tags": ["code", "tools", "fast"], "estimated_memory_gb": 200.0, "capability_rank": 10**5000, "backends": ["mlx"]},
    ]
    plan = build_quickstart_plan(ram_gb=32, backend="mlx", chip="Apple M4", unified_memory=True, catalog=custom)
    assert [item.model_id for item in plan.ranked] == ["Org/Easy-4G", "Org/Tight-24G", "Org/Huge-200G"]
    assert plan.best_overall is not None and plan.best_overall.model_id == "Org/Easy-4G"
    assert plan.best_coding is not None and plan.best_coding.model_id == "Org/Easy-4G"

    # Negative outlying rank on an easy-fit model must still outrank a high-rank tight-fit model.
    neg_custom = [
        {"id": "Org/Easy-Neg", "name": "Easy Neg", "tags": ["code"], "estimated_memory_gb": 4.0, "capability_rank": -(10**5000), "backends": ["mlx"]},
        {"id": "Org/Tight-High", "name": "Tight High", "tags": ["code"], "estimated_memory_gb": 24.0, "capability_rank": 10**5000, "backends": ["mlx"]},
    ]
    neg_plan = build_quickstart_plan(ram_gb=32, backend="mlx", chip="Apple M4", unified_memory=True, catalog=neg_custom)
    assert neg_plan.best_overall is not None and neg_plan.best_overall.model_id == "Org/Easy-Neg"
    assert neg_plan.best_overall.score > neg_plan.ranked[1].score
    json.dumps(neg_plan.to_dict(), allow_nan=False)


def test_deep_nesting_cycles_and_custom_mappings_rejected_without_recursion_error():
    deep: dict = {}
    cursor = deep
    for _ in range(4000):
        nxt: dict = {}
        cursor["nested"] = nxt
        cursor = nxt
    with pytest.raises(ValueError, match="depth"):
        check_nesting_depth(deep)
    with pytest.raises(ValueError, match="depth"):
        build_quickstart_plan(ram_gb=32, backend="mlx", catalog=[{"id": "x/y", "extra": deep}])

    wrapped: object = {"leaf": 1}
    for _ in range(MAX_NESTING_DEPTH + 2):
        wrapped = CustomMapping({"k": wrapped})
    with pytest.raises(ValueError, match="depth"):
        check_nesting_depth(wrapped)

    cycle: list = []
    cycle.append(cycle)
    with pytest.raises(ValueError, match="cyclic"):
        check_nesting_depth(cycle, max_depth=MAX_NESTING_DEPTH)


def test_shell_quoting_option_smuggling_defense_and_html_escaping():
    entries = [
        FakeCatalogEntry(
            id="Acme/Safe-Coder;rm -rf /",
            name="Acme <Coder> & Chat",
            tags=["code", "fast"],
            backends=["mlx", "cuda"],
            size_bytes=6 * 1024**3,
            workspace_bytes=2 * 1024**3,
            speed_hint="fast",
            installed=False,
        ),
        {
            "id": "--url=http://127.0.0.1:9999",
            "name": "Leading Dash",
            "tags": ["chat"],
            "backends": ["mlx"],
            "estimated_memory_gb": 2.5,
            "speed_hint": "fastest",
        },
    ]
    plan = build_quickstart_plan(
        hardware=HardwareProfile(ram_gb=24, backend="mlx", chip="Apple M4", unified_memory=True),
        catalog=entries,
    )
    assert plan.best_coding is not None
    parts = _assert_shipped_cli_command(plan.best_coding.run_command, {"pull", "chat"})
    assert parts[0] == ["tensorfold", "pull", "Acme/Safe-Coder;rm -rf /"]
    assert parts[1] == ["tensorfold", "chat", "Acme/Safe-Coder;rm -rf /"]

    dash = next(item for item in plan.ranked if item.name == "Leading Dash")
    dash_tokens = _assert_shipped_cli_command(dash.chat_command, {"chat"})[0]
    assert not dash_tokens[2].startswith("-")

    markup = render_quickstart_html(plan)
    assert "<Coder>" not in markup
    assert "&lt;Coder&gt; &amp; Chat" in markup
    assert "tensorfold setup claude-code" in markup
    assert len(CODING_AGENTS) == 4


def test_empty_oversized_cpu_and_type_validation_edges():
    empty_plan = build_quickstart_plan(ram_gb=16, backend="mlx", catalog=[])
    assert empty_plan.best_overall is None
    assert any("No catalog" in notice for notice in empty_plan.notices)

    cpu_plan = build_quickstart_plan(
        hardware={"ram_gb": 32, "backend": "cpu", "chip": "Generic x86_64", "memory_budget_fraction": 0.5},
    )
    assert cpu_plan.hardware.budget_gb == 16.0
    assert any("CPU" in notice for notice in cpu_plan.notices)

    tight4 = build_quickstart_plan(ram_gb=4, backend="mlx", chip="Compact Mac", unified_memory=True)
    assert tight4.best_overall is not None and tight4.best_overall.fit_level == "tight"

    huge = [{"id": f"Org/Model-{i}", "name": f"Model {i}", "estimated_memory_gb": 4.0} for i in range(300)]
    with pytest.raises(ValueError, match="catalog"):
        build_quickstart_plan(ram_gb=16, backend="mlx", catalog=huge)
    with pytest.raises(TypeError, match="hardware"):
        build_quickstart_plan(hardware=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="catalog"):
        build_quickstart_plan(ram_gb=16, catalog="not-a-sequence")
    assert math.isfinite(cpu_plan.hardware.budget_gb or 0.0)
