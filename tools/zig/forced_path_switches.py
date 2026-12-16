"""Generate the forced-path switch table from registry rows, valid cases and family manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("qwen35", "inkling2")
NAME = re.compile(r".\{ \.name = \"([^\"]+)\",")
VALID = re.compile(r".\{ \.name = \"([^\"]+)\", \.raw = \"((?:\\.|[^\"])*)\", \.n =")
ENVIRONMENT = re.compile(r"\b(?:TF|TENSORFOLD)_[A-Z0-9_]+\b")


def registry(root: Path) -> dict[str, str]:
    files = [root / "zig/src/platform/environment.zig", *sorted((root / "zig/src/platform").glob("environment_*_rules.zig"))]
    text = "\n".join(p.read_text() for p in files if p.is_file())
    rows = {}
    for line in text.splitlines():
        match = NAME.search(line)
        if match:
            rows[match.group(1)] = line
    return rows

def accepted_literal(rule: str, value: str) -> bool:
    kind = re.search(r"\.kind = \.([a-z0-9_]+)", rule)
    if kind and kind.group(1) in ("flag", "toggle"):
        return value in ("0", "1")
    if kind and kind.group(1) == "bit_width":
        return value in ("4", "8")
    words = re.search(r"\.words = &\.\{([^}]*)\}", rule)
    if words:
        return value in re.findall(r'"((?:\\.|[^"])*)"', words.group(1))
    return True


def valid_cases(root: Path) -> dict[str, set[str]]:
    files = sorted((root / "zig/src/platform").glob("environment*valid*.zig"))
    text = "\n".join(p.read_text() for p in files if p.is_file())
    found: dict[str, set[str]] = {}
    for match in VALID.finditer(text):
        found.setdefault(match.group(1), set()).add(json.loads(f'"{match.group(2)}"'))
    return found


def spec_paths(root: Path, spec: dict) -> list[Path]:
    files = []
    for name in spec["sources"]:
        path = root / name
        if any(character in name for character in "*?["):
            matches = sorted(candidate for candidate in root.glob(name) if candidate.is_file())
            if not matches:
                raise ValueError(f"source pattern matched no Zig files: {name}")
            files.extend(matches)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.zig")))
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"missing selector source: {name}")
    return files


def validate(root: Path, spec: dict, registered: dict[str, str], valid: dict[str, set[str]]) -> None:
    family = spec["family"]
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family}")
    selectors = {row["name"] for row in spec["switches"]}
    non_selectors = {row["name"] for row in spec["non_selectors"]}
    if selectors & non_selectors:
        raise ValueError(f"{family}: selector and non-selector overlap")
    seen = set()
    for path in spec_paths(root, spec):
        seen.update(ENVIRONMENT.findall(path.read_text()))
    missing = seen & registered.keys() - selectors - non_selectors
    if missing:
        raise ValueError(f"{family}: unclassified registry readers: {sorted(missing)}")
    names = set()
    for switch in spec["switches"]:
        name = switch["name"]
        if name in names:
            raise ValueError(f"{family}: duplicate selector {name}")
        names.add(name)
        if not switch.get("selector") or not switch.get("host"):
            raise ValueError(f"{family}: {name} lacks selector evidence or host coverage")
        if not switch["backends"] or set(switch["backends"]) - {"cuda", "metal", "hip", "vulkan"}:
            raise ValueError(f"{family}: {name} has invalid backends")
        if not switch["alternatives"]:
            raise ValueError(f"{family}: {name} has no alternatives")
        if switch["kind"] not in ("environment", "lenient", "family"):
            raise ValueError(f"{family}: {name} has unknown origin {switch['kind']}")
        environmental = switch["kind"] == "environment"
        if environmental != (name in registered):
            raise ValueError(f"{family}: {name} kind does not match registry membership")
        if environmental and name not in valid:
            raise ValueError(f"{family}: {name} has no registry valid cases")
        if environmental and switch["default"] is not None and not accepted_literal(registered[name], switch["default"]):
            raise ValueError(f"{family}: {name} default {switch['default']!r} is outside the registry domain")
        for case in switch["alternatives"]:
            for backend, override in case.get("backend_overrides", {}).items():
                if backend not in switch["backends"] or set(override) - {"expect", "reason", "baseline"}:
                    raise ValueError(f"{family}: {name} has an invalid backend override")
                if override.get("expect", case.get("expect", "equal")) not in ("equal", "different"):
                    raise ValueError(f"{family}: {name} has an invalid backend expectation")
                baseline = override.get("baseline", {})
                if baseline and (baseline.get("value") != case.get("value") or baseline.get("reference") is not True):
                    raise ValueError(f"{family}: {name} needs a matched reference value")
            if environmental and "value" not in case:
                raise ValueError(f"{family}: {name} alternative lacks a raw value")
            if environmental and case["value"] is not None and not accepted_literal(registered[name], case["value"]):
                raise ValueError(f"{family}: {name} alternative {case['value']!r} is outside the registry domain")
            if case.get("expect", "equal") not in ("equal", "different"):
                raise ValueError(f"{family}: {name} has an invalid expectation")
            if case.get("expect") == "different" and not case.get("reason"):
                raise ValueError(f"{family}: {name} token difference has no reason")
    for row in spec["non_selectors"]:
        kind = row.get("kind", "environment")
        if kind not in ("environment", "lenient") or (kind == "environment") != (row["name"] in registered) or not row.get("reason"):
            raise ValueError(f"{family}: invalid non-selector {row['name']}")


def merged(root: Path) -> dict:
    registered = registry(root)
    valid = valid_cases(root)
    switches = []
    non_selectors = []
    for family in FAMILIES:
        spec = json.loads((root / f"tools/zig/forced_path_{family}.json").read_text())
        validate(root, spec, registered, valid)
        switches.extend({**row, "family": family} for row in spec["switches"])
        non_selectors.extend({**row, "family": family} for row in spec["non_selectors"])
    scrub = sorted({row["name"] for row in [*switches, *non_selectors]
                    if row.get("kind", "environment") in ("environment", "lenient")})
    return {"version": 1, "scrub_env": scrub, "switches": sorted(switches, key=lambda row: (row["family"], row["name"])),
            "non_selectors": sorted(non_selectors, key=lambda row: (row["family"], row["name"]))}


def zig_string(value: str | None) -> str:
    return "null" if value is None else json.dumps(value, ensure_ascii=False)


def zig_types() -> str:
    return """//! Generated by tools/zig/forced_path_switches.py; do not hand-edit.
pub const Family = enum { qwen35, inkling2 };
pub const Backend = enum { cuda, metal, hip, vulkan };
pub const Origin = enum { environment, lenient, family };
pub const Expect = enum { equal, different };
pub const Alternative = struct {
    value: ?[]const u8,
    expect: Expect = .equal,
    reason: []const u8 = "",
};
pub const Switch = struct {
    kind: Origin,
    family: Family,
    name: []const u8,
    backends: []const Backend,
    default: ?[]const u8,
    host: []const u8,
    selector: []const u8,
    alternatives: []const Alternative,
};
"""

def zig_family(family: str, switches: list[dict]) -> str:
    lines = ["//! Generated by tools/zig/forced_path_switches.py; do not hand-edit.",
             "const types = @import(\"forced_path_switches_types.zig\");",
             "pub const switches = [_]types.Switch{"]
    for row in switches:
        alternatives = ", ".join(f".{{ .value = {zig_string(case['value'])}, .expect = .{case.get('expect', 'equal')}, .reason = {zig_string(case.get('reason', ''))} }}"
                                   for case in row["alternatives"])
        alternative_array = f"&.{{{alternatives}}}" if len(row["alternatives"]) == 1 else f"&.{{ {alternatives} }}"
        backends = ", ".join(f".{backend}" for backend in row["backends"])
        backend_array = f"&.{{{backends}}}" if len(row["backends"]) == 1 else f"&.{{ {backends} }}"
        lines.append(f"    .{{ .family = .{row['family']}, .name = {zig_string(row['name'])}, .backends = {backend_array}, "
                     f".default = {zig_string(row['default'])}, .kind = .{row['kind']}, .host = {zig_string(row['host'])}, "
                     f".selector = {zig_string(row['selector'])}, .alternatives = {alternative_array} }},")
    lines.append("};")
    return "\n".join(lines) + "\n"

def zig_table(document: dict) -> str:
    return """//! Generated by tools/zig/forced_path_switches.py; do not hand-edit.
const qwen35 = @import("forced_path_switches_qwen35.zig");
const inkling2 = @import("forced_path_switches_inkling2.zig");
pub const types = @import("forced_path_switches_types.zig");
pub const Family = types.Family;
pub const Backend = types.Backend;
pub const Origin = types.Origin;
pub const Expect = types.Expect;
pub const Alternative = types.Alternative;
pub const Switch = types.Switch;
pub const switches = qwen35.switches ++ inkling2.switches;
"""


def markdown(document: dict) -> str:
    lines = ["# Forced-path switches", "", "Generated by `python3 tools/zig/forced_path_switches.py --write`; `--check` rejects drift.", "",
             "Every alternative uses the default or its declared matched reference. `different` requires an observed token or checked-operation difference; it is not a skip.", "",
             "| Family | Switch | Default | Backends | Host coverage | Alternatives | Selector |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in document["switches"]:
        alternatives = []
        for case in row["alternatives"]:
            value = "unset" if case["value"] is None else str(case["value"])
            outcome = case.get("expect", "equal")
            suffix = f" ({outcome}: {case['reason']})" if outcome == "different" else f" ({outcome})"
            alternatives.append(f"`{value}`{suffix}")
        default = "unset" if row["default"] is None else f"`{row['default']}`"
        lines.append(f"| {row['family']} | `{row['name']}` | {default} | {', '.join(row['backends'])} | {row['host']} | {'; '.join(alternatives)} | `{row['selector']}` |")
    lines.extend(["", "## Host and device sweeps", "",
                  "Run the portable suite with `zig build test-forced-path-host`. Each device step below takes that family's checkpoint after `--`:", "",
                  "```sh",
                  "zig build device-qwen35-cuda -- /models/Qwen3.5",
                  "zig build device-inkling2-cuda -- /models/Inkling2",
                  "zig build device-qwen35-metal -- /models/Qwen3.5",
                  "zig build device-inkling2-metal -- /models/Inkling2",
                  "zig build -Dhip=true device-inkling2-hip -- /models/Inkling2",
                  "zig build -Dvulkan=true device-qwen35-vulkan -- /models/Qwen3.5",
                  "```", "",
                  "Each matched receipt compares token ids, SHA-256 and any checked operation-output digest. A mismatch prints `DIFFERENT` and the first differing token index and values; a documented difference must actually differ. Sampling arms use the same rule and seed in their host reference; cache-policy arms require admitted six-turn histories and observed eviction. Raw-tail arms send fresh, repeated, suffix-edited and prefix-edited raw prompts across one natural 4096-token cut and compare all four replies; a `tail-retained` alternative must resume the suffix edit from that cut. Compile without execution with the corresponding `compile-FAMILY-forced-path-BACKEND` step.", ""])
    lines.extend(["Standalone Metal semantic compilation without an Apple SDK link: `zig build -Dtarget=aarch64-macos compile-forced-path-metal-host`. The separate `compile-exl3-host` step compiles the actual EXL3 test roots and needs the Apple SDK.", "",
                  "Metal Small layout cases load identical checkpoint weights from `CHECKPOINT/single_dense` and `CHECKPOINT/split_dense`; supply both layouts. Other Inkling direct arms use seeded synthetic models or checked operator fixtures. Vulkan projection arms use one matched synthetic Q4 matrix; these fixtures do not qualify a real checkpoint. The full-device receipt names the dispatched path and includes checked numerical output when a kernel fixture is used.", ""])
    lines.extend(["", "## Registered settings that do not select a model kernel/path", "",
                  "These are test/checkpoint paths, logging, resource or admission settings, not execution-path switches.", "",
                  "| Family | Setting | Reason |", "| --- | --- | --- |"])
    for row in document["non_selectors"]:
        lines.append(f"| {row['family']} | `{row['name']}` | {row['reason']} |")
    return "\n".join(lines) + "\n"


def compact_json(document: dict) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"

def outputs(document: dict) -> dict[Path, str]:
    switches = document["switches"]
    return {Path("zig/src/platform/forced_path_switches_types.zig"): zig_types(),
            Path("zig/src/platform/forced_path_switches.zig"): zig_table(document),
            Path("zig/src/platform/forced_path_switches_qwen35.zig"): zig_family("qwen35", [row for row in switches if row["family"] == "qwen35"]),
            Path("zig/src/platform/forced_path_switches_inkling2.zig"): zig_family("inkling2", [row for row in switches if row["family"] == "inkling2"]),
            Path("zig/tests/fixtures/forced-path-sweep.json"): compact_json(document),
            Path("docs/forced-path-sweep.md"): markdown(document)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="write generated files instead of checking them")
    action.add_argument("--check", action="store_true", help="reject generated-file drift (the default)")
    args = parser.parse_args(argv)
    document = merged(ROOT)
    different = []
    for relative, content in outputs(document).items():
        path = ROOT / relative
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        elif not path.exists() or path.read_text() != content:
            different.append(str(relative))
    if different:
        print("forced-path table is stale: " + ", ".join(different), file=sys.stderr)
        return 1
    print(f"forced-path table: {len(document['switches'])} switches, "
          f"{sum(len(row['alternatives']) for row in document['switches'])} alternatives; current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
