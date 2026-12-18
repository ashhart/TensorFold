"""Strict consistency tests for README.md and docs/quickstart.md links, workflows, and CLI forms."""
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shlex
import subprocess
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
DOC_FILES = (ROOT / "README.md", ROOT / "docs/quickstart.md")
FORBIDDEN_BRANDING = re.compile(r"\b(?:tfq3|tfq5|tfq6|tfp6)\b", re.IGNORECASE)
LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_LINK_PATTERN = re.compile(r'\b(?:href|src)="([^"]+)"')
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
FENCED_BLOCK = re.compile(r"```([^\n]*)\n(.*?)```", re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
HOME_PATH_LEAK = re.compile(r"(?:/(?:Users|home)/[^\s/]+|[A-Za-z]:[\\/]Users[\\/][^\s\\/]+)")
SETUP_VALUE_FLAGS = frozenset({"--url", "--model", "--target"})
FIT_VALUE_FLAGS = frozenset({"--context", "--parallel", "--prompt-cache-gib", "--kv-cache"})
SERVE_GUARDED_FLAGS = frozenset({"--prompt-cache-disk", "--allow-switch"})


@dataclass(frozen=True)
class CliGrammar:
    """CLI subcommands, agents, managed modes, and flag arity extracted from Zig parser sources."""

    subcommands: frozenset[str]
    setup_agents: frozenset[str]
    setup_managed_agents: frozenset[str]
    setup_flags: frozenset[str]
    setup_has_list: bool
    start_flags: frozenset[str]
    fit_flags: frozenset[str]
    models_flags: frozenset[str]
    chat_bool_flags: frozenset[str]
    chat_value_flags: frozenset[str]
    serve_bool_flags: frozenset[str]
    serve_value_flags: frozenset[str]
    launch_agents: frozenset[str]
    device_flags: frozenset[str]


def _github_slug(heading: str) -> str:
    """Convert a Markdown heading into its GitHub anchor slug."""
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", re.sub(r"`([^`]*)`", r"\1", heading)).strip().lower()
    return re.sub(r"[^\w\s-]", "", plain).replace(" ", "-")


def _heading_slugs(path: Path) -> set[str]:
    """Return all GitHub-style heading anchor slugs in a Markdown file."""
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for match in HEADING_PATTERN.finditer(path.read_text(encoding="utf-8")):
        base = _github_slug(match.group(2))
        seen = counts.get(base, 0)
        counts[base] = seen + 1
        slugs.add(base if seen == 0 else f"{base}-{seen}")
    return slugs


def _strip_code_blocks(text: str) -> str:
    """Remove fenced code blocks and inline code spans before scanning Markdown links."""
    return INLINE_CODE.sub("", FENCED_BLOCK.sub("", text))


def _extract_setup_agents(setup_src: str) -> tuple[frozenset[str], frozenset[str]]:
    """Extract all recognized setup agent names and which ones support managed config modes."""
    agent_fn = setup_src.split("pub fn parse(", 1)[1].split("pub fn canonical(", 1)[0]
    variant_names: dict[str, set[str]] = {}
    all_agents: set[str] = set()
    for line in agent_fn.splitlines():
        ret = re.search(r"return\s+\.([a-z0-9_]+)\s*;", line)
        if ret:
            names = set(re.findall(r'eqlIgnoreCase\(name,\s*"([a-z0-9-]+)"\)', line))
            variant_names.setdefault(ret.group(1), set()).update(names)
            all_agents.update(names)
    managed_agents: set[str] = set()
    if "pub fn managed(" in setup_src:
        managed_fn = setup_src.split("pub fn managed(", 1)[1].split("pub fn nextStep(", 1)[0]
        for m in re.finditer(r"\.([a-z0-9_]+)\s*=>\s*\.([a-z0-9_]+)\s*,", managed_fn):
            managed_agents.update(variant_names.get(m.group(1), set()))
    return frozenset(all_agents), frozenset(managed_agents)


def _extract_flag_arity(sources: list[str], bool_pattern: str) -> tuple[frozenset[str], frozenset[str]]:
    """Partition `.{ .name = "--...", ... }` table entries into boolean and value-taking flag sets."""
    bool_flags: set[str] = set()
    val_flags: set[str] = set()
    for src in sources:
        for m in re.finditer(r'\.\{\s*\.name\s*=\s*"(--[a-z0-9-]+)"([^}]*)\}', src):
            (bool_flags if re.search(bool_pattern, m.group(2)) else val_flags).add(m.group(1))
    return frozenset(bool_flags), frozenset(val_flags)


def _extract_cli_grammar() -> CliGrammar:
    """Parse real subcommands, agents, managed capabilities, and flag arity from Zig parsers."""
    cli_src = (ROOT / "zig/src/cli/cli.zig").read_text(encoding="utf-8")
    main_src = (ROOT / "zig/src/server/main.zig").read_text(encoding="utf-8")
    setup_src = (ROOT / "zig/src/cli/setup_agents.zig").read_text(encoding="utf-8")
    start_src = (ROOT / "zig/src/server/start_cli.zig").read_text(encoding="utf-8")
    fit_src = (ROOT / "zig/src/cli/fit.zig").read_text(encoding="utf-8")
    chat_src = (ROOT / "zig/src/server/chat_cli_args.zig").read_text(encoding="utf-8")
    launch_src = (ROOT / "zig/src/server/launch_cli.zig").read_text(encoding="utf-8")
    device_src = (ROOT / "zig/src/server/device_cli.zig").read_text(encoding="utf-8")
    srv_dir = ROOT / "zig/src/server"
    srv_cli = (srv_dir / "cli.zig").read_text(encoding="utf-8")
    srv_files = ["cli.zig", *re.findall(r'@import\("([^"]+)"\)\.flags', srv_cli)]
    if "glp_startup.flags" in srv_cli:
        srv_files.append("glp_startup.zig")

    subcommands = set(re.findall(r'std\.mem\.eql\(u8,\s*cmd,\s*"([a-z0-9-]+)"\)', cli_src))
    subcommands.update(re.findall(r'std\.mem\.eql\(u8,\s*argv\[1\],\s*"([a-z0-9-]+)"\)', main_src))
    setup_agents, setup_managed_agents = _extract_setup_agents(setup_src)
    parse_fn = setup_src.split("pub fn parseArgs(", 1)[1].split("fn writeShellSingleQuoted", 1)[0]
    start_parse = start_src.split("fn parse(", 1)[1].split("pub fn main(", 1)[0]
    fit_parse = fit_src.split("pub fn parse(", 1)[1].split("pub const Source", 1)[0]
    models_block = cli_src.split('if (std.mem.eql(u8, args[0], "models"))', 1)[1].split("return models.run", 1)[0]
    chat_bool, chat_val = _extract_flag_arity([chat_src], r"\.value\s*=\s*false\b")
    serve_sources = [(srv_dir / f).read_text(encoding="utf-8") for f in dict.fromkeys(srv_files)]
    serve_bool, serve_val = _extract_flag_arity(serve_sources, r"\.kind\s*=\s*\.store_true\b")

    return CliGrammar(
        subcommands=frozenset(subcommands),
        setup_agents=setup_agents,
        setup_managed_agents=setup_managed_agents,
        setup_flags=frozenset(re.findall(r'eql\(u8,\s*flag,\s*"(--[a-z0-9-]+)"\)', parse_fn)),
        setup_has_list='"--list"' in parse_fn,
        start_flags=frozenset(re.findall(r'eql\(u8,\s*arg,\s*"(-+[a-z0-9-]+)"\)', start_parse)),
        fit_flags=frozenset(re.findall(r'eql\(u8,\s*name,\s*"(--[a-z0-9-]+)"\)', fit_parse)),
        models_flags=frozenset(re.findall(r'eql\(u8,\s*flag,\s*"(--[a-z0-9-]+)"\)', models_block)),
        chat_bool_flags=chat_bool,
        chat_value_flags=chat_val,
        serve_bool_flags=serve_bool,
        serve_value_flags=serve_val,
        launch_agents=frozenset(re.findall(r'\.name\s*=\s*"([a-z0-9-]+)"', launch_src)),
        device_flags=frozenset(re.findall(r'eql\(u8,\s*arg,\s*"(-+[a-z0-9-]+)"\)', device_src)),
    )


def _is_tensorfold_exe(token: str) -> bool:
    """Return True if token is a POSIX or Windows invocation of tensorfold or tensorfold-native."""
    return re.split(r"[/\\]", token.strip("\"'"))[-1] in {
        "tensorfold",
        "tensorfold.exe",
        "tensorfold-native",
        "tensorfold-native.exe",
    }


def _tokenize_command(segment: str) -> list[str]:
    """Tokenize a POSIX or Windows command segment without stripping Windows backslashes."""
    s = segment.strip()
    if not s:
        return []
    is_win = ".exe" in s or "\\" in s.split()[0]
    try:
        tokens = shlex.split(s, comments=True, posix=not is_win)
    except ValueError:
        tokens = s.split()
    return [t.strip("\"'") for t in tokens if t]


def _extract_invocations(text: str) -> list[tuple[str, list[str]]]:
    """Extract all (executable, args) TensorFold invocations from fenced blocks and inline code."""
    found: list[tuple[str, list[str]]] = []
    blocks = [m.group(2) for m in FENCED_BLOCK.finditer(text)]
    blocks.extend(m.group(1) for m in INLINE_CODE.finditer(FENCED_BLOCK.sub("", text)))
    for body in blocks:
        for raw_line in body.replace("^\n", " ").replace("\\\n", " ").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            for seg in re.split(r"\s*(?:&&|\|\||;|\|)\s*", line):
                tokens = _tokenize_command(re.sub(r"^if\s+\([^)]*\)\s*\{\s*", "", seg.strip().rstrip("'\"")).rstrip("} "))
                if not tokens:
                    continue
                start = tokens.index("--") + 1 if tokens[0] == "claude" and "--" in tokens else 0
                for idx in range(start, len(tokens)):
                    if _is_tensorfold_exe(tokens[idx]):
                        if idx > 0 and tokens[idx - 1] in {"ln", "-sf", "mv", "cp", "rm", "which", "command"}:
                            continue
                        if tokens[idx + 1 :]:
                            found.append((tokens[idx], tokens[idx + 1 :]))
                        break
    return found


def _parse_int(val: str, label: str) -> int:
    """Parse an integer flag value or raise AssertionError with context."""
    try:
        return int(val)
    except ValueError as exc:
        raise AssertionError(f"invalid {label} {val!r}") from exc


def _parse_finite_float(val: str, label: str) -> float:
    """Parse a finite float flag value or raise AssertionError with context."""
    try:
        num = float(val)
    except ValueError as exc:
        raise AssertionError(f"invalid {label} {val!r}") from exc
    assert math.isfinite(num), f"non-finite {label} {val!r}"
    return num


def _validate_http_url(val: str, forbid_auth_query: bool = False) -> None:
    """Assert `val` is an http:// or https:// URL with a non-empty host (or URL placeholder)."""
    if val == "URL":
        return
    rest = val[7:] if val.startswith("http://") else val[8:] if val.startswith("https://") else ""
    assert rest and not rest.startswith("/") and not any(c.isspace() for c in val), f"invalid URL {val!r}"
    if forbid_auth_query:
        assert not any(c in rest for c in "@?#"), f"chat --url forbids credentials, query, or fragment: {val!r}"


def _validate_timeout_seconds(val: str) -> None:
    """Assert `val` is a finite timeout in seconds in (0, 3600] per start_cli.zig and chat_cli_args.zig."""
    assert 0 < _parse_finite_float(val, "--startup-timeout") <= 3600, f"out-of-range --startup-timeout {val!r}"


def _validate_invocation(argv: list[str], g: CliGrammar) -> None:
    """Validate one TensorFold invocation's subcommand, modes, positionals, flags, and values."""
    assert argv, "empty tensorfold invocation"
    sub, rest = argv[0], argv[1:]
    if sub in {"--help", "-h", "--version"}:
        return
    assert sub in g.subcommands, f"unsupported CLI subcommand {sub!r} in {argv!r}"
    if sub == "setup":
        _validate_setup(rest, g)
    elif sub == "start":
        _validate_start(rest, g)
    elif sub == "fit":
        _validate_fit(rest, g)
    elif sub == "chat":
        _validate_chat(rest, g)
    elif sub == "serve":
        assert _validate_serve_flags(rest, g, allow_model=True), f"tensorfold serve requires MODEL: {rest!r}"
    elif sub == "launch":
        assert rest and rest[0] in g.launch_agents, f"unsupported launch agent in {argv!r}"
    elif sub == "device":
        _validate_flag_only(sub, rest, g.device_flags)
    elif sub == "models":
        _validate_flag_only(sub, rest, g.models_flags)
    elif sub == "mcp":
        assert not rest, f"unexpected mcp arguments: {rest!r}"


def _validate_setup(rest: list[str], g: CliGrammar) -> None:
    """Validate `tensorfold setup` agents, managed-mode eligibility, flags, and values."""
    if not rest:
        return
    if rest[0] in {"--list", "list"}:
        assert g.setup_has_list, "setup_agents.zig does not support --list"
        assert all(fl == "--json" for fl in rest[1:]), f"unsupported flag with setup --list: {rest[1:]!r}"
        return
    agent = rest[0]
    assert agent == "<agent>" or agent in g.setup_agents, f"unsupported setup agent {agent!r}"
    mode, dry_run, used_target, i = None, False, False, 1
    while i < len(rest):
        tok = rest[i]
        assert tok in g.setup_flags, f"unsupported setup flag {tok!r} in {rest!r}"
        if tok in {"--apply", "--write"}:
            assert mode not in {"check", "uninstall"}, f"conflicting setup flags in {rest!r}"
            mode = "apply"
        elif tok == "--check":
            assert mode not in {"apply", "uninstall"} and not dry_run, f"conflicting setup flags in {rest!r}"
            mode = "check"
        elif tok == "--uninstall":
            assert mode not in {"apply", "check"}, f"conflicting setup flags in {rest!r}"
            mode = "uninstall"
        elif tok == "--dry-run":
            assert mode != "check", f"conflicting setup flags in {rest!r}"
            dry_run = True
        elif tok in SETUP_VALUE_FLAGS:
            i += 1
            assert i < len(rest) and rest[i] and not rest[i].startswith("--"), f"invalid value for {tok}"
            if tok == "--url":
                _validate_http_url(rest[i])
            elif tok == "--target":
                used_target = True
                assert ".." not in re.split(r"[/\\]", rest[i]), f"unsafe --target path {rest[i]!r}"
        i += 1
    if (mode is not None or dry_run or used_target) and agent != "<agent>":
        assert agent in g.setup_managed_agents, f"agent {agent!r} does not support managed config flags in {rest!r}"


def _validate_start(rest: list[str], g: CliGrammar) -> None:
    """Validate `tensorfold start` flags and bounded numeric `--startup-timeout` values."""
    i = 0
    while i < len(rest):
        tok = rest[i]
        assert tok in g.start_flags, f"unsupported start flag {tok!r}"
        if tok == "--startup-timeout":
            i += 1
            assert i < len(rest), "missing value for --startup-timeout"
            _validate_timeout_seconds(rest[i])
        i += 1


def _validate_fit(rest: list[str], g: CliGrammar) -> None:
    """Validate `tensorfold fit MODEL [flags]` strictly against zig/src/cli/fit.zig."""
    assert rest and not rest[0].startswith("--"), f"tensorfold fit requires positional MODEL first: {rest!r}"
    i = 1
    while i < len(rest):
        tok = rest[i]
        assert tok in g.fit_flags, f"unsupported fit flag or trailing arg {tok!r} in {rest!r}"
        if tok in FIT_VALUE_FLAGS:
            i += 1
            assert i < len(rest), f"missing value for {tok}"
            val = rest[i]
            if tok == "--context":
                assert _parse_int(val, "fit --context") >= 0
            elif tok == "--parallel" and val.lower() != "auto":
                assert 1 <= _parse_int(val, "fit --parallel") <= 4096
            elif tok == "--prompt-cache-gib":
                assert _parse_finite_float(val, "fit --prompt-cache-gib") >= 0
            elif tok == "--kv-cache":
                assert val in {"bf16", "fp8"}, f"invalid fit --kv-cache {val!r}"
        i += 1


def _validate_flag_only(sub: str, rest: list[str], allowed: frozenset[str]) -> None:
    """Validate a flag-only subcommand such as `device` or `models`."""
    for tok in rest:
        assert tok in allowed, f"unsupported {sub} flag {tok!r}"


def _validate_chat(rest: list[str], g: CliGrammar) -> None:
    """Validate `tensorfold chat` flags, value arity, and mode exclusions per chat_cli_args.zig."""
    seen_model = seen_url = seen_help = seen_timeout = show_think = no_think = False
    forwarded_serve: list[str] = []
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "--":
            forwarded_serve = rest[i + 1 :]
            break
        if tok in {"-h", "--help"}:
            seen_help = True
            i += 1
            continue
        if not tok.startswith("--"):
            assert not tok.startswith("-") and not seen_model, f"unexpected chat arg {tok!r}"
            seen_model = True
            i += 1
            continue
        flag, has_eq, inline_val = tok.partition("=")
        if flag in g.chat_value_flags:
            if has_eq:
                val = inline_val
            else:
                i += 1
                assert i < len(rest) and not rest[i].startswith("--"), f"missing value for {flag}"
                val = rest[i]
            if flag == "--url":
                _validate_http_url(val, forbid_auth_query=True)
                seen_url = True
            elif flag == "--temperature":
                assert _parse_finite_float(val, "chat --temperature") >= 0
            elif flag == "--max-tokens":
                assert _parse_int(val, "chat --max-tokens") >= 1
            elif flag == "--startup-timeout":
                _validate_timeout_seconds(val)
                seen_timeout = True
        elif flag in g.chat_bool_flags:
            assert not has_eq, f"flag {flag!r} does not take a value"
            show_think = show_think or flag == "--show-thinking"
            no_think = no_think or flag == "--no-thinking"
        else:
            raise AssertionError(f"unsupported chat flag {tok!r}")
        i += 1
    assert not (show_think and no_think), "chat forbids --show-thinking with --no-thinking"
    if not seen_help:
        if seen_url:
            assert not forwarded_serve, "chat forbids serve flags after -- with --url"
            assert not seen_timeout, "chat forbids --startup-timeout with --url"
        else:
            assert seen_model, f"tensorfold chat requires MODEL or --url: {rest!r}"
    if forwarded_serve:
        _validate_serve_flags(forwarded_serve, g, allow_model=False)


def _validate_serve_flags(args: list[str], g: CliGrammar, allow_model: bool) -> bool:
    """Validate `tensorfold serve` flag arity and value constraints against zig/src/server/cli.zig."""
    seen_model = False
    i = 0
    while i < len(args):
        tok = args[i]
        if not tok.startswith("--"):
            assert allow_model and not seen_model, f"unexpected serve positional arg {tok!r}"
            seen_model = True
            i += 1
            continue
        flag, has_eq, inline_val = tok.partition("=")
        if flag in g.serve_bool_flags:
            assert not has_eq, f"boolean serve flag {flag!r} forbids explicit value in {tok!r}"
        elif flag in g.serve_value_flags:
            if has_eq:
                val = inline_val
            else:
                i += 1
                assert i < len(args), f"missing value for serve flag {flag!r}"
                if flag in SERVE_GUARDED_FLAGS:
                    assert not args[i].startswith("--"), f"missing value for serve flag {flag!r}"
                val = args[i]
            if flag == "--port":
                assert 1 <= _parse_int(val, "serve --port") <= 65535
            elif flag == "--context":
                assert _parse_int(val, "serve --context") >= 0
        else:
            raise AssertionError(f"unsupported serve flag {tok!r}")
        i += 1
    return seen_model


def _extract_terminal_block(text: str, label: str) -> str:
    """Return the first fenced shell block following `**{label}**` in a Markdown document."""
    match = re.search(rf"\*\*{re.escape(label)}\*\*.*?```sh\n(.*?)```", text, re.DOTALL)
    assert match is not None, f"missing fenced shell block for {label!r}"
    return match.group(1)


def test_docs_exist_and_local_markdown_links_resolve() -> None:
    """Verify README.md and docs/quickstart.md exist and every local link and anchor resolves."""
    for doc in DOC_FILES:
        assert doc.is_file(), f"missing required doc: {doc.relative_to(ROOT)}"
        cleaned = _strip_code_blocks(doc.read_text(encoding="utf-8"))
        targets = [m.group(1) for m in LINK_PATTERN.finditer(cleaned)]
        targets.extend(m.group(1) for m in HTML_LINK_PATTERN.finditer(cleaned))
        for raw_target in targets:
            if raw_target.startswith(("http://", "https://", "mailto:")):
                continue
            path_part, _, fragment = raw_target.partition("#")
            target_path = doc if not path_part else (doc.parent / unquote(path_part)).resolve()
            assert target_path.exists(), f"{doc.relative_to(ROOT)}: broken local link {raw_target!r}"
            assert ROOT in target_path.parents or target_path == ROOT, f"link escapes repo: {raw_target!r}"
            if fragment and target_path.is_file() and target_path.suffix.lower() == ".md":
                assert fragment.lower() in _heading_slugs(target_path), f"{doc.relative_to(ROOT)}: missing #{fragment}"


def test_no_forbidden_branding_or_home_path_leaks() -> None:
    """Verify neither doc leaks internal quantization names or local developer home paths."""
    for doc in DOC_FILES:
        text = doc.read_text(encoding="utf-8")
        assert not FORBIDDEN_BRANDING.findall(text), f"{doc.relative_to(ROOT)} leaks forbidden branding"
        assert not HOME_PATH_LEAK.findall(text), f"{doc.relative_to(ROOT)} leaks local home path"


def test_all_documented_command_forms_validate_against_zig_parsers() -> None:
    """Validate every POSIX, quoted-archive, and Windows command form and flag against Zig parsers."""
    grammar = _extract_cli_grammar()
    seen_forms: set[str] = set()
    for doc in DOC_FILES:
        invocations = _extract_invocations(doc.read_text(encoding="utf-8"))
        assert invocations, f"no invocations parsed from {doc.relative_to(ROOT)}"
        for exe, args in invocations:
            _validate_invocation(args, grammar)
            if exe.endswith(".exe"):
                seen_forms.add("windows_exe")
            elif exe.startswith("./zig-out/"):
                seen_forms.add("source_build_posix")
            elif "$PWD/tensorfold-" in exe:
                seen_forms.add("quoted_archive_posix")
            elif exe == "tensorfold":
                seen_forms.add(f"bare:{args[0]}")
    for expected in ("windows_exe", "source_build_posix", "quoted_archive_posix", "bare:start", "bare:setup", "bare:fit", "bare:chat", "bare:mcp"):
        assert expected in seen_forms, f"expected documented command form was not examined: {expected!r}"


def test_validator_negative_fixtures_reject_bad_commands_and_flags() -> None:
    """Prove the validator rejects bad subcommands, serve arity, chat exclusions, fit flags, and values."""
    grammar = _extract_cli_grammar()
    bad_samples = (
        "tensorfold nonexistent --check",
        "tensorfold setup unknown-agent --apply",
        "tensorfold setup claude-code --bogus-flag",
        "tensorfold setup codex --apply --check",
        "tensorfold setup aider --apply",
        "tensorfold setup cline --apply",
        "tensorfold setup aider --check",
        "tensorfold setup cline --uninstall",
        "tensorfold setup aider --dry-run",
        "tensorfold setup claude-code --url ftp://127.0.0.1:8080",
        "tensorfold start --not-a-real-flag",
        "tensorfold start --startup-timeout abc",
        "tensorfold start --startup-timeout 0",
        "tensorfold start --startup-timeout 3601",
        "tensorfold fit --json",
        "tensorfold fit my-model --bogus",
        "tensorfold fit my-model --context abc",
        "tensorfold fit my-model --parallel 0",
        "tensorfold fit my-model --kv-cache int4",
        "tensorfold chat my-model --startup-timeout nope",
        "tensorfold chat --url http://127.0.0.1:8080 --startup-timeout 30",
        "tensorfold chat --url http://127.0.0.1:8080 -- --parallel 1",
        "tensorfold chat --url http://127.0.0.1:8080 -- --metrics-open",
        "tensorfold chat --url http://user:pass@127.0.0.1:8080",
        "tensorfold chat my-model -- --parallel",
        "tensorfold chat my-model -- --no-update-check=1",
        "tensorfold chat --show-thinking --no-thinking my-model",
        "tensorfold serve --port 8080",
        "tensorfold serve m1 m2",
        "tensorfold serve my-model --port notaport",
        "tensorfold serve my-model --parallel",
        "tensorfold serve my-model --no-update-check=anything",
        '"$PWD/tensorfold-1.4.4-linux-x86_64/bin/tensorfold-native" start --bogus',
        r".\zig-out\native\bin\tensorfold-native.exe start --bogus",
    )
    for sample in bad_samples:
        extracted = _extract_invocations(f"```sh\n{sample}\n```")
        assert extracted, f"negative sample was not extracted: {sample!r}"
        rejected = False
        try:
            _validate_invocation(extracted[0][1], grammar)
        except AssertionError:
            rejected = True
        assert rejected, f"validator falsely accepted invalid invocation: {sample!r}"
    fit_empty_rejected = False
    try:
        _validate_invocation(["fit"], grammar)
    except AssertionError:
        fit_empty_rejected = True
    assert fit_empty_rejected, "validator falsely accepted `tensorfold fit` without MODEL"


def test_archive_path_and_persistent_hero_workflow_contracts() -> None:
    """Verify archive install, Terminal 1 persistent server, and Terminal 2 PATH + credential setup."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quickstart = (ROOT / "docs/quickstart.md").read_text(encoding="utf-8")
    path_export = 'export PATH="$HOME/.local/bin:$PATH"'
    assert 'ln -sf "$PWD/tensorfold-$V-$P/bin/tensorfold-native" "$HOME/.local/bin/tensorfold"' in readme
    for name, doc in (("README.md", readme), ("docs/quickstart.md", quickstart)):
        t1 = _extract_terminal_block(doc, "Terminal 1")
        t2 = _extract_terminal_block(doc, "Terminal 2")
        assert "export TENSORFOLD_API_KEY=" in t1 and "tensorfold start --check && tensorfold start" in t1
        assert path_export in t2 and "export TENSORFOLD_API_KEY=" in t2 and "tensorfold setup claude-code --apply" in t2
        assert t2.index(path_export) < t2.index("tensorfold setup"), f"{name} Terminal 2 must export PATH before setup"


def test_readme_preserves_all_original_links_and_contributors() -> None:
    """Verify README preserves every required policy/docs link, header badge, and contributor profile link."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    cleaned = _strip_code_blocks(readme)
    destinations = Counter(m.group(1) for m in LINK_PATTERN.finditer(cleaned))
    destinations.update(m.group(1) for m in HTML_LINK_PATTERN.finditer(cleaned))
    for required in (
        "https://ko-fi.com/ashxhart",
        "https://x.com/tensorfold_dev",
        "assets/tensorfold-logo.png",
        "docs/recipes/SKILL.md",
        "CONTRIBUTING.md#contributing-with-agents",
        "docs/quickstart.md",
        "docs/run-guide.md#platform-setup",
        "RUNBOOK.md#linux-and-amd-rocm--hip",
        "docs/WINDOWS.md",
        "docs/chat.md",
        "docs/mcp.md",
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_NOTICES.md",
        "SECURITY.md",
        "docs/credits.md",
    ):
        assert destinations[required] >= 1, f"README.md missing required destination: {required!r}"
    contributors = sum(cnt for url, cnt in destinations.items() if url.startswith("https://github.com/"))
    assert contributors >= 182, f"expected at least 182 GitHub contributor links, found {contributors}"
    check_base = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", "6f583a395d7bc0b7d040066c571d5d8938e18571:README.md"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check_base.returncode == 0:
        base_clean = _strip_code_blocks(
            subprocess.check_output(
                ["git", "-C", str(ROOT), "show", "6f583a395d7bc0b7d040066c571d5d8938e18571:README.md"],
                text=True,
            )
        )
        base_counts = Counter(m.group(1) for m in LINK_PATTERN.finditer(base_clean))
        base_counts.update(m.group(1) for m in HTML_LINK_PATTERN.finditer(base_clean))
        for dest, count in base_counts.items():
            assert destinations[dest] >= count, f"README.md dropped original link {dest!r} ({destinations[dest]} < {count})"
