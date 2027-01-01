"""Build options are listed and accepted on the hosts that register them."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [ROOT / "build.zig"] + sorted((ROOT / "zig" / "build").glob("*.zig"))
# the option names this target's option list holds, with their kind
LISTED = re.compile(r"^  -D([A-Za-z0-9_-]+)=\[(\w+)\]", re.M)
# the options only one platform reads: Metal's language version and source gate, the Step-5 and persistence filters
PLATFORM_ONLY = {"metal-std", "step5-filter", "persistence-identity-filter", "metal-source-family", "source-args"}
# the options the acceptance test does not pass: a release version and the test hooks cannot be combined
NOT_PASSED = {"version", "slide-test-hooks"}
# the options whose value the build reads while it configures, with a value it accepts
VALUES = {"hip-arch": "gfx1151", "sm": "121", "optimize": "fast", "fuzz-optimize": "safe", "stream-scan-optimize": "safe", "mem-governor-budget": "0"}


def unavailable_on_host(platform: str) -> set[str]:
    """Options whose registration in cuda.zig or startup_states_timing.zig excludes this host."""
    unavailable = set()
    if platform == "win32":
        unavailable.add("h3-cuda-filter")
    if platform not in ("linux", "darwin"):
        unavailable.update(("startup-states-counts", "imprint-ops-counts"))
    return unavailable


def declared() -> dict[str, list[str]]:
    """Every option name the build declares, with the file and line that declares it."""
    found: dict[str, list[str]] = {}
    for path in SOURCES:
        text = path.read_text()
        for match in re.finditer(r"\bb\.option\(", text):
            for name in names(text, match.end()):
                where = f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, match.start()) + 1}"
                found.setdefault(name, []).append(where)
    return found


def names(text: str, start: int) -> list[str]:
    """The option names a b.option(...) call declares: the quoted names in its second argument."""
    type_end = argument(text, start)
    if type_end < 0:
        return []
    name_end = argument(text, type_end + 1)
    if name_end < 0:
        name_end = len(text)
    return re.findall(r'"([^"]*)"', text[type_end + 1:name_end])


def argument(text: str, start: int) -> int:
    """The index of the comma that ends the argument starting at start, or -1 when the call ends first."""
    depth, index = 1, start
    while index < len(text):
        char = text[index]
        if char == '"':
            end = text.find('"', index + 1)
            if end < 0:
                return -1
            index = end + 1
            continue
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                return -1
        elif char == "," and depth == 1:
            return index
        index += 1
    return -1


def compiler() -> str:
    """The Zig compiler to run: the ZIG environment variable, or the one on PATH."""
    found = os.environ.get("ZIG") or shutil.which("zig")
    if not found:
        raise unittest.SkipTest("no Zig compiler found (set ZIG, or put zig on PATH)")
    return found


def build_help(*args: str) -> str:
    """The output of `zig build --help` with the given extra arguments."""
    done = subprocess.run([compiler(), "build", "--help", *args], cwd=ROOT, capture_output=True, text=True)
    done.check_returncode()
    return done.stdout + done.stderr


class BuildOptionTests(unittest.TestCase):
    def listed(self) -> dict[str, str]:
        """The options this target declares, with their kind."""
        return {m.group(1): m.group(2) for m in LISTED.finditer(build_help())}

    def test_macos_configuration_registers_offline_parent_before_metal_setup(self):
        """Cross-configuration reaches Metal source setup before the backend target switch."""
        self.assertIn("compile-kernels-all", build_help("-Dtarget=aarch64-macos"))

    def test_every_declared_option_is_available_here(self):
        """The help lists options for this host and omits options gated out on this host."""
        listed = self.listed()
        unavailable = unavailable_on_host(sys.platform)
        excluded = PLATFORM_ONLY | unavailable
        missing = {n: w for n, w in declared().items() if n not in listed and n not in excluded}
        self.assertEqual({}, missing, f"options this target does not declare: {missing}")
        unexpected = listed.keys() & unavailable
        self.assertFalse(unexpected, f"options unexpectedly declared on {sys.platform}: {sorted(unexpected)}")

    def test_every_declared_option_is_accepted(self):
        """The build accepts the options it registers for this host together."""
        listed = self.listed()
        excluded = PLATFORM_ONLY | NOT_PASSED | unavailable_on_host(sys.platform)
        args = []
        for name in declared():
            if name in excluded:
                continue
            kind = listed.get(name, "string")
            if kind == "enum":
                self.assertIn(name, VALUES, f"enum option needs a valid acceptance value: {name}")
            args.append(f"-D{name}={VALUES.get(name, 'true' if kind == 'bool' else 'value')}")
        out = build_help(*args)
        self.assertNotIn("invalid option", out, out[:400])


class AndroidStepTests(unittest.TestCase):
    """compile-qwen4-android compiles and links, and leaves nothing to install or package."""

    def build(self, root: Path, *args: str) -> str:
        """The output of a failing build whose install prefix stays absent."""
        command = [compiler(), "build", "compile-qwen4-android", "--summary", "all", "--prefix", str(root / "prefix"), *args]
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(0, done.returncode)
        self.assertFalse((root / "prefix").exists())
        return done.stdout + done.stderr

    def stub_ndk(self, root: Path) -> Path:
        """An NDK of stubs: the build prints both commands, then ends without a libdl to link."""
        host = {"darwin": "darwin", "win32": "windows"}.get(sys.platform, "linux") + "-x86_64"
        usr = root / "ndk/toolchains/llvm/prebuilt" / host / "sysroot/usr"
        for name in ("lib/aarch64-linux-android/28/libc.so", "include/vulkan/vulkan_core.h"):
            (usr / name).parent.mkdir(parents=True)
            (usr / name).write_text("")
        return root / "ndk"

    def test_a_missing_ndk_is_refused_by_name(self):
        """No NDK, or a folder that is not one, stops the step before anything compiles."""
        with tempfile.TemporaryDirectory() as folder:
            for args in ((), (f"-Dandroid-ndk={folder}",)):
                out = self.build(Path(folder), *args)
                self.assertIn("AndroidNdkMissing", out)
                self.assertNotIn("+- compile", out)

    def test_placeholder_shaders_reach_no_artifact(self):
        """Without shaders the images are empty: both programs are compiled and neither has an install step."""
        with tempfile.TemporaryDirectory() as folder:
            out = self.build(Path(folder), f"-Dandroid-ndk={self.stub_ndk(Path(folder))}")
            self.assertIn("+- compile exe vulkan_tf", out)
            self.assertIn("+- compile test", out)
            self.assertNotIn("+- install", out)

    def test_both_programs_link_libdl_from_the_ndk(self):
        """Each program's own command names dl and the API 28 library folder, which holds Bionic's libdl."""
        with tempfile.TemporaryDirectory() as folder:
            ndk = self.stub_ndk(Path(folder))
            out = self.build(Path(folder), f"-Dandroid-ndk={ndk}", "--verbose").replace("\\\\", "\\")
            library = str(next(ndk.glob("toolchains/llvm/prebuilt/*/sysroot/usr/lib/aarch64-linux-android/28")))
            for name in ("vulkan_tf", "test"):
                commands = [line for line in out.splitlines() if f"--name {name} " in line and "aarch64-linux-android.28" in line]
                self.assertTrue(commands, f"no command for {name}: {out[-2000:]}")
                for command in commands:
                    self.assertRegex(command, r"\s-ldl\s", name)
                    self.assertRegex(command, r"\s-L\s*[\"']?" + re.escape(library), name)


class BuildOptionHarnessTests(unittest.TestCase):
    def test_unavailable_options_match_host_registration_guards(self):
        timing = {"startup-states-counts", "imprint-ops-counts"}
        for platform, expected in (
            ("win32", timing | {"h3-cuda-filter"}),
            ("linux", set()),
            ("darwin", set()),
            ("freebsd", timing),
        ):
            with self.subTest(platform=platform):
                self.assertEqual(expected, unavailable_on_host(platform))

    def test_unregistered_option_is_detected_on_windows(self):
        gate = BuildOptionTests("test_every_declared_option_is_available_here")
        gated = ("h3-cuda-filter", "startup-states-counts", "imprint-ops-counts")
        options = {name: [] for name in (*gated, "unregistered-option")}
        with patch.object(sys, "platform", "win32"), \
                patch.object(gate, "listed", return_value={}), \
                patch(__name__ + ".declared", return_value=options):
            with self.assertRaises(AssertionError) as error:
                gate.test_every_declared_option_is_available_here()
        self.assertIn("unregistered-option", str(error.exception))
        for name in gated:
            self.assertNotIn(name, str(error.exception))

    def test_failed_acceptance_command_is_rejected(self):
        """A failed command without the words invalid option must still fail the acceptance test."""
        listing = subprocess.CompletedProcess([], 0, "  -Dfuzz-optimize=[enum]\n", "")
        failed = subprocess.CompletedProcess([], 1, "", "configuration failed")
        gate = BuildOptionTests("test_every_declared_option_is_accepted")
        with patch(__name__ + ".compiler", return_value="zig"), \
                patch(__name__ + ".declared", return_value={"fuzz-optimize": []}), \
                patch.object(subprocess, "run", side_effect=[listing, failed]):
            with self.assertRaises(subprocess.CalledProcessError):
                gate.test_every_declared_option_is_accepted()

    def test_acceptance_passes_valid_values_for_both_optimize_enums(self):
        """Both OptimizeMode options receive a valid value rather than the generic string placeholder."""
        gate = BuildOptionTests("test_every_declared_option_is_accepted")
        options = {"optimize": "enum", "fuzz-optimize": "enum"}
        with patch.object(gate, "listed", return_value=options), \
                patch(__name__ + ".declared", return_value={name: [] for name in options}), \
                patch(__name__ + ".build_help", return_value="") as help_command:
            gate.test_every_declared_option_is_accepted()
        self.assertEqual(("-Doptimize=fast", "-Dfuzz-optimize=safe"), help_command.call_args.args)

    def test_enum_without_a_valid_value_is_rejected(self):
        """A newly declared enum needs a valid test value before the acceptance command can run."""
        gate = BuildOptionTests("test_every_declared_option_is_accepted")
        with patch.object(gate, "listed", return_value={"new-mode": "enum"}), \
                patch(__name__ + ".declared", return_value={"new-mode": []}), \
                patch(__name__ + ".build_help", return_value="") as help_command:
            with self.assertRaises(AssertionError):
                gate.test_every_declared_option_is_accepted()
            help_command.assert_not_called()
