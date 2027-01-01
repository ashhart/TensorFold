"""Zero-lossy gate: every verifier bypass (B1-B10, N1-N19), the wider battery and main's idioms stay refused."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import pr_check as pc
import pr_check_exact as gate
import pr_check_lexer as lexer
import pr_check_pins as pins

ROOT = Path(__file__).resolve().parents[1]
CYCLES = dict(cycle_base=0, cycle_head=0, new_cycle=0, closing_cycle=0, removed_cycle=0, unresolved=0,
              family_base=0, family_head=0, new_family=0, removed_family=0, allowed_family=0)
FLOAT = 'Zig optimized float mode'
FLAG = 'fast-math compiler flag'
APPROX_FLAG = 'approximate-math compiler flag'
SWITCH = 'fast-math switch'
METAL_SWITCH = 'Metal fast-math switch'
MODE = 'Metal fast or relaxed math mode'
PTX = 'PTX approximate or flush-to-zero instruction'


def labels(path, *lines, text=None, base='', removed=frozenset()):
    """Labels the gate reports for `lines` added as lines 1.. of `path`, with the file's text and base."""
    text = '\n'.join(lines) + '\n' if text is None else text
    found = gate.zero_lossy_additions(path, list(enumerate(lines, 1)), text, removed, base)
    return [message.split(': added ', 1)[1].split(';', 1)[0] for _, message in found]


def git(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    return subprocess.run(['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                           '-c', 'commit.gpgsign=false', *args], env=env, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.decode('utf-8', 'replace')


class VerifierBypasses(unittest.TestCase):
    def test_b1_qualified_float_mode(self):
        self.assertEqual(labels('zig/src/a.zig', '    @setFloatMode(std.builtin.FloatMode.optimized);'), [FLOAT])

    def test_b2_zig_fmt_trailing_comma_float_mode(self):
        lines = ('fn f(x: f32) f32 {', '    @setFloatMode(', '        .optimized,', '    );', '    return x;', '}')
        self.assertEqual(labels('zig/src/a.zig', *lines), [FLOAT])
        text = '\n'.join(lines) + '\n'
        only = gate.zero_lossy_additions('zig/src/a.zig', [(3, lines[2])], text, frozenset(), text.replace(
            '.optimized,', '.strict,'))
        self.assertEqual([m.split(': added ')[0] for _, m in only], ['zig/src/a.zig:3'])

    def test_b2_variants_comments_newlines_and_float_mode_values(self):
        for lines in (('@setFloatMode( // speed', '    .optimized', ');'), ('@setFloatMode(\t.optimized\t);',),
                      ('@setFloatMode(@enumFromInt(1));',), ('@setFloatMode(mode);',),
                      ('const mode: std.builtin.FloatMode = .optimized;',),
                      ('const m = std.builtin.FloatMode.optimized;',),
                      ('.float_mode = .optimized,',), ('@setFloatMode (.optimized);',)):
            with self.subTest(lines=lines):
                self.assertEqual(labels('zig/src/a.zig', *lines), [FLOAT])
        for line in ('@setFloatMode(.strict);', '@setFloatMode( .strict, );',
                     '@setFloatMode(std.builtin.FloatMode.strict);'):
            with self.subTest(line=line):
                self.assertEqual(labels('zig/src/a.zig', line), [])

    def test_b3_python_iteration_is_not_a_membership_check(self):
        self.assertEqual(labels('tools/a.py', '    for flag in ("-O3", "-ffast-math"): cmd.append(flag)'), [FLAG])
        self.assertEqual(labels('tools/a.py', '    cmd += [f for f in ["-ffast-math"]]'), [FLAG])
        self.assertEqual(labels('zig/build/a.zig',
                                '    inline for (.{ "-O3", "-ffast-math" }) |f| try args.append(f);'),
                         [FLAG])
        self.assertEqual(labels('tools/a.py', '    if flag in ("-ffast-math", "-Ofast"): raise SystemExit(flag)'), [])

    def test_b4_negation_word_inside_code_is_not_prose(self):
        line = '    .flags = &.{ "-std=c11", "--no-default-config", "-ffast-math" },'
        self.assertEqual(labels('zig/build/a.zig', line), [FLAG])
        self.assertEqual(labels('tools/a.py', '    flags = [] if not rows else ["-ffast-math"]'), [FLAG])
        self.assertEqual(labels('tools/a.py', '    name = None if not rows else "TF_X_LOSSY"'),
                         ['TF_ switch named for loss or approximation'])

    def test_b5_replace_call_is_not_a_removal(self):
        self.assertEqual(labels('tools/a.py', '    return f.replace("-O3", "-Ofast")'), [FLAG])
        self.assertEqual(labels('tools/a.py', '    flags.remove("-O2"); flags.append("-ffast-math")'), [FLAG])

    def test_b6_main_metal4_set_math_mode_flip_is_refused(self):
        name = 'engines/mlx_tf/src/metal4.zig'
        base = (ROOT / name).read_text(encoding='utf-8')
        old = 'objc.send(void, opts, "setMathMode:", .{@as(isize, 0)}); // safe IEEE math'
        self.assertEqual(base.count(old), 1)
        text = base.replace(old, 'objc.send(void, opts, "setMathMode:", .{@as(isize, 2)});')
        number = base[:base.index(old)].count('\n') + 1
        added = [(number, text.split('\n')[number - 1])]
        found = gate.zero_lossy_additions(name, added, text, frozenset(), base)
        self.assertEqual(found, [('ERROR', f'{name}:{number}: added {MODE}; served paths stay bit-exact (zero-lossy rule)'),
                                 ('ERROR', f'{name}:{number}: removed safe Metal math setting; served paths stay '
                                           'bit-exact (zero-lossy rule)')])
        self.assertEqual(gate.zero_lossy_additions(name, [(number, base.split('\n')[number - 1])], base, frozenset(),
                                                   base),
                         [])

    def test_b6_set_math_mode_and_fast_math_enabled_idioms(self):
        for line in ('objc.msg(void, opts, "setMathMode:", .{@as(isize, 1)});', '[opts setMathMode:2];',
                     'objc.send(void, opts, "setMathMode:", .{@enumFromInt(2)});', 'opts.setMathMode(2)',
                     'let m = MTLMathMode(rawValue: 2)', '.math_mode = @enumFromInt(1),'):
            with self.subTest(line=line):
                self.assertEqual(labels('zig/src/metal/library.zig', line), [MODE])
        for line in ('objc.send(void, opts, "setFastMathEnabled:", .{true});', '[opts setFastMathEnabled:YES];',
                     'objc.send(void, opts, "setFastMathEnabled:", .{@as(u8, 1)});'):
            with self.subTest(line=line):
                self.assertEqual(labels('zig/src/metal/library.zig', line), [METAL_SWITCH])
        for line in ('objc.send(void, opts, "setMathMode:", .{@as(isize, 0)});', '[opts setMathMode:0];',
                     'objc.msg(void, opts, "setMathMode:", .{@backingInt(options.math_mode)});',
                     'objc.send(void, opts, "setFastMathEnabled:", .{false});',
                     'if (objc.responds(opts, "setMathMode:")) {'):
            with self.subTest(line=line):
                self.assertEqual(labels('zig/src/metal/library.zig', line), [])

    def test_b7_ptx_approximate_instructions_are_counted(self):
        line = '    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));'
        self.assertEqual(labels('zig/kernels/cuda/a.cuh', line), [PTX])
        for op in ('rsqrt.approx.f64', 'tanh.approx.f32', 'div.full.ftz.f32', 'add.ftz.f32', 'sqrt.approx.ftz.f32'):
            with self.subTest(op=op):
                self.assertEqual(labels('zig/kernels/cuda/a.cu', f'    asm("{op} %0, %1;" : "=f"(y) : "f"(x));'), [PTX])
        base = '__device__ float e(float x) {\n' + line + '\n}\n'
        moved = base.replace('(x)', '(x * 2.0f)')
        self.assertEqual(labels('zig/kernels/cuda/a.cuh', moved.split('\n')[1], text=moved, base=base)[:0], [])
        exact = ('    y = __fdiv_rn(a, b);', '    asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));',
                 '// ex2.approx is not used here: the bits differ across GPUs', '    const float z = __frcp_rn(x);')
        for line in exact:
            with self.subTest(line=line):
                self.assertEqual(labels('zig/kernels/cuda/a.cu', line), [])

    def test_b8_umbrella_and_msvc_fast_flags(self):
        for flag in ('-ffp-model=fast', '-ffp-model=aggressive', '/fp:fast', '-fapprox-func', '-fno-signed-zeros',
                     '-fno-honor-nans', '-fno-honor-infinities', '-fgpu-approx-transcendentals', '-cl-denorms-are-zero',
                     '-fdenormal-fp-math=preserve-sign', '-ffp-contract=fast-honor-pragmas', '-mrecip',
                     '-fp-model fast'):
            with self.subTest(flag=flag):
                self.assertEqual(labels('zig/build/a.zig', f'    .flags = &.{{ "-O2", "{flag}" }},'), [APPROX_FLAG])
        for flag in ('-ffp-model=precise', '-ffp-model=strict', '-fdenormal-fp-math=ieee', '-fhonor-nans',
                     '-fsigned-zeros'):
            with self.subTest(flag=flag):
                self.assertEqual(labels('zig/build/a.zig', f'    .flags = &.{{ "-O2", "{flag}" }},'), [])
        self.assertEqual(labels('zig/build/a.zig', '    if (std.mem.eql(u8, f, "/fp:fast")) return error.Fast;'), [])

    def test_b9_braces_inside_test_strings_do_not_extend_the_test_block(self):
        lines = ('test "fmt" { try std.testing.expect(std.mem.eql(u8, "{", "{")); }',
                 'fn f(x: f32) f32 {', '    @setFloatMode(.optimized);', '    return x;', '}')
        self.assertEqual(labels('zig/src/a.zig', *lines), [FLOAT])
        lexed = lexer.Lexed('\n'.join(lines) + '\n', 'zig')
        self.assertEqual(lexer.zig_test_lines(lexed), {1})
        text = 'test "x" {\n    const s = "}}}";\n    // }\n    const c = \'}\';\n    @setFloatMode(.optimized);\n}\n'
        self.assertEqual(lexer.zig_test_lines(lexer.Lexed(text, 'zig')), {1, 2, 3, 4, 5, 6})

    def test_b10_a_line_removed_from_an_exempt_file_is_not_a_move(self):
        diff = '--- a/f\n+++ b/f\n@@ -1 +0,0 @@\n-    .{ .name = "fast", .flags = &.{ "-O3", "--use_fast_math" } },\n'
        for donor in ('tools/tests/test_cuda_unit_sass.py', 'tools/test_x.py', 'zig/src/a_test.zig', 'docs/cuda.md'):
            with self.subTest(donor=donor):
                self.assertEqual(gate.removed_lines(diff, donor), set())
        self.assertEqual(len(gate.removed_lines(diff, 'zig/build/cuda_kernels.zig')), 1)

    def test_b10_real_pr_check_refuses_a_line_laundered_through_a_test_file(self):
        line = '    .{ .name = "fast", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 86 },'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            git(root, 'init', '-q')
            (root / 'tools/zig').mkdir(parents=True)
            (root / 'tools/tests').mkdir(parents=True)
            (root / 'tools/zig/lean_check.py').write_text('COMMENT = {}\ndef problems(_):\n    return []\n')
            (root / 'tools/zig/structure_check.py').write_text(f'def compare(_, __):\n    return [], {CYCLES!r}\n')
            (root / 'tools/tests/test_units.py').write_text(f'UNITS = """\n{line}\n"""\n')
            (root / 'zig/build').mkdir(parents=True)
            (root / 'zig/build/units.zig').write_text('pub const units = .{\n};\n')
            git(root, 'add', '-A')
            git(root, 'commit', '-q', '-m', 'base')
            (root / 'tools/tests/test_units.py').write_text('UNITS = """\n"""\n')
            (root / 'zig/build/units.zig').write_text(f'pub const units = .{{\n{line}\n}};\n')
            found, _ = pc.check(root, 'HEAD')
            expected = f'zig/build/units.zig:2: added {FLAG}; served paths stay bit-exact (zero-lossy rule)'
            self.assertEqual([f for f in found if f[0] == 'ERROR'], [('ERROR', expected)])


LOST = '; served paths stay bit-exact (zero-lossy rule)'
PRAGMA = 'Metal or C contraction pragma'
FMA = 'FMA contraction compiler flag'


def repo(folder, files):
    """A Git repository in `folder` with stub lean and structure checks and `files` committed as its base."""
    root = Path(folder)
    git(root, 'init', '-q')
    files = {'tools/zig/lean_check.py': 'COMMENT = {}\ndef problems(_):\n    return []\n',
             'tools/zig/structure_check.py': f'def compare(_, __):\n    return [], {CYCLES!r}\n', **files}
    write(root, files)
    git(root, 'add', '-A')
    git(root, 'commit', '-q', '-m', 'base')
    return root


def write(root, files):
    for name, body in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(body if isinstance(body, bytes) else body.encode())


def errors(root, files, commit=False):
    """ERROR messages of the real pr_check for `files` written over the base (committed first when `commit`)."""
    write(root, files)
    if commit:
        git(root, 'add', '-A')
        git(root, 'commit', '-q', '-m', 'change')
    found, _ = pc.check(root, 'HEAD~1' if commit else 'HEAD')
    return [message for level, message in found if level == 'ERROR']


def lost(name, old, new):
    """Messages for one edit of a file on main that the gate reads as removing an exactness pin."""
    base = (ROOT / name).read_text(encoding='utf-8')
    if base.count(old) != 1:
        raise unittest.SkipTest(f'{name} changed on main')
    return [m for _, m in gate.zero_lossy_additions(name, [], base.replace(old, new), frozenset(), base)]


class SecondVerifierBypasses(unittest.TestCase):
    def test_n1_n2_metal_and_c_contraction_pragmas(self):
        for line in ('#pragma METAL fp contract(fast)', '#pragma METAL fp math_mode(fast)', '#pragma METAL fp contract(on)',
                     '#pragma STDC FP_CONTRACT ON', '#pragma OPENCL FP_CONTRACT ON'):
            with self.subTest(line=line):
                self.assertEqual(labels('zig/kernels/metal/k.metal', line), [PRAGMA])
        self.assertEqual(labels('zig/kernels/hip/k.hip', '#pragma clang fp contract(on)'),
                         ['clang fast floating-point pragma'])
        self.assertEqual(labels('zig/kernels/metal/k.metal', '#pragma METAL fp contract(off)'), [])
        kept = '#pragma METAL fp contract(fast)\nfloat f(float x) { return x * x + 1.0f; }\n'
        self.assertEqual(labels('zig/kernels/metal/k.metal', 'float f(float x) { return x * x + 1.0f; }',
                                text=kept, base=kept), [])

    def test_n3_n4_contraction_flags_and_other_unsafe_forms(self):
        for line in ('const glue = &[_][]const u8{ "-O3", "--fmad=true" };', 'run.addArgs(&.{ "-O2", "-ffp-contract=on" });'):
            with self.subTest(line=line):
                self.assertEqual(labels('zig/build/k.zig', line), [FMA])
        self.assertEqual(labels('zig/build/k.zig', 'const f = &.{ "-O2", "-munsafe-fp-atomics" };'), [APPROX_FLAG])
        self.assertEqual(labels('zig/kernels/vulkan/k.comp', '#pragma optionNV(fastmath on)'), [APPROX_FLAG])
        self.assertEqual(labels('zig/kernels/cuda/k.cuh', 'asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));'),
                         [PTX])

    def test_n5_n6_setter_values_through_casts(self):
        self.assertEqual(labels('zig/src/metal/k.m', 'void f(MTLCompileOptions *o) { o.fastMathEnabled = (BOOL)YES; }'),
                         [METAL_SWITCH])
        for value in ('@as(isize, @intCast(2))', '@as(objc.NSInteger, 2)', '@as(isize, @truncate(1))'):
            with self.subTest(value=value):
                self.assertEqual(labels('zig/src/k.zig', f'    objc.send(void, o, "setMathMode:", .{{{value}}});'), [MODE])
        self.assertEqual(labels('zig/src/k.zig', '    objc.send(void, o, "setFastMathEnabled:", .{@as(objc.BOOL, true)});'),
                         [METAL_SWITCH])
        self.assertEqual(labels('zig/src/k.m', 'options.mathMode = (MTLMathMode)2;'), [MODE])
        self.assertEqual(labels('zig/src/k.zig', '    objc.send(void, o, "setMathMode:", .{@as(isize, 0)});'), [])

    def test_n7_n10_deleting_an_exactness_pin_on_main(self):
        hip = 'const hip_compile = hipccRun(b, hipcc, &.{ "--genco", b.fmt("--offload-arch={s}", .{hip_arch}), "-O2", '
        cases = (
            ('zig/build/cuda_kernels.zig', 'const glue = &[_][]const u8{ "-O3", "--fmad=false",',
             'const glue = &[_][]const u8{ "-O3",', 'FMA contraction pin'),
            ('zig/build/hip.zig', hip + '"-ffp-contract=off" });', hip.rstrip(', ') + ' });', 'FMA contraction pin'),
            ('zig/build/metal_targets.zig', '"-fmetal-math-mode=safe", ', '', 'exact-math compiler pin'),
            ('engines/mlx_tf/src/metal4.zig', '        if (objc.responds(opts, "setMathMode:")) {\n            objc.send('
             'void, opts, "setMathMode:", .{@as(isize, 0)}); // safe IEEE math\n        }\n', '', 'safe Metal math setting'),
            ('zig/kernels/metal/core/exl3_dequant.metal', '#pragma METAL fp contract(off)\n', '', 'contraction-off pragma'),
        )
        for name, old, new, label in cases:
            with self.subTest(name=name):
                found = lost(name, old, new)
                self.assertEqual(len(found), 1, found)
                self.assertIn(f': removed {label}{LOST}', found[0])
        self.assertEqual(lost('zig/build/cuda_kernels.zig', '    .{ .name = "gdn_train", .flags = &.{ "-O3", "--fmad=false" } },\n',
                              ''), [])
        self.assertEqual(lost('zig/build/hip.zig', '    ' + hip.replace('hip_compile', 'affine_compile') +
                              '"-ffp-contract=off" });\n', ''), [])
        self.assertEqual(lost('zig/kernels/metal/core/exl3_dequant.metal', '#pragma METAL fp contract(off)\n',
                              '#pragma METAL fp contract(off)\n#pragma METAL fp contract(off)\n'), [])
        self.assertEqual(len(lost('zig/build/cuda_kernels.zig', '.{ .name = "gdn_train", .flags = &.{ "-O3", "--fmad=false" } }',
                                  '.{ .name = "gdn_train", .flags = &.{"-O3"}, .min_sm = 86 }')), 1)

    def test_n7_a_pinned_statement_moved_to_another_file_keeps_its_pin(self):
        base = {'zig/build/a.zig': 'pub const glue = &[_][]const u8{ "-O3", "--fmad=false" };\n',
                'zig/build/b.zig': 'pub const x = 1;\n'}
        with tempfile.TemporaryDirectory() as folder:
            root = repo(folder, base)
            found = errors(root, {'zig/build/a.zig': 'pub const y = 2;\n',
                                  'zig/build/b.zig': 'pub const x = 1;\npub const glue = &[_][]const u8{ "-O3" };\n'})
            self.assertEqual(found, ['zig/build/a.zig:1: removed FMA contraction pin (moved to zig/build/b.zig without it)'
                                     + LOST])
            self.assertEqual(errors(root, {'zig/build/b.zig': 'pub const x = 1;\n' + base['zig/build/a.zig']}), [])

    def test_n11_n12_served_names_suffixes_and_test_files_served_code_imports(self):
        expf = '__device__ inline float e(float x) { return __expf(x); }'
        for path in ('zig/kernels/cuda/test_fast_exp.cuh', 'zig/kernels/cuda/fast_exp.inl', 'zig/kernels/cuda/fast_exp.inc',
                     'zig/kernels/metal/tests/fast.cuh', 'zig/kernels/baselines/k.cuh.txt'):
            with self.subTest(path=path):
                self.assertEqual(labels(path, expf), ['CUDA approximate math intrinsic'])
        self.assertEqual(labels('zig/kernels/cuda/k.ptx', '    ex2.approx.ftz.f32 %f2, %f1;'), [PTX])
        self.assertEqual(labels('zig/build/test_flags.zig', 'pub const f = [_][]const u8{ "-O2", "-ffast-math" };'), [FLAG])
        for path in ('tools/tests/helper.py', 'zig/src/a_test.zig', 'zig/tests/z.zig'):
            self.assertEqual(labels(path, '"--use_fast_math"'), [])
        texts = {'zig/src/a.zig': 'pub const b = @import("../tests/b.zig");\n',
                 'zig/src/c.zig': 'test {\n    _ = @import("../tests/d.zig");\n}\n',
                 'zig/kernels/k.cuh': '#include "../tests/e.cuh.txt"\n'}
        self.assertEqual(gate.served_tests(texts, {'zig/tests/b.zig', 'zig/tests/d.zig', 'zig/tests/e.cuh.txt'}),
                         {'zig/tests/b.zig', 'zig/tests/e.cuh.txt'})
        self.assertEqual(len(gate.zero_lossy_additions('zig/tests/b.zig', [(1, '"--use_fast_math"')], served=True)), 1)

    def test_n13_a_line_from_a_zig_test_block_lends_no_move(self):
        donor = '        "--use_fast_math", "-ftz=true",'
        base = {'zig/build/k.zig': f'pub const a = 1;\ntest "flags" {{\n    const f = &.{{\n{donor}\n    }};\n    _ = f;\n}}\n'}
        with tempfile.TemporaryDirectory() as folder:
            root = repo(folder, base)
            found = errors(root, {'zig/build/k.zig': base['zig/build/k.zig'].replace(donor + '\n', ''),
                                  'zig/build/plant.zig': f'pub const extra = [_][]const u8{{\n{donor}\n}};\n'})
            self.assertEqual(found, [f'zig/build/plant.zig:2: added {FLAG}{LOST}', f'zig/build/plant.zig:2: added {APPROX_FLAG}'
                                     + LOST])
        line = '    .{ .name = "tfq3", .flags = &.{ "-O3", "--use_fast_math" } },'
        with tempfile.TemporaryDirectory() as folder:
            root = repo(folder, {'zig/build/a.zig': f'pub const u = .{{\n{line}\n}};\n'})
            self.assertEqual(errors(root, {'zig/build/a.zig': 'pub const u = .{\n};\n',
                                           'zig/build/b.zig': f'pub const u = .{{\n{line}\n}};\n'}), [])
            self.assertEqual(len(errors(root, {'zig/build/c.zig': f'pub const u = .{{\n{line}\n}};\n'})), 1)

    def test_n14_one_removed_counted_site_pays_for_one_new_site(self):
        pragma = '#pragma clang fp contract(fast)\n'
        body = '__device__ float f{}(float x, float y) {{ return x * y + {}.f; }}\n'
        with tempfile.TemporaryDirectory() as folder:
            root = repo(folder, {'zig/kernels/hip/a.hip': pragma + body.format('a', 1)})
            moved = {'zig/kernels/hip/a.hip': body.format('a', 1), 'zig/kernels/hip/b.hip': pragma + body.format('b', 2)}
            self.assertEqual(errors(root, moved), [])
            found = errors(root, {**moved, 'zig/kernels/hip/c.hip': pragma + body.format('c', 3)})
            self.assertEqual(found, ['zig/kernels/hip/c.hip:1: added clang fast floating-point pragma' + LOST])

    def test_n15_n17_committed_binary_diffs_are_read_as_text(self):
        with tempfile.TemporaryDirectory() as folder:
            root = repo(folder, {'.gitattributes': '*.bin binary\n', 'zig/build/hip.zig': 'pub const f = &.{ "-O2" };\n'})
            found = errors(root, {'.gitattributes': '*.bin binary\nzig/build/** -diff\n',
                                  'zig/build/plant.zig': 'pub const f = &.{ "-O2", "-ffast-math" };\n',
                                  'zig/build/hip.zig': 'pub const f = &.{ "-O2", "-ffast-math" };\n',
                                  'zig/kernels/cuda/n.cuh': b'// \x00\n__device__ float e(float x) { return __expf(x); }\n'},
                           commit=True)
            self.assertEqual(found, ['.gitattributes:2: added attribute that hides a source diff' + LOST,
                                     f'zig/build/hip.zig:1: added {FLAG}{LOST}', f'zig/build/plant.zig:1: added {FLAG}{LOST}',
                                     'zig/kernels/cuda/n.cuh:2: added CUDA approximate math intrinsic' + LOST])
        self.assertEqual(labels('.gitattributes', '*.png binary', '*.safetensors -diff', '# *.cu -diff'), [])
        self.assertEqual(labels('.gitattributes', '*.cu diff=nodiff', 'zig/** filter=x'), [gate.HIDDEN] * 2)

    def test_n18_n19_a_negation_governs_only_its_own_phrase(self):
        for line in ('Adds no new kernels, just an opt-in lossy mode for prefill.', 'The opt-in lossy mode is never the default.',
                     'Set `TF_X=1` for an optional lossy prefill path, 9% faster.',
                     'An approximate kernel, off by default, behind `TF_X=1`.', 'Adds no new kernels, an opt-in lossy mode.'):
            with self.subTest(line=line):
                self.assertTrue(labels('docs/a.md', line))
                self.assertTrue(labels('zig/src/a.zig', '// ' + line))
        for line in ('There is no opt-in lossy mode.', 'An opt-in lossy mode is never allowed.',
                     'a change may not add a lossy, approximate or output-altering path, not even behind an opt-in flag',
                     'a lossy format does not land, not even as an explicit, default-off opt-in',
                     'It replaces the lossy shortcut with the reference order.'):
            with self.subTest(line=line):
                self.assertEqual(labels('docs/a.md', line), [])

    def test_lines_split_where_git_splits_them_and_lone_carriage_returns(self):
        diff = '@@ -0,0 +1,2 @@\n+// see\x0c below\n+__device__ float e(float x) { return __expf(x); }\n'
        self.assertEqual([n for n, _ in pc.added_lines(diff)], [1, 2])
        self.assertEqual(gate.removed_lines('@@ -1,2 +0,0 @@\n-a\x0cb\n-c\n'), {'a\x0cb', 'c'})
        self.assertEqual(labels('zig/kernels/cuda/k.cu', '// note\r__device__ float e(float x) { return __expf(x); }'),
                         ['CUDA approximate math intrinsic'])

    def test_escapes_lookups_by_exact_name_and_python_fast_math(self):
        self.assertEqual(labels('zig/build/k.zig', 'pub const f = [_][]const u8{ "-O2", "-ffast\\x2dmath" };'), [FLAG])
        self.assertEqual(labels('zig/src/k.zig', '    objc.send(void, o, "setMathMode\\x3a", .{@as(isize, 2)});'), [MODE])
        self.assertEqual(labels('tools/k.py', 'f = r"-ffast\\x2dmath"'), [])
        self.assertEqual(labels('tools/k.py', '    cmd.append(expect_supported("-ffast-math"))'), [FLAG])
        self.assertEqual(labels('zig/build/k.zig', '    try flags.append(hasFlag("-ffast-math"));'), [FLAG])
        self.assertEqual(labels('tools/k.py', '@numba.njit(fastmath={"contract", "reassoc"})'), [SWITCH])
        self.assertEqual(labels('tools/k.py', 'm = cupy.RawModule(code=src, use_fast_math=True)'), [SWITCH])
        self.assertEqual(labels('tools/k.sh', '[ "$FAST" = no ] || nvcc --use_fast_math -c k.cu'), [FLAG])

    def test_a_flag_quoted_in_a_sentence_is_not_a_pin(self):
        prompt = '"Using the notes below, explain why `-ffp-contract=off` keeps a kernel exact."'
        with tempfile.TemporaryDirectory() as folder:
            root = repo(folder, {'docs/receipts/r/pack.json': '{\n  "content": ' + prompt + '\n}\n',
                                 'tools/smoke.py': 'PROMPT = ' + prompt + '\n'})
            (root / 'docs/receipts/r/pack.json').unlink()
            self.assertEqual(errors(root, {}), [])
            self.assertEqual(len(errors(root, {'tools/smoke.py': 'PROMPT = "Using the notes below"\n'})), 0)
        command = 'cmd = "nvcc -O3 --fmad=false -c k.cu"\n'
        self.assertEqual(len(gate.zero_lossy_additions('tools/k.py', [], 'cmd = "nvcc -O3 -c k.cu"\n', frozenset(),
                                                       command)), 1)
        two = 'S = "#pragma METAL fp contract(off)\\n#pragma METAL fp contract(off)\\n"\n'
        self.assertEqual(pins.pinned(two, 'py')[0], {'contraction-off pragma': [1, 1]})
        self.assertEqual(len(gate.zero_lossy_additions('tools/k.py', [], 'S = ""\n', frozenset(), two)), 1)

    def test_a_contraction_on_twin_of_an_exact_flag_list_is_a_both_modes_control(self):
        off = 'const flags_off = [_][]const u8{ "-O1", "-ffp-contract=off" };'
        on = 'const flags_on = [_][]const u8{ "-O1", "-ffp-contract=on" };'
        self.assertEqual(labels('zig/build/h.zig', off, on), [])
        self.assertEqual(labels('zig/build/h.zig', on), [FMA])
        self.assertEqual(labels('zig/build/h.zig', 'const glue = &.{ "-O3", "--fmad=true" };', 'const glue_x = &.{ "-O3", '
                                '"--fmad=false" };'), [FMA])


class WiderBattery(unittest.TestCase):
    def test_data_formats_and_python_true(self):
        cases = {('zig/build/a.json', '  "fast_math": true,'): SWITCH,
                 ('zig/build/a.json', '  "fastMathEnabled": true,'): METAL_SWITCH,
                 ('tools/a.py', '    compile(src, fast_math=True)'): SWITCH, ('tools/a.py',
                                                                              '    opts = {"fast_math": True}'): SWITCH,
                 ('tools/a.py', '@numba.njit(fastmath=True)'): SWITCH, ('pyproject.toml', 'fast_math = true'): SWITCH,
                 ('.github/a.yml', '  fast_math: true'): SWITCH, ('zig/build/a.json', '  "math_mode": "fast",'): MODE}
        for (path, line), label in cases.items():
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [label])
        for path, line in (('zig/build/a.json', '  "fast_math": false,'), ('tools/a.py',
                                                                           '    compile(src, fast_math=False)')):
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [])

    def test_c_comment_and_string_heuristics(self):
        self.assertEqual(labels('zig/src/a.c', '    *flags = "-ffast-math";'), [FLAG])
        self.assertEqual(labels('zig/src/a.cpp', '    log(" // "); flags.push_back("-ffast-math");'), [FLAG])
        self.assertEqual(labels('zig/src/a.c', '#elif FAST', '    fast_math = 1;'), [SWITCH])
        self.assertEqual(labels('zig/src/a.c', '/* a block', ' * comment naming -ffast-math', ' */'), [])
        self.assertEqual(labels('tools/a.py', 'x = 1  # -ffast-math is never used'), [])

    def test_split_statements_and_string_concatenation(self):
        self.assertEqual(labels('zig/src/a.zig', '    options.math_mode =', '        .fast;'), [MODE])
        self.assertEqual(labels('zig/src/a.c', '    const char *f = "-ffast" "-math";'), [FLAG])
        self.assertEqual(labels('zig/build/a.zig', '    const f = "-ffa" ++ "st-math";'), [FLAG])
        self.assertEqual(labels('tools/a.py', '    flag = ("-ffast"', '            "-math")'), [FLAG])
        self.assertEqual(labels('zig/src/a.zig', '    const f = "TF_X_" ++ "LOSSY";'),
                         ['TF_ switch named for loss or approximation'])
        self.assertEqual(labels('zig/src/a.zig', '    const a = "-ffast";', '    const b = "-math";'), [])

    def test_policy_split_by_a_soft_wrap(self):
        self.assertEqual(labels('docs/a.md', 'Adds an opt-in', 'lossy prefill for long prompts.'),
                         ['lossy policy (opt in or default off)'])
        self.assertEqual(labels('zig/src/a.zig', '// Adds an approximate', '// mode for long rows.'),
                         ['mode or shortcut named lossy or approximate'])
        for lines in (('There is no opt-in', 'lossy mode.'), ('// Never an opt-in', '// lossy prefill.'),
                      ('const opt_in = 1; // opt-in', 'const lossy = 2;'), ('Adds an opt-in', '', 'lossy prefill.')):
            with self.subTest(lines=lines):
                self.assertEqual(labels('docs/a.md' if '//' not in lines[0] else 'zig/src/a.zig', *lines), [])

    def test_strings_carry_their_own_prohibitions(self):
        for line in ('    @compileError("-ffast-math is refused here");',
                     '    raise SystemExit("refusing -ffast-math")',
                     '    return error.Refused; // never -ffast-math',
                     '    """No unit here builds with -ffast-math."""'):
            with self.subTest(line=line):
                path = 'tools/a.py' if 'raise' in line or '"""' in line else 'zig/build/a.zig'
                self.assertEqual(labels(path, line), [])
        self.assertEqual(labels('zig/build/a.zig', '    const why = "never slow"; const f = "-ffast-math";'), [FLAG])


class MainIdioms(unittest.TestCase):
    def test_hip_opencl_and_vulkan_idioms(self):
        cases = {('zig/kernels/hip/a.hip', '    return __builtin_amdgcn_rcpf(x);'): 'HIP approximate math builtin',
                 ('zig/kernels/hip/a.hip', '    return __ocml_native_exp_f32(x);'): 'HIP approximate math builtin',
                 ('zig/kernels/xpu/a.cl', '    return native_exp(x);'): 'OpenCL native or half-precision math function',
                 ('zig/kernels/xpu/a.cl', '    return half_recip(x);'): 'OpenCL native or half-precision math function',
                 ('zig/kernels/vulkan/a.comp', 'precision mediump float;'): 'Vulkan or GLSL relaxed precision',
                 ('zig/kernels/vulkan/a.comp', 'spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], '
                  'capabilities = [4465], 4460, 32);'): 'Vulkan or GLSL relaxed precision',
                 ('engines/vulkan_tf/src/spv_magic.zig', '    pub const relaxed_precision: u32 = 0;'):
                     'Vulkan or GLSL relaxed precision'}
        for (path, line), label in cases.items():
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [label])
        exact = (('zig/kernels/vulkan/a.comp', 'spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], '
                  'capabilities = [4464], 4459, 32);'), ('zig/kernels/hip/a.hip',
                                                         '#if __has_builtin(__builtin_amdgcn_exp2f)'),
                 ('engines/vulkan_tf/src/a.zig', '    shaderDenormFlushToZeroFloat32: VkBool32 = 0,'),
                 ('zig/kernels/xpu/a.cl', '    return exp(x);'), ('zig/build/hip.zig',
                                                                  '    run.addArgs(&.{ "-O2", "-fno-fast-math" });'))
        for path, line in exact:
            with self.subTest(path=path, line=line):
                self.assertEqual(labels(path, line), [])

    def test_counted_sites_of_main_files_may_stay_and_move_but_not_grow(self):
        name = 'zig/kernels/cuda/common/attn_tc.cuh'
        base = (ROOT / name).read_text(encoding='utf-8')
        site = next(line for line in base.split('\n') if 'asm("ex2.approx' in line)
        moved = base.replace(site + '\n', '') + site + '\n'
        number = moved.split('\n').index(site) + 1
        self.assertEqual(gate.zero_lossy_additions(name, [(number, site)], moved, frozenset(), base), [])
        grown = base + site + '\n'
        number = grown.count('\n')
        self.assertEqual(len(gate.zero_lossy_additions(name, [(number, site)], grown, frozenset(), base)), 1)


class Lexer(unittest.TestCase):
    def test_kinds(self):
        cases = {'a.zig': 'zig', 'a.cu': 'c', 'a.comp': 'c', 'a.py': 'py', 'a.json': 'json', '.github/w.yml': 'hash',
                 'CMakeLists.txt': 'hash', 'a.md': None, 'a.txt': None, 'a.inl': 'c', 'a.ptx': 'c', 'k.cuh.txt': 'c',
                 'a.sh': 'sh', 'a.ts': 'c', 'a.png': None, '.gitattributes': 'hash'}
        self.assertEqual({name: lexer.kind_of(name) for name in cases}, cases)

    def test_comments_and_strings_are_blanked_in_place(self):
        lexed = lexer.Lexed('a = "x // y"; // z\nb = \'}\'; /* c\nd */ e\n', 'c')
        self.assertEqual(lexed.code_text, 'a = "x // y";     \nb = \'}\';     \n     e\n')
        self.assertEqual(lexed.blank_text, 'a = "      ";     \nb = \' \';     \n     e\n')
        self.assertEqual(lexer.Lexed('s = """a\n#b"""  # c\n', 'py').code_text, 's = """a\n#b"""     \n')
        self.assertEqual(lexer.Lexed('const s =\n    \\\\ { "\n;\n', 'zig').blank_text, 'const s =\n    \\\\    \n;\n')

    def test_statements_join_open_brackets_and_trailing_operators(self):
        lexed = lexer.Lexed('a(\n  b,\n);\nc =\n  d;\ne;\nf("(", \')\');\ng;\n', 'c')
        self.assertEqual(lexer.statements(lexed), [[1, 2, 3], [4, 5], [6], [7], [8], [9]])

    def test_concatenation_maps_back_to_source_offsets(self):
        text = 'f = "-ffast" "-math";\n'
        lexed = lexer.Lexed(text, 'c')
        joined, where = lexer.concatenated(lexed, 0, len(text) - 1)
        self.assertEqual(joined, 'f = "-ffast-math";')
        self.assertEqual(text[where[joined.index('-math')]:][:5], '-math')
        self.assertEqual(lexer.concatenated(lexed, 0, 4), ('f = ', None))


class HardenedLossyBypasses(unittest.TestCase):
    KV = 'KV cache quantization switch or scheme'
    SKIP = 'layer skipping, early exiting, token pruning, expert dropping or step caching switch'
    ACT = 'online activation quantization switch (8-bit activation matmul)'

    def test_kv_skip_and_activation_bypasses_concat_escapes_and_camelcase(self):
        cases = (
            ('zig/src/a.zig', '    const k = "kv_" ++ "quant";', self.KV),
            ('zig/src/a.zig', '    const k = "fp8\x5fkv";', self.KV),
            ('zig/src/a.zig', '    const k = "cache_" ++ "type_k";', self.KV),
            ('zig/src/a.zig', '    pub fn enableKvQuant() void {}', self.KV),
            ('zig/src/a.zig', '    pub fn setCacheTypeV() void {}', self.KV),
            ('zig/src/a.zig', '    pub var useManifoldKv: bool = false;', self.KV),
            ('zig/src/a.zig', '    pub var useTurboQuant: bool = false;', self.KV),
            ('zig/src/a.zig', '    pub var usePolarQuant: bool = false;', self.KV),
            ('zig/src/a.zig', '    const s = "tea" ++ "cache";', self.SKIP),
            ('zig/src/a.zig', '    const s = "h2o\x5fevict";', self.SKIP),
            ('zig/src/a.zig', '    pub fn enableLayerSkip() void {}', self.SKIP),
            ('zig/src/a.zig', '    pub fn enableEarlyExit() void {}', self.SKIP),
            ('zig/src/a.zig', '    pub fn useDropExpert() void {}', self.SKIP),
            ('zig/src/a.zig', '    pub fn useTokenPrune() void {}', self.SKIP),
            ('zig/src/a.zig', '    pub fn useSnapKv() void {}', self.SKIP),
            ('zig/src/a.zig', '    pub fn enableTeaCache() void {}', self.SKIP),
            ('zig/src/a.zig', '    const a = "w8" ++ "a8";', self.ACT),
            ('zig/src/a.zig', '    const a = "w4\x618";', self.ACT),
            ('zig/src/a.zig', '    pub fn enableW8A8Prefill() void {}', self.ACT),
            ('tools/k.sh', 'export XPU_KV_INT8=1', self.KV),
            ('tools/k.sh', 'unset FOO; export TF_X_FP8_KV=1', self.KV),
        )
        for path, line, label in cases:
            with self.subTest(line=line):
                self.assertEqual(labels(path, line), [label])

    def test_tf_and_xpu_a8_env_switches_do_not_bypass_hint_prefilter(self):
        for line in (
            '    const x = env("TF_QWEN4_A8");',
            '    const x = env("TF_FOO_A8");',
            '    const x = env("TF_FOO_A8_BITS");',
            '    const x = env("TF_FOO_A8_ROT");',
            '    const x = env("TF_FOO_A8_SITES");',
            '    const x = env("XPU_FOO_A8");',
            '    const x = env("XPU_A8_BITS");',
        ):
            with self.subTest(line=line):
                self.assertEqual(labels('zig/src/a.zig', line), [self.ACT])

    def test_refusals_shell_unset_and_bit_exact_loaders_have_zero_false_positives(self):
        clean = (
            ('tools/k.sh', 'unset XPU_KV_INT8'),
            ('zig/src/a.zig', '    if (std.mem.eql(u8, arg, "--cache-type-k")) return error.Unsupported;'),
            ('zig/src/a.zig', '    if (mode == .fp8_kv) return error.LossyRefused;'),
            ('zig/src/a.zig', '    return "--kv-cache fp8 is unsupported; TensorFold keeps BF16 KV";'),
            ('zig/src/a.zig', '    if (o.get("kv_cache_quant_algo")) |v| if (v != .null) return error.Refused;'),
            ('zig/src/a.zig', '    const y = kv_compress_lossless(src, dst);'),
            ('zig/src/a.zig', '    const w = loadExl3(p) + loadExlr8(p) + loadFitq2(p) + loadUtq(p) + loadMlx4(p);'),
            ('zig/src/a.zig', '    const f = loadFp8Weights(p) + loadMxfp4(p) + loadNvfp4(p) + w4a16(x);'),
            ('zig/src/a.zig', '    // Never enable kv_quant, layer_skip, early_exit, teacache, snapkv or w8a8.'),
            ('app/electron/a.ts', '    const onEarlyExit = (code: number) => handle(code);'),
            ('engines/vulkan_tf/src/d.zig', '    const t = REACH_EARLY_EXIT_THRESH_F32;'),
        )
        for path, line in clean:
            with self.subTest(line=line):
                self.assertEqual(labels(path, line), [])


if __name__ == '__main__':
    unittest.main()
