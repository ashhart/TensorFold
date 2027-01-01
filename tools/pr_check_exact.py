"""Zero-lossy gate for pr_check: an added line may not bring in a lossy, approximate or fast-math path."""
from collections import Counter
import bisect
import re
from pr_check_lexer import BINARY, Lexed, concatenated, detected, kind_of, statements, zig_test_lines
from pr_check_pins import ARG as _ARG, CAST as _CAST, LOST, cross_file, lost_pins

# Added lines are read, and removed ones for lost exactness pins and moves; this file never matches itself.
# Static reading: a value that reaches a setter only through a variable or another file is beyond this gate.

# Test sources: Python and Zig tests by name, Python under a tests/ folder, and zig/tests/. A kernel or header is
# read whatever its name; a test file that served code imports or includes is read as served (served_tests).
TEST_PATH = re.compile(r'^zig/tests/|(?:^|/)(?:[^/]*_test\.(?:py|zig)|test_[^/]*\.py|tests?/(?:[^/]+/)*[^/]+\.py)$')
# A path a source imports, embeds or includes that runs through a test folder.
REFERENCE = re.compile(r'(?:@import|@embedFile)\s*\(\s*"([^"\n]*tests?/[^"\n]*)"|#\s*include\s*[<"]([^>"\n]*tests?/[^>"\n]*)[>"]')

# What a lossy or approximate path is called, and the switch wording that offers one.
_NOUN = (r'(?:paths?|modes?|kernels?|tiers?|arithmetic|math|prefill|decode|variants?|attention|indexer|shortcuts?|folds?'
         r'|routes?|softmax|gemms?|matmuls?|reductions?)\b')
_SWITCH = r'(?:\boff[- ]by[- ]default\b|\bdefault[- ]?off\b|\bopt[- ]?in\b|\boptional\b|\bbehind\s+`?(?:TF_|--))'
# Policy wording, switches and flags that call a mode lossy or approximate (any file type, comments included).
POLICY = (
    ('lossy policy (opt in or default off)',
     re.compile(r'\b(?:opt[- ]?in|optional|default[- ]?off)[ \t]+(?:lossy|approx(?:imate)?)\b', re.I)),
    ('lossy or approximate path behind a switch', re.compile(
        r'\b(?:(?:lossy|approximate)\s+' + _NOUN + r'|(?:is|are|stays|remains)\s+(?:lossy|approximate)\b)'
        r'(?=[^.;:!?\n]{0,60}?' + _SWITCH + r')|' + _SWITCH + r'\s+\S[^.;:!?\n]{0,40}?\b(?:lossy|approximate)\s+' + _NOUN,
        re.I)),
    ('mode or shortcut named lossy or approximate',
     re.compile(r'\b(?:lossy|approx(?:imate)?)[ \t]+(?:modes?|shortcuts?)\b', re.I)),
    ('path that is not bit exact', re.compile(r'\bnon[- ]?bit[- ]?exact\b', re.I)),
    ('switch that permits loss', re.compile(r'\ballow[_-]?lossy\b', re.I)),
    ('TF_ switch named for loss or approximation', re.compile(r'\bTF_[A-Z0-9_]*(?:LOSSY|APPROX)[A-Z0-9_]*\b')),
    ('CLI flag named for loss or approximation', re.compile(r'(?<![\w-])--(?:lossy|approx)[\w-]*', re.I)),
)

# Compiler and runtime settings that let the compiler reassociate or use lower-precision math (code only).
FAST_MATH = (
    ('fast-math compiler flag', re.compile(r'(?<![\w-])(?:-ffast[-]math|-O[f]ast|--?use[_-]fast[_-]math)\b')),
    ('approximate-math compiler flag', re.compile(
        r'(?<![\w-])(?:--?ftz[= ]true|--?prec-(?:div|sqrt)[= ]false|-ffp-contract[=]fast(?:-honor-pragmas)?'
        r'|-funsafe-math-optimization[s]|-fassociative-mat[h]|-freciprocal-mat[h]|-ffinite-math-onl[y]'
        r'|-f(?:gpu|cuda)-flush-denormals-to-zer[o]|-f(?:gpu|cuda|hip)-approx-transcendental[s]'
        r'|-f?fp-model[= ](?:fast\d?|aggressive)|-fapprox-fun[c]|-fno-signed-zero[s]|-fno-honor-(?:nans|infinities)'
        r'|-fdenormal-fp-math(?:-f32)?=(?:preserve-sign|positive-zero)|-menable-unsafe-fp-mat[h]'
        r'|-mreci[p](?:=[\w,.!-]+)?'
        r'|-cl-(?:fast-relaxed-mat[h]|unsafe-math-optimization[s]|mad-enabl[e]|finite-math-onl[y]|denorms-are-zer[o]'
        r'|no-signed-zero[s])|-munsafe-fp-atomic[s])(?![\w-])|(?<![\w/])/fp:fas[t]\b'
        r'|#\s*pragma\s+(?:optionNV\s*\(\s*fast(?:math|precision)\s+o[n]|float_control\s*\(\s*precise\s*,\s*of[f]'
        r'|fp_contract\s*\(\s*o[n]|GCC\s+optimize\b[^\n]*(?:fast-mat[h]|Ofas[t]))'
        r'|\boptimize\s*\(\s*"[^"\n]*(?:fast-mat[h]|Ofas[t]|unsafe-math)')),
    # Main passes only `.strict`: any other argument, and a FloatMode named or bound `.optimized`, is refused.
    ('Zig optimized float mode', re.compile(
        r'(?<![\w.])@setFloatMode\s*\((?!\s*(?:(?:std\s*\.\s*builtin\s*\.\s*)?FloatMode\s*)?\.\s*strict\s*,?\s*\))'
        r'(?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)|\bFloatMode\s*\.\s*optimized\b'
        r'|\bFloatMode\b[^;=\n]*=\s*\.\s*optimized\b|\bfloat_?mode["\']?\s*[:=]\s*\.\s*optimized\b', re.I)),
    ('Metal fast-math switch', re.compile(
        r'\b(?:set)?[Ff]astMathEnabled\b["\']?\s*:?' + _ARG + r'\s*(?:[:=](?!=))?\s*(?:(?i:true|yes)\b|1\b)')),
    ('fast-math switch', re.compile(r'\b(?:use_?)?fast_?math\b["\']?\s*[:=]\s*(?:(?:true|yes|on)\b|1\b|[{\[])', re.I)),
    ('Metal fast or relaxed math mode', re.compile(
        r'\bMTLMathMode(?:Fast|Relaxed)\b|-fmetal-math-mode=(?:fast|relaxed)\b|\bMathMode\s*\.\s*(?:fast|relaxed)\b'
        r'|\bmath_?mode["\']?\s*[:=]\s*\.?\s*["\']?(?:fast|relaxed)\b|\bMTLMathMode\s*\(\s*rawValue\s*:\s*0*[1-9]'
        r'|\bmath_?mode["\']?\s*[:=]\s*(?:' + _CAST + r')*0*[1-9]\b'
        r'|\bsetMathMode\b:?' + _ARG + r'(?:0*[1-9]\d*|0x0*[1-9a-f]\w*)\b', re.I)),
    ('Vulkan or GLSL relaxed precision', re.compile(
        r'\bprecision\s+(?:mediump|lowp)\b|\b(?:mediump|lowp)\s+(?:float|[iu]?vec[234]|mat[234]\w*|f16\w*)\b'
        r'|\b(?i:relaxed_?precision|denorm_?flush_?to_?zero|fp_?fast_?math_?mode)\b'
        r'|\bspirv_execution_mode(?:_id)?\s*\([^;]*?\b4460\b|\bcapabilities\s*=\s*\[[^\]]*\b4465\b')),
)
# Identifier boundaries for runtime lossy switches: non-alnum or camelCase hump (never matches inside unrelated words).
_B = r'(?:(?<![A-Za-z0-9])|(?<=[a-z])(?=[A-Z]))'
_E = r'(?:(?![A-Za-z0-9])|(?=[A-Z][a-z]))'
# Runtime lossy techniques (code only): KV quantization, skipping/pruning/eviction/step-cache, online W8/W4 activations.
LOSSY_RUNTIME = (
    ('KV cache quantization switch or scheme', re.compile(
        _B + r'(?i:kv[_-]?(?:cache[_-]?)?quan[t](?!_algo\b)\w*'
        r'|(?:fp8|int8|int4|q8|q4)[_-]?k[v]|k[v][_-]?(?:fp8|int8|int4|q8|q4)'
        r'|cache[_-]?type[_-]?[kv]'
        r'|kv[_-]?dtyp[e]["\']?\s*(?<![=!<>])[:=](?!=)\s*\.?\s*["\']?(?:fp8|e4m3|e5m2|int8|int4|q8|q4)'
        r'|manifold[_-]?k[v]|turbo[_-]?quan[t]|polar[_-]?quan[t]|kiv[i]|qj[l])' + _E
        + r'|(?<![\w-])--kv-(?i:cache(?:[=\s]+|["\']\s*,\s*["\'])["\']?(?:fp8|e4m3|e5m2|int8|int4|q8|q4)|dtyp[e])\b'
        + r'|\b(?:TF|XPU)_[A-Z0-9_]*(?:KV_?QUAN[T]|FP8_?K[V]|INT8_?K[V]|INT4_?K[V]|Q8_?K[V]|Q4_?K[V]'
        + r'|KV_?FP[8]|KV_?INT[84]|KV_?Q[84]|KV[84])\b')),
    ('layer skipping, early exiting, token pruning, expert dropping or step caching switch', re.compile(
        _B + r'(?:(?i:layer[_-]?ski[p]\w*)'
        r'|(?<!\bon)(?<!reach_)(?<!REACH_)(?<!Reach)(?i:early[_-]?exi[t]\w*)'
        r'|(?i:drop[_-]?expert[s]?|expert[_-]?dro[p]\w*'
        r'|expert[_-]?top[_-]?[p]|adaptive[_-]?top[_-]?[k]'
        r'|token[_-]?prun\w*|prune[_-]?token[s]?'
        r'|kv[_-]?evic[t]\w*|evict[_-]?k[v]'
        r'|snap[_-]?k[v]|h2o[_-]?(?:evic[t]\w*|k[v]|cach[e])|streaming[_-]?ll[m]'
        r'|tea[_-]?cach[e]|first[_-]?block[_-]?cach[e]|deep[_-]?cach[e]|taylor[_-]?see[r]))' + _E
        + r'|(?<![\w-])--moe-top-[k]\b'
        + r'|\bTF_[A-Z0-9_]*(?:LAYER_?SKI[P]|EARLY_?EXI[T]|DROP_?EXPER[T]|EXPERT_?DRO[P]'
        + r'|ADAPTIVE_?TOP[K]|EXPERT_?TOP[P]|TOKEN_?PRU[N]|KV_?EVIC[T]|SNAP_?K[V]|H2O_?EVIC[T]|TEA_?CACH[E])\b')),
    ('online activation quantization switch (8-bit activation matmul)', re.compile(
        _B + r'(?i:w[48]a[8]|(?:int8|int4)[_-]?prefil[l]|prefil[l][_-]?(?:int8|int4))' + _E
        + r'|(?<![\w-])--prompt-precision(?:[=\s]+|["\']\s*,\s*["\'])["\']?int[84]\b'
        + r'|\b(?:TF|XPU)_[A-Z0-9_]*(?:W8A[8]|W4A[8]|INT8_?PREFIL[L]|PREFILL_?INT[84]'
        + r'|INT8_?DENS[E]|INT8_?MO[E]|HC_?INT[8]|A8(?:_BITS|_ROT|_SITES)?)\b')),
)
# Approximate math main already uses at known sites: a file may keep, move or edit its own, never add one more.
COUNTED = (
    ('clang fast floating-point pragma', re.compile(
        r'#\s*pragma\s+clang\s+fp\b[^\n]*?\b(?:contract\s*\(\s*(?:fast|on)\s*\)|reassociate\s*\(\s*on\s*\))')),
    ('Metal or C contraction pragma', re.compile(
        r'#\s*pragma\s+(?:METAL\s+fp\b[^\n]*?\b(?:contract\s*\(\s*(?:fast|on)\s*\)|math_mode\s*\(\s*(?:fast|relaxed)\s*\))'
        r'|(?:STDC|OPENCL)\s+FP_CONTRACT\s+(?:ON|DEFAULT)\b)')),
    ('FMA contraction compiler flag', re.compile(r'(?<![\w-])(?:--?fmad[= ]tru[e]|-ffp-contract[= ]o[n])(?![\w-])')),
    ('CUDA approximate math intrinsic', re.compile(
        r'(?<![\w.])__(?:expf|exp10f|logf|log2f|log10f|sinf|cosf|sincosf|tanf|powf|fdividef)\s*\(')),
    ('Metal fast-math function', re.compile(r'(?<![\w:])(?:metal::)?fast::\w+\s*\(')),
    ('PTX approximate or flush-to-zero instruction', re.compile(
        r'(?<![\w.])(?:ex2|lg2|sin|cos|rcp|rsqrt|sqrt|div|tanh|add|sub|mul|fma|mad|min|max|cvt|neg|abs|setp|testp)'
        r'(?:\.[a-z0-9]+)*?\.(?:approx|ftz)\b|(?<![\w.])div(?:\.[a-z0-9]+)*?\.ful[l]\b')),
    ('HIP approximate math builtin', re.compile(
        r'(?<![\w.])(?:__builtin_amdgcn_(?:rcp|rsq|exp2|log|sqrt|sin|cos|fdiv_fast)\w*|__ocml_native_\w+)\s*\(')),
    ('OpenCL native or half-precision math function', re.compile(
        r'(?<![\w.])(?:native|half)_(?:exp|exp2|exp10|log|log2|log10|sin|cos|tan|sqrt|rsqrt|recip|divide|powr)\s*\(')),
)
# A rule that forbids or rejects the thing it names: a negation in the few words before the match ...
NEGATION = re.compile(
    r"\b(?:no|not|never|zero|without|nor|neither|forbids?|forbidden|forbidding|prohibits?|prohibited|prohibiting"
    r"|rejects?|rejected|rejecting|refuses?|refused|refusing|disallows?|disallowed|bans?|banned|deny|denies"
    r"|must\s+not|cannot|can't|isn't|aren't|don't|doesn't|won't)\b", re.I)
# ... or a verb that takes the match away, when it is the verb's object ("drops X", not "replaces it with X").
REMOVAL = re.compile(r"\b(?:removes?|removed|removing|drops?|dropped|dropping|replaces?|replaced|replacing"
                     r"|reverts?|reverted|reverting|instead\s+of)\b", re.I)
GIVES = re.compile(r"\b(?:with|by|to|into|for|using|via|favou?r)\b", re.I)
# ... or a passive prohibition right after it that governs it ("X is rejected", "X must not land", not "X is never
# the default"): a negation after the match counts only with a verb that keeps X out.
_KEPT_OUT = (r"(?:be\s+)?(?:added|allowed|accepted|permitted|landed|land|shipped|ship|merged|merge|served|used|offered"
             r"|supported|qualified|introduced|enabled|exist|appear|return|an\s+option|acceptable)\b")
NEGATION_AFTER = re.compile(
    r"^[\s\"'`)\]]*(?:[\w-]+\s+){0,3}?(?:(?:is|are|stays?|remains?|must\s+be|gets?|will\s+be)\s+(?:rejected|refused"
    r"|forbidden|prohibited|banned|disallowed|removed|unsupported|unqualified)\b"
    r"|(?:must|may|can|will|shall|should|does|do|is|are)\s+(?:not|never)\s+"
    + _KEPT_OUT + r"|(?:can't|cannot|won't|mustn't|isn't|aren't|doesn't|don't)\s+" + _KEPT_OUT + ")", re.I)
# A negation reaches the match only inside its own phrase: a contrast word, or a comma before a new noun phrase.
CONTRAST = re.compile(r"\b(?:but|just|only|except|yet|whereas|although|though|plus|merely|simply|rather|while)\b"
                      r"|[\u2013\u2014(]|,\s*(?:(?:and|plus|also)\s+)?(?=(?:a|an|the|this|that|its|their|our|one|some)\b)",
                      re.I)
# Only a plain word is prose ("zero-" of "zero-lossy" too): `--no-x`, `no_fast`, `.replace(` and `!not` are code.
PROSE_WORD = re.compile(r"[\"'`(*_]*([A-Za-z]+(?:'[A-Za-z]+)?)(?:-|[\"'`)*_,.;:!?]*)")
# Cheap prefilter: a line or statement without one of these words cannot match any pattern above.
_HINT = (r'loss|approx|exact|fast|math|ftz|prec|reassoc|floatmode|optimized|__\w+f\s*\(|native_|half_|amdgcn|denorm'
         r'|mediump|lowp|fp-model|fp:|signed-zero|honor-|recip|mad-|unsafe|446[05]|transcendental|fmad|fp-contract'
         r'|fp_contract|contract\s*\(|div\.|optimize|float_control|optionnv'
         r'|kv[_-]?q|kv[_-]?cache[_-]?q|fp8[_-]?k|int[48][_-]?k|q[48][_-]?k|kv[_-]?(?:fp8|int[48]|q[48]|[48])'
         r'|cache[_-]?type|kv[_-]?dtyp|kv-cach|manifold|turbo|polar|kiv[i]|qj[l]'
         r'|layer[_-]?sk|early[_-]?ex|drop[_-]?exp|expert[_-]?dr|expert[_-]?top|adaptive[_-]?top|moe-top'
         r'|token[_-]?pr|prune[_-]?tok|kv[_-]?ev|evict[_-]?k|snap[_-]?k|h2o|streaming[_-]?l'
         r'|tea[_-]?ca|first[_-]?block|deep[_-]?ca|taylor[_-]?se'
         r'|w[48]a8|int[48][_-]?pref|prefill[_-]?int|prompt-prec|int8[_-]?den|int8[_-]?mo|hc[_-]?int|(?:tf|xpu)_[a-z0-9_]*a8')
HINT = re.compile(_HINT, re.I)
LOWER_HINT = re.compile(_HINT)
# Lower-cased text: every POLICY match holds one of these, and every setting or counted site one of the others.
POLICY_HINT = re.compile(r'loss|approx|exact')
CODE_HINT = re.compile(_HINT.replace('loss|approx|exact|', 'approx|'))
# Two literals joined by blanks or `+`: the file-level prefilter reads them as one.
JOINED_QUOTES = re.compile(r'["\']\s*(?:\+\+?\s*)?["\']')
# An escape in a literal may spell a refused form: a line holding one is read through the decoded form.
ESCAPED = re.compile(r'\\(?:x[0-9A-Fa-f]{2}|u\{?[0-9A-Fa-f]|[0-7]{2})')
# A line that is only a comment, and its marker: `//`, `///`, `#`, `*` or `/*`.
COMMENT_LINE = re.compile(r'^\s*(?://+!?|#+(?!\s*(?:pragma|define|include|if|else|endif)\b)|/?\*+(?!/))\s?')
MESSAGE = '{}:{}: added {}; served paths stay bit-exact (zero-lossy rule)'
# A Git attribute that turns a path's diff off or through a filter: Git would show no added lines to read.
HIDES = re.compile(r'^(?:-diff|!diff|binary|diff=\S+|filter=\S+)$')
HIDDEN = 'attribute that hides a source diff'
CONTRACTION = 'FMA contraction compiler flag'
# A contraction-on line and its contraction-off twin: these turn one into the other (flag values, `_on` names).
SWAPS = ((r'(?<![\w-])(--?fmad[= ])tru[e](?![\w-])', r'\1false'), (r'(?<![\w-])(-ffp-contract[= ])o[n](?![\w-])', r'\1off'),
         (r'(?<=[a-z0-9])_on\b', '_off'), (r'(?<=[a-z0-9])On\b', 'Off'))
ORDER = [label for label, _ in POLICY + FAST_MATH + LOSSY_RUNTIME + COUNTED] + [HIDDEN]
SH_UNSET = re.compile(r'(?:^|[;&|])\s*unset\s+(?:-\w+\s+)*[\w\s]*$')
# Pure constant-collection refusal blocklists (e.g. BANNED_FLAG_NAMES = frozenset({...})) for LOSSY_RUNTIME literals only.
REFUSAL_BLOCKLIST = re.compile(
    r'^\s*(?:(?:pub\s+)?(?:const|let|var|static|final)\s+)?'
    r'(?:banned|refused|rejected|forbidden|prohibited|disallowed|retired)_[A-Za-z0-9_]*'
    r'(?:flags?|names?|tokens?|envs?|switches?|keys?|args?|opts?|options?|list|set|modes?|vars?)\b'
    r'(?:\s*:\s*[^=]+)?\s*=\s*(?:(?:frozenset|set|tuple|list)\s*\(\s*)?'
    r'(?:&?\.\{|\[[^\]]*\][\w\[\]* ]*\{|[{\[(])(?:\s|["\',\[\]{}()&.]|\b(?:frozenset|set|tuple|list)\b)*;?\s*$',
    re.I | re.S,
)
LOSSY_RUNTIME_LABELS = frozenset(label for label, _ in LOSSY_RUNTIME)
HUNK = re.compile(r'^@@ -(\d+)(?:,\d+)? \+')


class Moves:
    """What one change takes out of served sources: a removed use lends one move, a counted site its label."""

    def __init__(self, lines=()):
        self.lines, self.pool, self.orphans, self.texts = Counter(), Counter(), [], {}
        self.lines.update((None, line, None) for line in lines)

    def add(self, path, diff, base, text):
        """Record one file's removals (`diff`: zero-context Git diff; `base`, `text`: its text before, after)."""
        kind = kind_of(path)
        if TEST_PATH.search(path) or kind is None:
            return
        if text is not None:
            self.texts[path] = (kind, text)
        if base is None:
            return
        gone = removed_numbered(diff)
        if gone:
            found = {}
            code_findings(kind, gone, base, None, found, counted_too=False)
            self.lines.update((kind, gone[n].strip(), label) for n, labels in found.items() for label in labels)
        before, after = served(base, kind), served(text, kind) if text is not None else Counter()
        self.pool.update({(kind, label): n for label, n in (before - after).items()})

    def take(self, kind, line, label):
        """True, once per removal, when a removed line of the same kind did the same as `line` where it was."""
        for key in ((kind, line.strip(), label), (None, line.strip(), None)):
            if self.lines[key] > 0:
                self.lines[key] -= 1
                return True
        return False

    def fund(self, kind, label, grown):
        """How many of `grown` new `label` sites in one file the change's removed sites pay for, each used once."""
        paid = min(self.pool[(kind, label)], grown)
        self.pool[(kind, label)] -= paid
        return paid

    def cross_file(self):
        """ERRORs for pinned elements that left their file for another one of the change without their pins."""
        return cross_file(self.orphans, self.texts)


def removed_numbered(diff):
    """Base line number to text of each removed line of one zero-context Git diff."""
    out, number = {}, 0
    for line in diff.split('\n'):
        hunk = HUNK.match(line)
        if hunk:
            number = int(hunk[1])
        elif line.startswith('-') and not line.startswith('---'):
            out[number], number = line[1:], number + 1
    return out


def served(text, kind):
    """Counted sites of a file's code outside its Zig test blocks."""
    lexed = Lexed(text, kind)
    code = lexed.code_text
    skip = zig_test_lines(lexed) if kind == 'zig' else ()
    if skip:
        code = '\n'.join('' if n in skip else line for n, line in enumerate(code.split('\n'), 1))
    return counted(code)


def removed_lines(diff, path=None, base=None):
    """Stripped removed lines of a zero-context Git diff; test or prose paths and Zig test blocks lend no moves."""
    if path is not None and (TEST_PATH.search(path) or kind_of(path) is None):
        return set()
    gone = removed_numbered(diff)
    if base is not None and kind_of(path) == 'zig':
        skip = zig_test_lines(Lexed(base, 'zig'))
        gone = {n: line for n, line in gone.items() if n not in skip}
    return {line.strip() for line in gone.values()}


def negated(before, after):
    """True when prose is a prohibition: a negation in the last five words of `before`, or right in `after`."""
    clause = CONTRAST.split(re.split(r'[.;:!?](?:\s|$)', before)[-1])[-1]
    words = ' '.join([m[1] for m in map(PROSE_WORD.fullmatch, clause.split()) if m][-5:])
    removal = list(REMOVAL.finditer(words))
    taken = bool(removal) and not GIVES.search(words[removal[-1].end():])
    return bool(NEGATION.search(words) or taken or NEGATION_AFTER.match(after[:80]))


def counted(text):
    """How often each COUNTED pattern occurs in a file's text."""
    return Counter({label: len(pattern.findall(text or '')) for label, pattern in COUNTED})


def zero_lossy_additions(path, lines, text=None, removed=frozenset(), base=None, served=False):
    """ERRORs for added lossy or fast-math lines and dropped pins (`removed`: a change's Moves, or lines moved)."""
    if TEST_PATH.search(path) and not served:
        return []
    moves = removed if isinstance(removed, Moves) else Moves(removed)
    live = dict(lines)
    kind = kind_of(path)
    found = {}
    if path.rsplit('/', 1)[-1] == '.gitattributes':
        hidden_diffs(live, found)
    elif kind is None and live:
        rows = document(live, text).split('\n')
        for number, line in live.items():
            context = rows[number - 2].strip() + ' ' if number > 1 and rows[number - 2].strip() else ''
            for label, pattern in POLICY:
                if any(not negated(context + line[:m.start()], line[m.end():]) for m in pattern.finditer(line)):
                    found.setdefault(number, set()).add(label)
            wrapped_policy(rows, number, True, found, live)
    elif live:
        code_findings(kind, live, text, base, found, moves)
    errors = [('ERROR', MESSAGE.format(path, number, label))
              for number in sorted(found) for label in sorted(found[number], key=ORDER.index)
              if not moves.take(kind, live.get(number, ''), label) and not both_modes(label, live.get(number), text)]
    if kind is not None and base is not None:
        errors.extend(('ERROR', LOST.format(path, n, label)) for n, label in lost_pins(path, kind, base, text,
                                                                                         moves.orphans))
    return errors


def served_tests(texts, changes):
    """Changed test-folder files that a served source imports, embeds or includes outside a Zig test block."""
    wanted = {name for name in changes if TEST_PATH.search(name)}
    found = set()
    for name, text in texts.items() if wanted else ():
        if TEST_PATH.search(name) or 'tests' not in text or kind_of(name) not in ('zig', 'c'):
            continue
        lexed = Lexed(text, kind_of(name))
        skip = zig_test_lines(lexed) if kind_of(name) == 'zig' else ()
        folder = name.rsplit('/', 1)[0] if '/' in name else ''
        for m in REFERENCE.finditer(text):
            if lexed.line_of(m.start()) in skip:
                continue
            parts = []
            for part in (folder + '/' + (m[1] or m[2])).split('/'):
                if part == '..' and parts:
                    parts.pop()
                elif part not in ('', '.'):
                    parts.append(part)
            found.add('/'.join(parts))
    return wanted & found


def both_modes(label, line, text):
    """True for a contraction-on twin of a contraction-off line in the same file: one compile in both modes."""
    if label != CONTRACTION or line is None or text is None:
        return False
    twin = line
    for on, off in SWAPS:
        twin = re.sub(on, off, twin)
    return twin != line and twin in text.split('\n')


def hidden_diffs(live, found):
    """A .gitattributes line that turns off or filters the diff of anything but a binary format."""
    for number, line in live.items():
        parts = line.split()
        if not parts or parts[0].startswith('#'):
            continue
        name = parts[0].rsplit('/', 1)[-1]
        suffix = name[name.rfind('.'):].lower() if '.' in name else ''
        if suffix not in BINARY and any(HIDES.match(attr) for attr in parts[1:]):
            found.setdefault(number, set()).add(HIDDEN)


def document(live, text):
    """The text to lex: the file's own when it agrees with the added lines, else the added lines in place."""
    if text is not None:
        raw = text.split('\n')
        if all(n <= len(raw) and raw[n - 1].rstrip('\r') == line.rstrip('\r') for n, line in live.items()):
            return text
    rows = [''] * max(live)
    for number, line in live.items():
        if number > 0:
            rows[number - 1] = line
    return '\n'.join(rows) + '\n'


def code_findings(kind, live, text, base, found, moves=None, counted_too=True):
    """Fill `found` for a lexed source: POLICY line by line, settings and counted math statement by statement."""
    doc = document(live, text)
    if not LOWER_HINT.search(doc.lower()) and not LOWER_HINT.search(JOINED_QUOTES.sub('', doc).lower()) and \
            not ESCAPED.search(doc):
        return
    lexed = Lexed(doc, kind)
    skip = zig_test_lines(lexed) if kind == 'zig' else set()
    live = {n for n in live if n not in skip}
    hinted = {lexed.line_of(m.start()) for m in POLICY_HINT.finditer(doc.lower())}
    for number in live.intersection(hinted):
        offset, line = lexed.starts[number - 1], lexed.raw[number - 1]
        above = lexed.raw[number - 2] if number > 1 else ''
        context = above.strip() + ' ' if COMMENT_LINE.match(line) and COMMENT_LINE.match(above) else ''
        for label, pattern in POLICY:
            if any(not negated_at(lexed, kind, offset + m.start(), offset + m.end(), context)
                   for m in pattern.finditer(line)):
                found.setdefault(number, set()).add(label)
    for number in live.intersection(hinted | {n + 1 for n in hinted} | {n - 1 for n in hinted}):
        wrapped_policy(lexed.raw, number, False, found, live)
    lower = lexed.code_text.lower()
    marked = {lexed.line_of(m.start()) for m in CODE_HINT.finditer(lower)}
    marked.update(lexed.line_of(m.start()) for m in JOINED_QUOTES.finditer(lexed.code_text))
    marked.update(lexed.line_of(m.start()) for m in ESCAPED.finditer(lexed.code_text))
    groups = [g for g in statements(lexed) if not live.isdisjoint(g) and not marked.isdisjoint(g)]
    bounds = [lexed.starts[g[0] - 1] for g in groups]
    ends = [lexed.starts[g[-1] - 1] + len(lexed.raw[g[-1] - 1]) for g in groups]
    spans = []
    for lo, hi in zip(bounds, ends):
        if spans and spans[-1][1] + 1 >= lo:
            spans[-1][1] = hi
        else:
            spans.append([lo, hi])
    rules = [(rule, False) for rule in FAST_MATH + LOSSY_RUNTIME] + [(rule, True) for rule in COUNTED if counted_too]
    counts = {}
    for lo, hi in spans:
        joined, where = concatenated(lexed, lo, hi)
        forms = [(lexed.code_text, None, rules)]
        if where is not None and HINT.search(joined):
            forms.append((joined, where, rules + [(rule, False) for rule in POLICY]))
        for form, where, checks in forms:
            for (label, pattern), is_counted in checks:
                for m in pattern.finditer(form, lo if where is None else 0, hi if where is None else len(form)):
                    start, end = m.span() if where is None else (lo + where[m.start()], lo + where[m.end() - 1] + 1)
                    first = next((n for n in range(lexed.line_of(start), lexed.line_of(end - 1) + 1) if n in live),
                                 None)
                    group = bisect.bisect_right(bounds, start) - 1
                    statement = bounds[group], max(ends[group], end)
                    if first is not None and refused(lexed, kind, statement, start, end, label) and (
                            not is_counted or grows(counts, label, lexed, kind, text, base, moves)):
                        found.setdefault(first, set()).add(label)


def wrapped_policy(rows, number, prose, found, live):
    """POLICY split by a soft wrap at line `number` (prose or comment-only lines), reported on its first line."""
    for first, second in ((number - 1, number), (number, number + 1)):
        if first == number - 1 and first in live:
            continue
        if first < 1 or second > len(rows) or not rows[first - 1].strip() or not rows[second - 1].strip():
            continue
        head, tail = rows[first - 1].rstrip(), rows[second - 1]
        if not prose:
            if not (COMMENT_LINE.match(head) and COMMENT_LINE.match(tail)):
                continue
            tail = tail[COMMENT_LINE.match(tail).end():]
        joined = head + ' ' + tail.lstrip()
        if not POLICY_HINT.search(joined.lower()):
            continue
        for label, pattern in POLICY:
            if any(m.start() < len(head) < m.end() and not negated(joined[:m.start()], joined[m.end():])
                   for m in pattern.finditer(joined)):
                found.setdefault(number, set()).add(label)


def refused(lexed, kind, statement, start, end, label=''):
    """True when a match at absolute [start, end) of a (lo, hi) statement is neither a check nor a prohibition."""
    lo, hi = statement
    code, blank = lexed.code_text[lo:hi], lexed.blank_text[lo:hi]
    if detected(code, blank, start - lo, end - lo) or negated_at(lexed, kind, start, end):
        return False
    return not (label in LOSSY_RUNTIME_LABELS and refusal_blocklist(lexed, blank, start, end))


def refusal_blocklist(lexed, blank, start, end):
    """True when a single-string LOSSY_RUNTIME match sits inside a pure BANNED_*/RETIRED_* constant collection."""
    i = bisect.bisect_right(lexed.span_starts, start) - 1
    if i < 0 or lexed.spans[i][2] != 'string' or lexed.spans[i][1] < end:
        return False
    return bool(REFUSAL_BLOCKLIST.match(blank))


def grows(cache, label, lexed, kind, text, base, moves=None):
    """True when the file has more `label` sites than its base that the change's removals do not pay for."""
    if text is None or lexed.text is not text:
        return True
    if not cache:
        grown = served(text, kind) - (served(base, kind) if base is not None else Counter())
        cache['grown'] = {name for name, n in grown.items() if n > (moves.fund(kind, name, n) if moves else 0)}
    return label in cache['grown']


def negated_at(lexed, kind, start, end, context=''):
    """A prohibition in the match's own literal or comment (`context`: the comment line above); bare code never."""
    i = bisect.bisect_right(lexed.span_starts, start) - 1
    if i >= 0 and lexed.spans[i][1] >= end:
        lo, hi, what = lexed.spans[i]
        return negated((context if what == 'comment' else '') + lexed.text[lo:start], lexed.text[end:hi])
    line_start = lexed.text.rfind('\n', 0, start) + 1
    if kind == 'sh' and SH_UNSET.search(lexed.text[line_start:start]):
        return True
    if kind != 'hash':
        return False
    line_end = lexed.text.find('\n', end)
    return negated(lexed.text[line_start:start], lexed.text[end:line_end if line_end >= 0 else len(lexed.text)])
