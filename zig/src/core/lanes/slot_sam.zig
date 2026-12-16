//! Pure-Zig De-Bruijn Slot-SAM v3 + Universal Cold-Start `.ssam3` Corpus + Confirmed-Copy Ramp.
//! Ported from Apache-2.0 ALDRISE (`@robertjala`, `Aldrise/aldrise-qwen4-spark`:
//! `src/slot_sam_v3.h`, `src/template_sam.h`, `src/w11_dec_sam.cuh`, `src/q4_sam_policy.h`).
//!
//! Strictly proposal-only: every returned token ID is validated against the target vocabulary and
//! verified by the untouched lossless NVFP4 target verifier (`+0.000000` Î”NLL, exact `Plain === Spec`).
//! Strictly opt-in via `TF_THOR_V19_SLOT_SAM=1` (default OFF -> zero file I/O & Step-0 invariance).

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const v19_slot_sam_env = "TF_THOR_V19_SLOT_SAM";
pub const v19_corpus_env = "TF_THOR_V19_SLOT_SAM_CORPUS";
pub const v19_graft_min_env = "TF_THOR_V19_SAM_GRAFT_MIN_MATCH";
pub const v19_min_ctx_env = "TF_THOR_V19_SLOT_SAM_MIN_CTX";
pub const v19_bypass_run_env = "TF_THOR_V19_SLOT_SAM_BYPASS_RUN";
pub const v191_sam_gate_env = "TF_THOR_V191_SAM_GATE";
pub const v191_sam_min_prompt_env = "TF_THOR_V191_SAM_MIN_PROMPT";
pub const v191_sam_min_max_new_env = "TF_THOR_V191_SAM_MIN_MAX_NEW";

pub const default_corpus_path = "q4_slot_sam_corpus_v4_clean.ssam3";

pub const magic_bytes = "Q4SSAM3\x00";
pub const k_window: usize = 20;
pub const k_key: usize = 5;
pub const default_min_ctx: usize = k_key;
pub const k_max_run: usize = 64;
pub const k_vocab: usize = 248000;
pub const k_max_events: usize = 16_000_000;
pub const k_cut: i32 = -1;
pub const k_enter: i32 = -2;
pub const k_leave: i32 = -3;
pub const k_slot: i32 = 1 << 20;
pub const k_space: i32 = 64;
pub const k_fresh: i32 = 32;

pub const k_caps = [3]usize{ 16, 8, 8 };
pub const k_start = [3]usize{ 0, 16, 24 };

pub const Role = enum(u2) {
    identifier = 0,
    type_name = 1,
    member = 2,
};

pub fn enabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn enabled() bool {
    const raw = if (std.c.getenv(v19_slot_sam_env)) |v| std.mem.span(v) else null;
    return enabledFor(raw);
}

var g_active_streams: std.atomic.Value(u32) = .init(0);

pub fn setActiveStreams(n: usize) void {
    const capped: u32 = @intCast(@min(n, std.math.maxInt(u32)));
    g_active_streams.store(capped, .release);
}

pub fn activeStreams() u32 {
    return g_active_streams.load(.acquire);
}

pub fn gateEnabledFor(raw: ?[]const u8) bool {
    return enabledFor(raw);
}

pub fn gateEnabled() bool {
    const raw = if (std.c.getenv(v191_sam_gate_env)) |v| std.mem.span(v) else null;
    return gateEnabledFor(raw);
}

pub fn gateMinPrompt() usize {
    if (std.c.getenv(v191_sam_min_prompt_env)) |v| {
        const str = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        if (std.fmt.parseInt(usize, str, 10)) |n| return n else |_| {}
    }
    return 512;
}

pub fn gateMinMaxNew() usize {
    if (std.c.getenv(v191_sam_min_max_new_env)) |v| {
        const str = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        if (std.fmt.parseInt(usize, str, 10)) |n| return n else |_| {}
    }
    return 65;
}

/// V19.1 opt-in Slot-SAM gate (`TF_THOR_V191_SAM_GATE=1`, default OFF):
/// Skips Slot-SAM v3 corpus/3-gram overhead when multi-stream (`active_streams > 1`),
/// short voice/chat replies (`max_new <= 64`), or short prompts (`prompt_len < 512`).
pub fn allowedForStreamEx(
    gate_on: bool,
    active_streams: u32,
    prompt_len: usize,
    max_new: usize,
    min_prompt: usize,
    min_max_new: usize,
) bool {
    if (!gate_on) return true;
    if (active_streams > 1) return false;
    if (max_new > 0 and max_new < min_max_new) return false;
    if (prompt_len > 0 and prompt_len < min_prompt) return false;
    return true;
}

pub fn allowedForStream(prompt_len: usize, max_new: usize) bool {
    return allowedForStreamEx(gateEnabled(), activeStreams(), prompt_len, max_new, gateMinPrompt(), gateMinMaxNew());
}

pub fn graftMinMatch() i32 {
    if (std.c.getenv(v19_graft_min_env)) |v| {
        const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        if (std.fmt.parseInt(i32, s, 10)) |n| return @max(@as(i32, 3), @min(@as(i32, 16), n)) else |_| {}
    }
    return 3;
}

pub fn minCtxFromEnv() usize {
    if (std.c.getenv(v19_min_ctx_env)) |v| {
        const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        if (std.fmt.parseInt(usize, s, 10)) |n| return @max(k_key, @min(k_window, n)) else |_| {}
    }
    return k_key;
}

pub fn bypassRunFromEnv() usize {
    if (std.c.getenv(v19_bypass_run_env)) |v| {
        const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        if (std.fmt.parseInt(usize, s, 10)) |n| return @max(@as(usize, 2), @min(k_max_run, n)) else |_| {}
    }
    return 6;
}

pub const bypassMinRun = bypassRunFromEnv;

/// ALDRISE `w11_dec_sam.cuh` confidence gate for Slot-SAM v3 bypass/graft proposals.
pub fn passesGate(hit: Hit, min_run: usize) bool {
    if (hit.run < min_run) return false;
    return hit.unique or hit.count >= 2 or hit.length >= 12;
}

/// Confirmed-copy ramp policy (credit: ALDRISE @robertjala, `q4_sam_policy.h` & `@Blackwellboy` PR #11):
/// Earns wider copy horizons (`24 -> 48 -> 96` intra-gen / `32 -> 64 -> 128 -> 160` prompt) on confirmed streaks.
pub fn confirmedCopyRampWidth(confirmed_rounds: i32, is_intra: bool, max_m: usize) usize {
    const target: usize = if (is_intra)
        (if (confirmed_rounds <= 0) 24 else if (confirmed_rounds == 1) 48 else 96)
    else
        (if (confirmed_rounds <= 0) 32 else if (confirmed_rounds == 1) 64 else if (max_m >= 160) 160 else 128);
    return @min(target, max_m);
}

pub const Vocab = struct {
    /// Backing contiguous byte arena for all token strings (1 allocation instead of 248K heap allocs).
    arena: []u8 = &.{},
    /// Slice offset/length into `arena` per token ID.
    offs: []u32 = &.{},
    lens: []u16 = &.{},
    /// Reverse lookup `token_bytes -> token_id` (used for leading-space BPE variant preservation).
    ids: std.StringHashMapUnmanaged(i32) = .empty,

    pub fn deinit(v: *Vocab, gpa: Allocator) void {
        v.ids.deinit(gpa);
        if (v.lens.len > 0) gpa.free(v.lens);
        if (v.offs.len > 0) gpa.free(v.offs);
        if (v.arena.len > 0) gpa.free(v.arena);
        v.* = .{};
    }

    pub fn count(v: *const Vocab) usize {
        return v.lens.len;
    }

    pub fn valid(v: *const Vocab, id: i32) bool {
        if (id < 0) return false;
        const u: usize = @intCast(id);
        return u < v.lens.len and v.lens[u] > 0;
    }

    pub fn textOf(v: *const Vocab, id: i32) []const u8 {
        const u: usize = @intCast(id);
        const o = v.offs[u];
        const l = v.lens[u];
        return v.arena[o .. o + l];
    }

    pub fn buildReverse(v: *Vocab, gpa: Allocator) !void {
        v.ids.clearRetainingCapacity();
        try v.ids.ensureTotalCapacity(gpa, @intCast(v.lens.len));
        for (0..v.lens.len) |i| {
            if (v.lens[i] == 0) continue;
            const s = v.textOf(@intCast(i));
            const gop = try v.ids.getOrPut(gpa, s);
            if (!gop.found_existing) gop.value_ptr.* = @intCast(i);
        }
    }
};

pub const Name = struct {
    tokens: [8]i32 = @splat(0),
    n: u8 = 0,
    space: bool = false,
    hash: u64 = 0,
};

pub const Bindings = struct {
    names: [32]Name = @splat(.{}),

    fn atPtr(b: *Bindings, r: usize, j: usize) *Name {
        return &b.names[k_start[r] + j];
    }

    fn atConst(b: *const Bindings, r: usize, j: usize) Name {
        return b.names[k_start[r] + j];
    }

    pub fn touch(b: *Bindings, r: usize, j: usize, name: Name) void {
        var i = j;
        while (i > 0) : (i -= 1) {
            b.names[k_start[r] + i] = b.names[k_start[r] + i - 1];
        }
        b.names[k_start[r]] = name;
    }

    pub fn bind(b: *Bindings, r: usize, name: Name) i32 {
        var j: usize = 0;
        const cap = k_caps[r];
        while (j < cap and (b.atConst(r, j).n == 0 or b.atConst(r, j).hash != name.hash)) : (j += 1) {}
        b.touch(r, @min(j, cap - 1), name);
        const slot_off: i32 = if (j == cap) k_fresh + @as(i32, @intCast(r)) else @intCast(k_start[r] + j);
        return k_slot + (if (name.space) k_space else 0) + slot_off;
    }
};

pub const Scope = struct {
    live: Bindings = .{},
    parents: [64]Bindings = undefined,
    depth: u8 = 0,

    pub fn enter(sc: *Scope) bool {
        if (sc.depth >= 64) return false;
        sc.parents[sc.depth] = sc.live;
        sc.depth += 1;
        return true;
    }

    pub fn leave(sc: *Scope) bool {
        if (sc.depth == 0) return false;
        sc.depth -= 1;
        sc.live = sc.parents[sc.depth];
        return true;
    }
};

inline fn isLetter(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_' or c == '$';
}

inline fn isWordChar(c: u8) bool {
    return isLetter(c) or (c >= '0' and c <= '9');
}

/// Exact static keyword set matching ALDRISE `slot_sam_v3.h::keyword`.
const keyword_map = std.StaticStringMap(void).initComptime(.{
    .{ "auto", {} },       .{ "if", {} },         .{ "else", {} },        .{ "for", {} },
    .{ "while", {} },      .{ "do", {} },         .{ "break", {} },       .{ "case", {} },
    .{ "continue", {} },   .{ "catch", {} },      .{ "try", {} },         .{ "throw", {} },
    .{ "switch", {} },     .{ "default", {} },    .{ "return", {} },      .{ "void", {} },
    .{ "int", {} },        .{ "long", {} },       .{ "short", {} },       .{ "unsigned", {} },
    .{ "signed", {} },     .{ "bool", {} },       .{ "float", {} },       .{ "double", {} },
    .{ "char", {} },       .{ "const", {} },      .{ "constexpr", {} },   .{ "consteval", {} },
    .{ "static", {} },     .{ "inline", {} },     .{ "new", {} },         .{ "delete", {} },
    .{ "virtual", {} },    .{ "noexcept", {} },   .{ "override", {} },    .{ "nullptr", {} },
    .{ "true", {} },       .{ "false", {} },      .{ "using", {} },       .{ "public", {} },
    .{ "private", {} },    .{ "protected", {} },  .{ "operator", {} },    .{ "enum", {} },
    .{ "struct", {} },     .{ "class", {} },      .{ "typename", {} },    .{ "template", {} },
    .{ "typedef", {} },    .{ "namespace", {} },  .{ "std", {} },         .{ "this", {} },
    .{ "size_t", {} },     .{ "string", {} },     .{ "vector", {} },      .{ "move", {} },
    .{ "unique_ptr", {} }, .{ "shared_ptr", {} }, .{ "lock_guard", {} },  .{ "mutex", {} },
    .{ "int64_t", {} },    .{ "uint64_t", {} },   .{ "int32_t", {} },     .{ "uint32_t", {} },
    .{ "int16_t", {} },    .{ "uint16_t", {} },   .{ "int8_t", {} },      .{ "uint8_t", {} },
    .{ "def", {} },        .{ "None", {} },       .{ "True", {} },        .{ "False", {} },
    .{ "self", {} },       .{ "and", {} },        .{ "or", {} },          .{ "not", {} },
    .{ "import", {} },     .{ "from", {} },       .{ "as", {} },          .{ "in", {} },
    .{ "is", {} },         .{ "pass", {} },       .{ "raise", {} },       .{ "except", {} },
    .{ "finally", {} },    .{ "lambda", {} },     .{ "with", {} },        .{ "yield", {} },
    .{ "async", {} },      .{ "await", {} },      .{ "function", {} },    .{ "export", {} },
    .{ "let", {} },        .{ "var", {} },        .{ "of", {} },          .{ "null", {} },
    .{ "undefined", {} },  .{ "typeof", {} },     .{ "extends", {} },     .{ "interface", {} },
    .{ "func", {} },       .{ "package", {} },    .{ "type", {} },        .{ "chan", {} },
    .{ "defer", {} },      .{ "go", {} },         .{ "select", {} },      .{ "fallthrough", {} },
    .{ "range", {} },      .{ "map", {} },        .{ "make", {} },        .{ "len", {} },
    .{ "cap", {} },        .{ "append", {} },     .{ "nil", {} },         .{ "error", {} },
    .{ "int64", {} },      .{ "uint64", {} },     .{ "int32", {} },       .{ "uint32", {} },
    .{ "byte", {} },       .{ "rune", {} },       .{ "fn", {} },          .{ "pub", {} },
    .{ "impl", {} },       .{ "trait", {} },      .{ "mod", {} },         .{ "crate", {} },
    .{ "mut", {} },        .{ "match", {} },      .{ "where", {} },       .{ "Some", {} },
    .{ "Ok", {} },         .{ "Err", {} },        .{ "usize", {} },       .{ "isize", {} },
    .{ "Vec", {} },        .{ "Option", {} },     .{ "Result", {} },
});

pub inline fn isKeyword(w: []const u8) bool {
    return keyword_map.has(w);
}

const PyFrame = struct { indent: i32, depth: u8 };

pub const Parser = struct {
    scope: Scope = .{},
    tail: [k_window]i32 = @splat(0),
    used: usize = 0,
    emitted: u64 = 0,
    span: Name = .{},
    word_buf: [256]u8 = undefined,
    word_len: usize = 0,
    after_type: bool = false,
    after_dot: bool = false,
    escaped: bool = false,
    too_long: bool = false,
    quote: u8 = 0,
    prev: u8 = 0,
    overflow: i32 = 0,
    python: bool = false,
    line_start: bool = true,
    colon: bool = false,
    indent: i32 = 0,
    py_frames: [64]PyFrame = undefined,
    py_depth: u8 = 0,

    fn put(p: *Parser, x: i32, emit_ctx: anytype, comptime emit_fn: anytype) void {
        emit_fn(emit_ctx, x);
        p.emitted += 1;
        if (x == k_cut) {
            p.used = 0;
            p.after_dot = false;
            p.after_type = false;
            return;
        }
        if (p.used == k_window) {
            std.mem.copyForwards(i32, p.tail[0 .. k_window - 1], p.tail[1..k_window]);
            p.used -= 1;
        }
        p.tail[p.used] = x;
        p.used += 1;
    }

    fn startToken(p: *Parser, emit_ctx: anytype, comptime emit_fn: anytype) void {
        if (p.line_start and p.python) {
            while (p.py_depth > 0 and p.py_frames[p.py_depth - 1].indent > p.indent and p.scope.depth == p.py_frames[p.py_depth - 1].depth) {
                _ = p.scope.leave();
                p.py_depth -= 1;
                p.put(k_leave, emit_ctx, emit_fn);
            }
            const top_ind: i32 = if (p.py_depth == 0) 0 else p.py_frames[p.py_depth - 1].indent;
            if (p.colon and p.indent > top_ind) {
                if (p.py_depth < 64 and p.scope.enter()) {
                    p.py_frames[p.py_depth] = .{ .indent = p.indent, .depth = p.scope.depth };
                    p.py_depth += 1;
                    p.put(k_enter, emit_ctx, emit_fn);
                } else {
                    p.put(k_cut, emit_ctx, emit_fn);
                }
            }
        }
        p.colon = false;
        p.line_start = false;
    }

    pub fn flush(p: *Parser, emit_ctx: anytype, comptime emit_fn: anytype) void {
        if (p.word_len == 0) return;
        const w = p.word_buf[0..p.word_len];
        if (isKeyword(w)) {
            for (0..p.span.n) |i| p.put(p.span.tokens[i], emit_ctx, emit_fn);
        } else {
            const role: usize = if (p.after_dot or w[w.len - 1] == '_')
                @intFromEnum(Role.member)
            else if (p.after_type or (w[0] >= 'A' and w[0] <= 'Z'))
                @intFromEnum(Role.type_name)
            else
                @intFromEnum(Role.identifier);
            var h: u64 = 14695981039346656037;
            for (w) |c| {
                h ^= @as(u64, c);
                h *%= 1099511628211;
            }
            p.span.hash = h;
            p.put(p.scope.live.bind(role, p.span), emit_ctx, emit_fn);
        }
        p.after_type = std.mem.eql(u8, w, "class") or std.mem.eql(u8, w, "struct") or
            std.mem.eql(u8, w, "typename") or std.mem.eql(u8, w, "enum") or
            std.mem.eql(u8, w, "interface") or std.mem.eql(u8, w, "type") or
            std.mem.eql(u8, w, "trait") or std.mem.eql(u8, w, "impl");
        if (std.mem.eql(u8, w, "def")) p.python = true;
        p.after_dot = false;
        p.span = .{};
        p.word_len = 0;
        p.prev = 'x';
    }

    pub fn feed(p: *Parser, v: *const Vocab, id: i32, emit_ctx: anytype, comptime emit_fn: anytype) void {
        if (!v.valid(id)) {
            p.flush(emit_ctx, emit_fn);
            p.put(k_cut, emit_ctx, emit_fn);
            p.quote = 0;
            p.prev = 0;
            p.escaped = false;
            p.too_long = false;
            p.line_start = true;
            p.indent = 0;
            p.colon = false;
            return;
        }
        const s = v.textOf(id);
        const start: usize = if (s[0] == ' ') 1 else 0;
        const all_word = blk: {
            if (start >= s.len) break :blk false;
            for (s[start..]) |c| if (!isWordChar(c)) break :blk false;
            break :blk true;
        };
        if (p.quote == 0 and p.overflow == 0 and start < s.len and
            (isLetter(s[start]) or (start == 0 and (p.too_long or p.word_len > 0) and isWordChar(s[0]))) and
            all_word)
        {
            if (start != 0) {
                p.flush(emit_ctx, emit_fn);
                p.too_long = false;
            }
            if (p.too_long) return;
            if (p.span.n == 0) {
                if (p.line_start) p.indent += @intCast(start);
                p.startToken(emit_ctx, emit_fn);
            }
            const add = s[start..];
            if (p.span.n == p.span.tokens.len or p.word_len + add.len > p.word_buf.len) {
                p.span = .{};
                p.word_len = 0;
                p.too_long = true;
                p.put(k_cut, emit_ctx, emit_fn);
                return;
            }
            if (p.span.n == 0) p.span.space = (start != 0);
            p.span.tokens[p.span.n] = id;
            p.span.n += 1;
            @memcpy(p.word_buf[p.word_len..][0..add.len], add);
            p.word_len += add.len;
            return;
        }
        p.too_long = false;
        p.flush(emit_ctx, emit_fn);
        var literal = (p.quote == 0 and p.overflow == 0);
        if (p.quote == 0 and std.mem.indexOf(u8, s, "```") != null) {
            p.put(k_cut, emit_ctx, emit_fn);
            p.prev = 0;
            return;
        }
        for (s) |c| {
            if (c == '\n') {
                p.line_start = true;
                p.indent = 0;
            } else if (p.quote == 0 and (c == ' ' or c == '\t')) {
                if (p.line_start) p.indent += if (c == '\t') (8 - @rem(p.indent, 8)) else 1;
            } else if (p.quote == 0 and c != '\r' and c != '#') {
                p.startToken(emit_ctx, emit_fn);
                p.colon = (c == ':');
            }

            if (p.quote != 0) {
                literal = false;
                if (p.quote == '#') {
                    if (c == '\n') p.quote = 0;
                } else if (p.quote == '*') {
                    if (p.prev == '*' and c == '/') p.quote = 0;
                } else if (p.escaped) {
                    p.escaped = false;
                } else if (c == '\\') {
                    p.escaped = true;
                } else if (c == p.quote) {
                    p.quote = 0;
                }
            } else if (c == '#' or (c == '/' and p.prev == '/')) {
                p.quote = '#';
                literal = false;
            } else if (p.prev == '/' and c == '*') {
                p.quote = '*';
                literal = false;
            } else if (c == '"' or c == '\'' or c == '`') {
                p.quote = c;
                literal = false;
            } else {
                if (c == '{') {
                    if (p.overflow != 0 or !p.scope.enter()) {
                        p.overflow += 1;
                        literal = false;
                    } else {
                        p.put(k_enter, emit_ctx, emit_fn);
                    }
                } else if (c == '}') {
                    if (p.overflow != 0) {
                        p.overflow -= 1;
                        literal = false;
                    } else if (p.py_depth > 0 and p.py_frames[p.py_depth - 1].depth == p.scope.depth) {
                        literal = false;
                    } else if (p.scope.leave()) {
                        p.put(k_leave, emit_ctx, emit_fn);
                    } else {
                        p.scope.live = .{};
                        literal = false;
                    }
                }
                if (isLetter(c) or c >= 128) literal = false;
                if (c != ' ' and c != '\t') {
                    p.after_type = false;
                    p.after_dot = (c == '.') or (p.prev == '-' and c == '>');
                }
            }
            p.prev = c;
        }
        p.put(if (literal) id else k_cut, emit_ctx, emit_fn);
    }
};

pub inline fn hash5(a: []const i32) u64 {
    var h: u64 = 0;
    inline for (0..k_key) |i| {
        h = h *% 1000003 +% @as(u64, @as(u32, @bitCast(a[i])));
    }
    return h;
}

pub const Hit = struct {
    length: usize = 0,
    run: usize = 0,
    pos: usize = 0,
    count: usize = 0,
    source: u8 = 0, // 0 = universal corpus, 1 = intra-session
    unique: bool = false,
};

/// Re-bind a matched normalized event sequence onto the caller's live scope bindings,
/// preserving exact BPE leading-space segmentation and refusing to synthesize absent tokens.
pub fn rebind(v: *const Vocab, scope_in: Scope, seq: []const i32, out: []i32) usize {
    var scope = scope_in;
    const limit = @min(out.len, k_max_run);
    const max_steps = @min(seq.len, 3 * (if (limit <= 48) @as(usize, 48) else k_max_run));
    var written: usize = 0;
    var tmp_str: [520]u8 = undefined;

    for (0..max_steps) |i| {
        if (written >= limit) break;
        const x = seq[i];
        if (x == k_cut) break;
        if (x == k_enter) {
            if (!scope.enter()) break;
            continue;
        }
        if (x == k_leave) {
            if (!scope.leave()) break;
            continue;
        }
        if (x < k_slot) {
            out[written] = x;
            written += 1;
            continue;
        }
        const rel: usize = @intCast((x - k_slot) & (k_space - 1));
        if (rel >= @as(usize, @intCast(k_fresh))) break;
        const r: usize = if (rel < 16) 0 else if (rel < 24) 1 else 2;
        const j: usize = rel - k_start[r];
        const name = scope.live.atConst(r, j);
        if (name.n == 0 or name.n > limit - written) break;
        const want_space = ((x - k_slot) & k_space) != 0;
        var first = name.tokens[0];
        if (name.space != want_space) {
            const t = v.textOf(first);
            const lookup_slice: []const u8 = if (want_space) blk: {
                if (t.len + 1 > tmp_str.len) break;
                tmp_str[0] = ' ';
                @memcpy(tmp_str[1..][0..t.len], t);
                break :blk tmp_str[0 .. t.len + 1];
            } else blk: {
                if (t.len <= 1) break;
                break :blk t[1..];
            };
            first = v.ids.get(lookup_slice) orelse break;
        }
        scope.live.touch(r, j, name);
        out[written] = first;
        written += 1;
        for (1..name.n) |a| {
            out[written] = name.tokens[a];
            written += 1;
        }
    }
    return written;
}

/// Compact open-addressed power-of-two 5-event hash table mapping `hash5 -> head_idx` (`0` = empty).
const Head5Table = struct {
    keys: []u64 = &.{},
    heads: []i32 = &.{},
    mask: usize = 0,
    used: usize = 0,

    fn deinit(t: *Head5Table, gpa: Allocator) void {
        if (t.keys.len > 0) gpa.free(t.keys);
        if (t.heads.len > 0) gpa.free(t.heads);
        t.* = .{};
    }

    fn clear(t: *Head5Table) void {
        if (t.heads.len > 0) @memset(t.heads, 0);
        t.used = 0;
    }

    fn ensureCapacity(t: *Head5Table, gpa: Allocator, need_entries: usize) !void {
        const want = @max(@as(usize, 1024), need_entries * 2);
        if (t.heads.len >= want) return;
        var cap: usize = 1024;
        while (cap < want) cap <<= 1;
        const nkeys = try gpa.alloc(u64, cap);
        errdefer gpa.free(nkeys);
        const nheads = try gpa.alloc(i32, cap);
        @memset(nheads, 0);
        const nmask = cap - 1;
        if (t.heads.len > 0) {
            for (t.keys, t.heads) |k, h| {
                if (h == 0) continue;
                var idx = @as(usize, @truncate(k)) & nmask;
                while (nheads[idx] != 0) idx = (idx + 1) & nmask;
                nkeys[idx] = k;
                nheads[idx] = h;
            }
            gpa.free(t.keys);
            gpa.free(t.heads);
        }
        t.keys = nkeys;
        t.heads = nheads;
        t.mask = nmask;
    }

    fn push(t: *Head5Table, gpa: Allocator, k: u64, pos_1based: i32) !i32 {
        if ((t.used + 1) * 10 >= t.heads.len * 7) {
            try t.ensureCapacity(gpa, @max(@as(usize, 512), t.heads.len));
        }
        var idx = @as(usize, @truncate(k)) & t.mask;
        while (true) {
            const cur = t.heads[idx];
            if (cur == 0) {
                t.keys[idx] = k;
                t.heads[idx] = pos_1based;
                t.used += 1;
                return -1;
            }
            if (t.keys[idx] == k) {
                t.heads[idx] = pos_1based;
                return cur;
            }
            idx = (idx + 1) & t.mask;
        }
    }

    fn lookup(t: *const Head5Table, k: u64) i32 {
        if (t.heads.len == 0) return 0;
        var idx = @as(usize, @truncate(k)) & t.mask;
        while (true) {
            const cur = t.heads[idx];
            if (cur == 0) return 0;
            if (t.keys[idx] == k) return cur;
            idx = (idx + 1) & t.mask;
        }
    }
};

pub const Tape = struct {
    code: std.ArrayList(i32) = .empty,
    prev: std.ArrayList(i32) = .empty,
    head: Head5Table = .{},

    pub fn deinit(t: *Tape, gpa: Allocator) void {
        t.head.deinit(gpa);
        t.prev.deinit(gpa);
        t.code.deinit(gpa);
    }

    pub fn clear(t: *Tape) void {
        t.code.clearRetainingCapacity();
        t.prev.clearRetainingCapacity();
        t.head.clear();
    }

    pub fn append(t: *Tape, gpa: Allocator, x: i32) !void {
        try t.code.append(gpa, x);
        try t.prev.append(gpa, -1);
        const n = t.code.items.len;
        if (n < k_key or x == k_cut) return;
        const old = try t.head.push(gpa, hash5(t.code.items[n - k_key .. n]), @intCast(n));
        t.prev.items[n - 1] = old;
    }

    pub fn find(t: *const Tape, v: *const Vocab, p: *const Parser, min_ctx: usize, out: []i32, source: u8) Hit {
        var best: Hit = .{};
        if (p.used < min_ctx or p.used < k_key or out.len == 0) return best;
        const limit = @min(out.len, k_max_run);
        const h = hash5(p.tail[p.used - k_key .. p.used]);
        var at_i32 = t.head.lookup(h);
        if (at_i32 <= 0) return best;

        var scanned: usize = 0;
        var contenders: usize = 0;
        var tmp: [k_max_run]i32 = undefined;
        while (at_i32 > 0 and scanned < 24) : (at_i32 = t.prev.items[@intCast(at_i32 - 1)]) {
            scanned += 1;
            const at: usize = @intCast(at_i32);
            if (at >= t.code.items.len or t.code.items[at] == k_cut) continue;
            var ml: usize = 0;
            while (ml < p.used and ml < at and p.tail[p.used - 1 - ml] == t.code.items[at - 1 - ml]) : (ml += 1) {}
            if (ml < @max(k_key, @max(min_ctx, best.length))) continue;
            const run = rebind(v, p.scope, t.code.items[at..], tmp[0..limit]);
            if (run == 0) continue;
            if (ml > best.length) {
                best = .{};
                contenders = 0;
            }
            contenders += 1;
            if (run > best.run) {
                best = .{ .length = ml, .run = run, .pos = at, .count = 1, .source = source, .unique = false };
                @memcpy(out[0..run], tmp[0..run]);
            } else if (run == best.run and std.mem.eql(i32, tmp[0..run], out[0..run])) {
                best.count += 1;
            }
        }
        best.unique = best.run > 0 and contenders == best.count and scanned <= 24;
        return best;
    }
};

pub const Corpus = struct {
    vocab: Vocab = .{},
    tape: Tape = .{},

    pub fn deinit(c: *Corpus, gpa: Allocator) void {
        c.tape.deinit(gpa);
        c.vocab.deinit(gpa);
    }

    /// Parse binary `"Q4SSAM3\x00"` format matching ALDRISE `q4_slot_sam_corpus_v4_clean.ssam3`.
    pub fn loadFromBytes(gpa: Allocator, bytes: []const u8) !Corpus {
        if (bytes.len < 16 or !std.mem.eql(u8, bytes[0..8], magic_bytes)) return error.BadSlotSamMagic;
        const nv: usize = std.mem.readInt(u32, bytes[8..12], .little);
        const n: usize = std.mem.readInt(u32, bytes[12..16], .little);
        if (nv == 0 or nv > k_vocab or n < k_key + 1 or n > k_max_events) return error.BadSlotSamHeader;

        // First pass: measure total string bytes so we allocate one contiguous arena!
        var pos: usize = 16;
        var total_str_bytes: usize = 0;
        for (0..nv) |_| {
            if (pos + 4 > bytes.len) return error.TruncatedSlotSam;
            const blen: usize = std.mem.readInt(u32, bytes[pos..][0..4], .little);
            if (blen > 512 or pos + 4 + blen > bytes.len) return error.BadSlotSamVocab;
            total_str_bytes += blen;
            pos += 4 + blen;
        }
        const tape_bytes = n * 4;
        if (pos + tape_bytes != bytes.len) return error.TruncatedSlotSam;

        var c: Corpus = .{};
        errdefer c.deinit(gpa);

        c.vocab.arena = try gpa.alloc(u8, total_str_bytes);
        c.vocab.offs = try gpa.alloc(u32, nv);
        c.vocab.lens = try gpa.alloc(u16, nv);

        pos = 16;
        var aoff: usize = 0;
        for (0..nv) |i| {
            const blen: usize = std.mem.readInt(u32, bytes[pos..][0..4], .little);
            pos += 4;
            c.vocab.offs[i] = @intCast(aoff);
            c.vocab.lens[i] = @intCast(blen);
            if (blen > 0) {
                @memcpy(c.vocab.arena[aoff..][0..blen], bytes[pos..][0..blen]);
                aoff += blen;
            }
            pos += blen;
        }
        try c.vocab.buildReverse(gpa);

        try c.tape.code.ensureTotalCapacity(gpa, n);
        try c.tape.prev.ensureTotalCapacity(gpa, n);
        // Pre-size 5-event hash table once (avoids repeated rehashes across 6.5M events!)
        try c.tape.head.ensureCapacity(gpa, @min(n, @as(usize, 2_000_000)));
        for (0..n) |_| {
            const x: i32 = std.mem.readInt(i32, bytes[pos..][0..4], .little);
            pos += 4;
            try c.tape.append(gpa, x);
        }
        if (c.tape.code.items[n - 1] != k_cut) return error.BadSlotSamTail;
        return c;
    }

const c_stdio = struct {
    const FILE = opaque {};
    const SEEK_SET: c_int = 0;
    const SEEK_END: c_int = 2;
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fclose(fp: *FILE) c_int;
    extern "c" fn fseek(fp: *FILE, offset: c_long, whence: c_int) c_int;
    extern "c" fn ftell(fp: *FILE) c_long;
    extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, fp: *FILE) usize;
};

    pub fn loadFromFile(gpa: Allocator, path: []const u8) !Corpus {
        const zpath = try gpa.allocSentinel(u8, path.len, 0);
        defer gpa.free(zpath);
        @memcpy(zpath, path);
        const fp = c_stdio.fopen(zpath.ptr, "rb") orelse return error.FileNotFound;
        defer _ = c_stdio.fclose(fp);
        if (c_stdio.fseek(fp, 0, c_stdio.SEEK_END) != 0) return error.SeekFailed;
        const sz_l = c_stdio.ftell(fp);
        if (sz_l < 16 or sz_l > 256 * 1024 * 1024) return error.BadSlotSamSize;
        if (c_stdio.fseek(fp, 0, c_stdio.SEEK_SET) != 0) return error.SeekFailed;
        const buf = try gpa.alloc(u8, @intCast(sz_l));
        defer gpa.free(buf);
        const got = c_stdio.fread(buf.ptr, 1, buf.len, fp);
        if (got != buf.len) return error.ShortRead;
        return try loadFromBytes(gpa, buf);
    }
};

/// Process-wide lazily loaded universal `.ssam3` corpus (0 B allocated when `TF_THOR_V19_SLOT_SAM=0`).
var g_corpus_lock: std.atomic.Value(u32) = .init(0);
var g_corpus_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=loaded, 2=failed
var g_corpus: Corpus = .{};

pub fn globalCorpus() ?*const Corpus {
    const st = g_corpus_state.load(.acquire);
    if (st == 1) return &g_corpus;
    if (st == 2) return null;
    while (g_corpus_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
    defer g_corpus_lock.store(0, .release);
    const st2 = g_corpus_state.load(.acquire);
    if (st2 == 1) return &g_corpus;
    if (st2 == 2) return null;

    const path: []const u8 = if (std.c.getenv(v19_corpus_env)) |v| blk: {
        const s = std.mem.span(v);
        break :blk if (s.len > 0) s else default_corpus_path;
    } else default_corpus_path;

    if (Corpus.loadFromFile(std.heap.c_allocator, path)) |loaded| {
        g_corpus = loaded;
        g_corpus_state.store(1, .release);
        if (!@import("builtin").is_test) {
            std.log.info(
                "lanes(thor): V19 Slot-SAM v3 corpus loaded ({d} vocab, {d} events, path={s})",
                .{ g_corpus.vocab.count(), g_corpus.tape.code.items.len, path },
            );
        }
        return &g_corpus;
    } else |err| {
        g_corpus_state.store(2, .release);
        if (!@import("builtin").is_test) {
            std.log.warn("lanes(thor): V19 Slot-SAM v3 corpus unavailable ({s}: {s}); staying on Dual-SAM", .{ path, @errorName(err) });
        }
        return null;
    }
}

/// Per-stream incremental Slot-SAM v3 session (~10 KB steady state, < 25 us CPU/step).
pub const Session = struct {
    committed: Parser = .{},
    intra: Tape = .{},
    history: std.ArrayList(u32) = .empty,

    pub fn deinit(s: *Session, gpa: Allocator) void {
        s.intra.deinit(gpa);
        s.history.deinit(gpa);
    }

    pub fn reset(s: *Session) void {
        s.committed = .{};
        s.intra.clear();
        s.history.clearRetainingCapacity();
    }

    const EmitCtx = struct { gpa: Allocator, tape: *Tape };

    fn emitIntra(ctx: EmitCtx, x: i32) void {
        ctx.tape.append(ctx.gpa, x) catch {};
    }

    fn emitIgnore(_: void, _: i32) void {}

    fn isPrefix(existing: []const u32, incoming: []const u32) bool {
        if (existing.len > incoming.len) return false;
        if (existing.len == 0) return true;
        if (existing.len <= 64) return std.mem.eql(u32, existing, incoming[0..existing.len]);
        const n = existing.len;
        const idxs = [_]usize{ 0, 1, n / 4, n / 2, (n * 3) / 4, n - 4, n - 3, n - 2, n - 1 };
        for (idxs) |i| if (existing[i] != incoming[i]) return false;
        return true;
    }

    pub fn query(
        s: *Session,
        gpa: Allocator,
        c: *const Corpus,
        history: []const u32,
        tail: []const u32,
        min_ctx_in: usize,
        out: []u32,
    ) !Hit {
        if (history.len == 0 or history.len >= 24576 or out.len == 0) return .{};
        if (!isPrefix(s.history.items, history)) {
            s.reset();
        }
        const start = s.history.items.len;
        if (history.len > start) {
            try s.history.ensureTotalCapacity(gpa, history.len);
            for (history[start..]) |tok| {
                s.committed.feed(&c.vocab, @intCast(tok), EmitCtx{ .gpa = gpa, .tape = &s.intra }, emitIntra);
                s.history.appendAssumeCapacity(tok);
            }
        }
        var p = s.committed;
        for (tail) |tok| p.feed(&c.vocab, @intCast(tok), {}, emitIgnore);
        p.flush({}, emitIgnore);
        const min_ctx = if (tail.len > 0) @max(min_ctx_in, @as(usize, @intCast(p.emitted -| s.committed.emitted)) + 1) else min_ctx_in;

        const limit = @min(out.len, k_max_run);
        var out_corp: [k_max_run]i32 = undefined;
        var out_local: [k_max_run]i32 = undefined;
        const hit_corp = c.tape.find(&c.vocab, &p, min_ctx, out_corp[0..limit], 0);
        const hit_local = s.intra.find(&c.vocab, &p, min_ctx, out_local[0..limit], 1);

        const use_local = hit_local.run > 0 and (hit_corp.run == 0 or (hit_local.run >= hit_corp.run and hit_local.length > hit_corp.length));
        const chosen = if (use_local) hit_local else hit_corp;
        const src_buf = if (use_local) out_local[0..chosen.run] else out_corp[0..chosen.run];
        for (src_buf, 0..) |tok, i| {
            if (tok < 0) return .{};
            out[i] = @intCast(tok);
        }
        return chosen;
    }
};

test "V19 Lever B: Slot-SAM v3 De-Bruijn identifier rebinding across renamed scopes and leading-space preservation" {
    const t = std.testing;
    const gpa = t.allocator;

    // Build a synthetic mini-vocab & .ssam3 binary buffer
    const toks = [_][]const u8{
        "for",  " (",    "int",    " i",   " =",    " 0",    ";",     " i",
        " <",   " n",    ";",      " ++",  "i",     ")",     " {",    "\n",
        "sum",  " +=",   " arr",   "[",    "i",     "]",     ";",     "}",
        " k",   "k",     " total", " vec", " count", " idx", "idx",
    };
    // Deduplicate tokens for clean vocab
    var uniq: std.ArrayList([]const u8) = .empty;
    defer uniq.deinit(gpa);
    for (toks) |s| {
        var found = false;
        for (uniq.items) |u| if (std.mem.eql(u8, u, s)) {
            found = true;
            break;
        };
        if (!found) try uniq.append(gpa, s);
    }

    var vocab: Vocab = .{};
    defer vocab.deinit(gpa);
    var total_b: usize = 0;
    for (uniq.items) |u| total_b += u.len;
    vocab.arena = try gpa.alloc(u8, total_b);
    vocab.offs = try gpa.alloc(u32, uniq.items.len);
    vocab.lens = try gpa.alloc(u16, uniq.items.len);
    var off: usize = 0;
    for (uniq.items, 0..) |u, idx| {
        vocab.offs[idx] = @intCast(off);
        vocab.lens[idx] = @intCast(u.len);
        @memcpy(vocab.arena[off..][0..u.len], u);
        off += u.len;
    }
    try vocab.buildReverse(gpa);

    const idOf = struct {
        fn f(v: *const Vocab, s: []const u8) u32 {
            return @intCast(v.ids.get(s).?);
        }
    }.f;

    // Build corpus from loop 1: `for (int i = 0; i < n; ++i) { sum += arr[i]; }`
    const doc1 = [_]u32{
        idOf(&vocab, "for"), idOf(&vocab, " ("), idOf(&vocab, "int"), idOf(&vocab, " i"),
        idOf(&vocab, " ="),  idOf(&vocab, " 0"), idOf(&vocab, ";"),   idOf(&vocab, " i"),
        idOf(&vocab, " <"),  idOf(&vocab, " n"), idOf(&vocab, ";"),   idOf(&vocab, " ++"),
        idOf(&vocab, "i"),   idOf(&vocab, ")"),  idOf(&vocab, " {"),  idOf(&vocab, "\n"),
        idOf(&vocab, "sum"), idOf(&vocab, " +="), idOf(&vocab, " arr"), idOf(&vocab, "["),
        idOf(&vocab, "i"),   idOf(&vocab, "]"),  idOf(&vocab, ";"),   idOf(&vocab, "}"),
    };

    var p_build: Parser = .{};
    var corpus: Corpus = .{};
    defer corpus.deinit(gpa);
    // Transfer vocab ownership by serializing & loading via binary Q4SSAM3 round-trip!
    var events: std.ArrayList(i32) = .empty;
    defer events.deinit(gpa);
    const EmitList = struct {
        gpa: Allocator,
        list: *std.ArrayList(i32),
        fn put(ctx: @This(), x: i32) void {
            ctx.list.append(ctx.gpa, x) catch {};
        }
    };
    for (doc1) |tok| p_build.feed(&vocab, @intCast(tok), EmitList{ .gpa = gpa, .list = &events }, EmitList.put);
    p_build.flush(EmitList{ .gpa = gpa, .list = &events }, EmitList.put);
    try events.append(gpa, k_cut);

    // Serialize into exact Q4SSAM3 binary layout
    var bin: std.ArrayList(u8) = .empty;
    defer bin.deinit(gpa);
    try bin.appendSlice(gpa, magic_bytes);
    var u32_tmp: [4]u8 = undefined;
    std.mem.writeInt(u32, &u32_tmp, @intCast(vocab.count()), .little);
    try bin.appendSlice(gpa, &u32_tmp);
    std.mem.writeInt(u32, &u32_tmp, @intCast(events.items.len), .little);
    try bin.appendSlice(gpa, &u32_tmp);
    for (0..vocab.count()) |i| {
        const s = vocab.textOf(@intCast(i));
        std.mem.writeInt(u32, &u32_tmp, @intCast(s.len), .little);
        try bin.appendSlice(gpa, &u32_tmp);
        try bin.appendSlice(gpa, s);
    }
    for (events.items) |ev| {
        std.mem.writeInt(i32, &u32_tmp, ev, .little);
        try bin.appendSlice(gpa, &u32_tmp);
    }

    corpus = try Corpus.loadFromBytes(gpa, bin.items);

    // Now query with COMPLETELY RENAMED identifier `idx` & `count`: `for (int idx = 0; idx < count;`
    // Slot-SAM v3 must predict ` ++`, `idx` (no leading space!), `)`, ` {`, `\n`!
    const query_hist = [_]u32{
        idOf(&corpus.vocab, "for"), idOf(&corpus.vocab, " ("), idOf(&corpus.vocab, "int"), idOf(&corpus.vocab, " idx"),
        idOf(&corpus.vocab, " ="),  idOf(&corpus.vocab, " 0"), idOf(&corpus.vocab, ";"),   idOf(&corpus.vocab, " idx"),
        idOf(&corpus.vocab, " <"),  idOf(&corpus.vocab, " count"), idOf(&corpus.vocab, ";"),
    };
    var sess: Session = .{};
    defer sess.deinit(gpa);
    var pred: [32]u32 = undefined;
    const hit = try sess.query(gpa, &corpus, &query_hist, &.{}, 5, &pred);
    try t.expect(hit.run >= 4);
    try t.expectEqual(idOf(&corpus.vocab, " ++"), pred[0]);
    try t.expectEqual(idOf(&corpus.vocab, "idx"), pred[1]); // exact leading-space strip preserved!
    try t.expectEqual(idOf(&corpus.vocab, ")"), pred[2]);
    try t.expectEqual(idOf(&corpus.vocab, " {"), pred[3]);

    // Step-0 default invariance & confirmed-copy ramp checks
    try t.expect(!enabledFor(null));
    try t.expect(!enabledFor("0"));
    try t.expect(enabledFor("1"));
    try t.expectEqual(@as(usize, 24), confirmedCopyRampWidth(0, true, 160));
    try t.expectEqual(@as(usize, 48), confirmedCopyRampWidth(1, true, 160));
    try t.expectEqual(@as(usize, 96), confirmedCopyRampWidth(2, true, 160));
    try t.expectEqual(@as(usize, 32), confirmedCopyRampWidth(0, false, 160));
    try t.expectEqual(@as(usize, 64), confirmedCopyRampWidth(1, false, 160));
    try t.expectEqual(@as(usize, 160), confirmedCopyRampWidth(2, false, 160));
}

test "V19.1 TF_THOR_V191_SAM_GATE policy preserves default OFF and gates multi-stream/voice/short prompts" {
    const t = std.testing;
    try t.expect(!gateEnabledFor(null));
    try t.expect(!gateEnabledFor("0"));
    try t.expect(gateEnabledFor("1"));
    try t.expect(allowedForStreamEx(false, 32, 98, 48, 512, 65));
    try t.expect(allowedForStreamEx(false, 64, 2400, 16, 512, 65));

    try t.expect(!allowedForStreamEx(true, 2, 753, 512, 512, 65));
    try t.expect(!allowedForStreamEx(true, 32, 753, 512, 512, 65));
    try t.expect(!allowedForStreamEx(true, 1, 2438, 48, 512, 65));
    try t.expect(!allowedForStreamEx(true, 1, 2438, 64, 512, 65));
    try t.expect(!allowedForStreamEx(true, 1, 98, 384, 512, 65));
    try t.expect(allowedForStreamEx(true, 1, 753, 512, 512, 65));
    try t.expect(allowedForStreamEx(true, 0, 753, 512, 512, 65));

    setActiveStreams(32);
    try t.expectEqual(@as(u32, 32), activeStreams());
    setActiveStreams(0);
    try t.expectEqual(@as(u32, 0), activeStreams());
}
