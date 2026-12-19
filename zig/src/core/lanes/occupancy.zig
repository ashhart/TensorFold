//! RAIDFLASH occupancy for TensorFold 1.4.2 (DeepSeek-V4.1 port, from p1b-v2-hook).
//! k lanes of one job until the knee. --parallel is the seat cap: DSV4.1 TP3 serves
//! --parallel 6 (seats = srv.info.lanes = 6; /health.max_batch_size = 6).
//! No GPU, no TFKV/NIXL here: the seed lane warms the shared document prefix.

const std = @import("std");

pub const default_parallel: u32 = 8;
pub const default_window: u32 = 32;
pub const default_d_most: u32 = 7;
pub const seed_min_tokens: u32 = 16;
pub const short_think_tokens: u32 = 80;
pub const short_think_k: u32 = 4;
/// Auto packer (sin k explícito): codo 8 = asientos del DSV4.1 TP3 con --parallel 8
/// (2026-12-18: se relanzó con PARALLEL=8 y el motor abrió "slots: 8 live");
/// con 2+ usuarios los asientos se reparten.
pub const k_codo_packer: u32 = 8;
/// n_sections * stripe_tokens below this: TTFT of k lanes costs more than C1.
pub const min_raid_decode: u32 = 200;
/// Bytes of shared ENCARGO before synthetic stripes are worth it (~100 tok).
pub const min_prefix_bytes: u32 = 400;
/// DSV4.1 marca el corte de shared_prefixes solo si el system prompt llega a 512 tokens
/// (chat.prepare: cut >= 512). ~4 chars/token en prosa es-EN -> 2048 B quedaba al filo
/// (~450-500 tok); 3072 B garantiza el corte del ENCARGO para que las hermanas lo reanuden.
pub const min_shared_prefix_bytes: u32 = 3072;
pub const parteN: [8][]const u8 = .{
    "parte-1", "parte-2", "parte-3", "parte-4",
    "parte-5", "parte-6", "parte-7", "parte-8",
};

/// Opt-in width formula (`kind=functions`). Default RAID-0 is byte stripes.
pub const FUNCTIONS = [_][]const u8{ "facts", "gaps", "counter", "shortest", "check", "units", "neighbor", "close" };

pub const Stripe = struct {
    index: u32,
    start: u32,
    end: u32,
    span: []const u8,
};

/// Per-box EFI. Missing file → seats from --parallel, k_codo_job = k_codo_packer, probed=false.
pub const Efi = struct {
    seats: u32 = 8,
    k_codo_d: u32 = 8,
    k_codo_p_hot: u32 = 8,
    k_codo_p_cold: u32 = 1,
    k_codo_job: u32 = 6,
    stripe_tokens: u32 = 256,
    sister_k: u32 = 6,
    short_think_k: u32 = 4,
    seed_tokens: u32 = 16,
    probed: bool = false,
};

pub fn efiEmpty(seats: u32) Efi {
    const s = @max(@as(u32, 1), seats);
    return .{
        .seats = s,
        .k_codo_d = s,
        .k_codo_p_hot = s,
        .k_codo_p_cold = 1,
        .k_codo_job = @min(k_codo_packer, s),
        .stripe_tokens = 256,
        .sister_k = @min(k_codo_packer, s),
        .short_think_k = @min(short_think_k, s),
        .seed_tokens = seed_min_tokens,
        .probed = false,
    };
}

pub fn functionItems(k: u32, out: []Stripe) u32 {
    const want = @max(@as(u32, 1), @min(k, @as(u32, @intCast(out.len))));
    var i: u32 = 0;
    while (i < want) : (i += 1) {
        out[i] = .{ .index = i, .start = i, .end = i + 1, .span = FUNCTIONS[i % FUNCTIONS.len] };
    }
    return want;
}

fn snapCut(src: []const u8, ideal: usize, lo: usize, hi: usize) usize {
    const n = src.len;
    const lo_i = @min(lo, n);
    const hi_i = @min(@max(lo_i, hi), n);
    var id = ideal;
    if (id < lo_i) id = lo_i;
    if (id > hi_i) id = hi_i;
    const window = @max(@as(usize, 8), @min(@as(usize, 96), (hi_i - lo_i) / 8 + 8));
    const a = if (id > window) @max(lo_i, id - window) else lo_i;
    const b = @min(hi_i, id + window);
    if (std.mem.lastIndexOf(u8, src[a..b], "\n\n")) |rel| {
        const at = a + rel + 2;
        if (at >= lo_i and at <= hi_i) return at;
    }
    if (std.mem.lastIndexOfScalar(u8, src[a..b], '\n')) |rel| {
        const at = a + rel + 1;
        if (at >= lo_i and at <= hi_i) return at;
    }
    return id;
}

/// Map a written superblock into k addressed ranges covering [0, n) without overlap.
pub fn splitSuperblock(text: []const u8, k: u32, min_span: u32, out: []Stripe) u32 {
    const n = text.len;
    if (out.len == 0) return 0;
    const floor: usize = @max(@as(usize, 1), min_span);
    if (n < floor * 2) {
        out[0] = .{ .index = 0, .start = 0, .end = @intCast(n), .span = text };
        return 1;
    }
    var want: usize = @max(@as(usize, 1), k);
    want = @min(want, @max(@as(usize, 1), n / floor));
    want = @min(want, out.len);
    var cuts: [9]usize = undefined;
    cuts[0] = 0;
    var c: usize = 1;
    var i: usize = 1;
    while (i < want and c < cuts.len - 1) : (i += 1) {
        const ideal = (i * n) / want;
        const lo = cuts[c - 1] + floor;
        const remain = want - i;
        const hi = n - floor * remain;
        if (lo >= hi) break;
        var cut = snapCut(text, ideal, lo, hi);
        if (cut <= cuts[c - 1]) cut = @min(hi, cuts[c - 1] + floor);
        if (cut >= hi) break;
        cuts[c] = cut;
        c += 1;
    }
    cuts[c] = n;
    c += 1;
    var out_n: u32 = 0;
    var j: usize = 0;
    while (j + 1 < c and out_n < out.len) : (j += 1) {
        const a = cuts[j];
        const b = cuts[j + 1];
        if (b > a) {
            out[out_n] = .{ .index = out_n, .start = @intCast(a), .end = @intCast(b), .span = text[a..b] };
            out_n += 1;
        }
    }
    if (out_n == 0) {
        out[0] = .{ .index = 0, .start = 0, .end = @intCast(n), .span = text };
        return 1;
    }
    return out_n;
}

/// How the ENCARGO was split. All except `none` may RAID if decode is enough.
pub const Spine = enum {
    none,
    /// Client passed sections[] (N files, N sources, N agent tasks).
    explicit,
    template,
    enum_list,
    list,
    questions,
    /// Long blob, no outline: parte-1..k with the SAME document as prefix.
    synthetic,
    /// N independent ReAct tools in one turn (grep + read + glob). Causal chain stays k=1.
    tools,
};

pub fn spineCanRaid(s: Spine) bool {
    return s != .none;
}

pub const Kind = enum { decode, prefill_one, prefill_many, packer };

pub fn splitLanes(n_users: u32, parallel: u32, k_codo: u32) [8]u32 {
    var out: [8]u32 = @splat(0);
    const n = @max(@as(u32, 1), n_users);
    const cap = @max(@as(u32, 1), parallel);
    const codo = @max(@as(u32, 1), k_codo);
    var active = @min(n, cap);
    const usable = @min(cap, active * codo);
    if (usable < active) active = usable;
    if (active == 0) return out;
    const base = usable / active;
    const rem = usable % active;
    var i: u32 = 0;
    while (i < n and i < 8) : (i += 1) {
        if (i < active) {
            out[i] = base + @as(u32, if (i < rem) 1 else 0);
        }
    }
    return out;
}

/// Draft depth that still fits the shared verify window.
/// WINDOW=32 / 8 streams → 4 rows/stream. most=7 does not fit.
pub fn mostForLanes(n: u32, window: u32, d_most: u32) u32 {
    const nn = @max(@as(u32, 1), n);
    const rows = @max(@as(u32, 1), window / nn);
    const m = @min(d_most, rows);
    return @max(@as(u32, 1), m);
}

pub fn kCodo(kind: Kind, parallel: u32, thinking: bool, max_tokens: u32) u32 {
    if (kind == .prefill_one) return 1;
    const cap = @max(@as(u32, 1), parallel);
    if (kind == .decode and thinking and max_tokens <= short_think_tokens) {
        return @min(short_think_k, cap);
    }
    if (kind == .packer) return @min(k_codo_packer, cap);
    return cap;
}

pub fn chooseK(kind: Kind, n_users: u32, user_index: u32, parallel: u32, thinking: bool, max_tokens: u32, n_work: u32) u32 {
    const cap = @max(@as(u32, 1), parallel);
    const codo = kCodo(kind, cap, thinking, max_tokens);
    const ks = splitLanes(n_users, cap, codo);
    const ui = user_index;
    var mine: u32 = if (ui < 8) ks[ui] else 0;
    if (mine == 0) mine = 1;
    if (n_work > 0) mine = @min(mine, n_work);
    return @min(@min(mine, cap), codo);
}

pub const SeedPlan = struct { seed_k: u32, sister_k: u32, seed_tokens: u32 };

/// How many oleadas to cover n_sections at `width` seats. Width is k_codo (6), not n_sections.
pub fn wavePlan(n_sections: u32, width: u32) struct { waves: u32, width: u32 } {
    const w = @max(@as(u32, 1), width);
    const n = @max(@as(u32, 1), n_sections);
    return .{ .waves = (n + w - 1) / w, .width = w };
}

pub fn seedThenSisters(n_users: u32, user_index: u32, parallel: u32, n_sections: u32) SeedPlan {
    return .{
        .seed_k = chooseK(.prefill_one, n_users, user_index, parallel, false, 0, 0),
        .sister_k = chooseK(.packer, n_users, user_index, parallel, false, 0, n_sections),
        .seed_tokens = seed_min_tokens,
    };
}

pub const PackerDecision = struct {
    raid: bool,
    k: u32,
    seed_tokens: u32,
    why: []const u8,
};

/// RAIDFLASH occupancy: long identical prefix + k seats. Outline is one spine, not the only one.
pub fn decidePacker(
    n_sections: u32,
    spine: Spine,
    prefix_bytes: u32,
    stripe_tokens: u32,
    thinking: bool,
    parallel: u32,
    n_users: u32,
    user_index: u32,
    k_explicit: ?u32,
) PackerDecision {
    // Short think / ping: 1 seat. Long-horizon agent (mt largo o N subtareas): RAID.
    if (thinking and n_sections < 2 and stripe_tokens <= short_think_tokens)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "thinking_vanilla" };
    if (!spineCanRaid(spine)) {
        if (prefix_bytes >= min_prefix_bytes and stripe_tokens >= 256) {
            const k0 = chooseK(.packer, n_users, user_index, parallel, false, 0, 0);
            if (k0 >= 2) return .{ .raid = true, .k = k0, .seed_tokens = seed_min_tokens, .why = "raid_horizon" };
            return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = if (n_users > 1) "no_seats" else "chat_short" };
        }
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "chat_short" };
    }
    if (spine == .synthetic and prefix_bytes < min_prefix_bytes)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "prefix_short" };
    if (n_sections < 2) return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "single_section" };
    const total = n_sections * @max(@as(u32, 1), stripe_tokens);
    if (total < min_raid_decode) return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "short_decode" };
    if (k_explicit) |ex| {
        if (ex <= 1) return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "k_explicit_1" };
    }
    var k = chooseK(.packer, n_users, user_index, parallel, false, 0, n_sections);
    if (k_explicit) |ex| k = @min(k, @min(ex, @max(@as(u32, 1), n_sections)));
    if (k < 2) return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "no_seats" };
    const why: []const u8 = blk: {
        if (n_users > 1) break :blk "raid_team";
        if (stripe_tokens >= 256 and (spine == .synthetic or spine == .explicit))
            break :blk "raid_horizon";
        break :blk switch (spine) {
            .explicit => "raid_files",
            .template => "raid_outline",
            .enum_list => "raid_enum",
            .list => "raid_list",
            .questions => "raid_questions",
            .synthetic => "raid_blob",
            .tools => "raid_tools",
            .none => "raid_horizon",
        };
    };
    return .{ .raid = true, .k = k, .seed_tokens = seed_min_tokens, .why = why };
}

fn toolNameEq(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}

/// Distinct tool names in one ReAct turn. Same name twice is still one tool.
pub fn uniqueToolCount(names: []const []const u8) u32 {
    var n: u32 = 0;
    var i: usize = 0;
    while (i < names.len) : (i += 1) {
        var seen = false;
        var j: usize = 0;
        while (j < i) : (j += 1) {
            if (toolNameEq(names[i], names[j])) {
                seen = true;
                break;
            }
        }
        if (!seen) n += 1;
    }
    return n;
}

/// ReAct fan-out: other tools in the same turn, no data dependency.
/// causal=true (call → result → next call) stays k=1 even if N names.
/// Unique names < 2 (same tool twice) stays k=1.
/// Independent grep+read+glob: k = min(unique, codo, parallel). Short JSON; no min_raid_decode.
pub fn decideReAct(
    names: []const []const u8,
    causal: bool,
    prefix_bytes: u32,
    parallel: u32,
) PackerDecision {
    if (causal)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "tools_causal" };
    const n = uniqueToolCount(names);
    if (n < 2)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "tools_same" };
    if (prefix_bytes < min_prefix_bytes)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "prefix_short" };
    const k = @min(n, @min(k_codo_packer, @max(@as(u32, 1), parallel)));
    if (k < 2)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "no_seats" };
    return .{ .raid = true, .k = k, .seed_tokens = seed_min_tokens, .why = "raid_tools" };
}

/// Debug Plan-Then-Act: seed = plan, k sisters = hipótesis/then independientes, 1 act = juez.
/// linear=true (paso 2 usa el output del 1) stays k=1.
/// n_hyp < 2 stays k=1. El act no es una hermana más: corre después, con el digest.
pub fn decideDebug(
    n_hyp: u32,
    linear: bool,
    prefix_bytes: u32,
    parallel: u32,
) PackerDecision {
    if (linear)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "debug_causal" };
    if (n_hyp < 2)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "debug_single" };
    if (prefix_bytes < min_prefix_bytes)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "prefix_short" };
    const k = @min(n_hyp, @min(k_codo_packer, @max(@as(u32, 1), parallel)));
    if (k < 2)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "no_seats" };
    return .{ .raid = true, .k = k, .seed_tokens = seed_min_tokens, .why = "raid_debug" };
}

/// CoT best-of-k: k pensamientos cortos (content, thinking off) + 1 juez que los cita y elige.
/// Concat de k traces NO es la respuesta. vote=false → una cadena, k=1.
pub fn decideCoT(
    n_thoughts: u32,
    vote: bool,
    prefix_bytes: u32,
    parallel: u32,
) PackerDecision {
    if (!vote)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "thinking_vanilla" };
    if (n_thoughts < 2)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "thinking_vanilla" };
    if (prefix_bytes < min_prefix_bytes)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "prefix_short" };
    const k = @min(n_thoughts, @min(k_codo_packer, @max(@as(u32, 1), parallel)));
    if (k < 2)
        return .{ .raid = false, .k = 1, .seed_tokens = 0, .why = "no_seats" };
    return .{ .raid = true, .k = k, .seed_tokens = seed_min_tokens, .why = "raid_cot_vote" };
}

/// RAIDFLASH-D turbo: acceptance rate → depth, then cap to the window.
pub fn depthNext(most: u32, rate: f64, window: u32, n: u32) u32 {
    const cap = mostForLanes(n, window, most);
    if (rate < 0.8) return 1;
    if (rate < 0.9) return @max(@as(u32, 2), @min(cap, (cap + 1) / 2));
    return cap;
}

test "split three users" {
    const ks = splitLanes(3, 8, 8);
    try std.testing.expectEqual(@as(u32, 3), ks[0]);
    try std.testing.expectEqual(@as(u32, 3), ks[1]);
    try std.testing.expectEqual(@as(u32, 2), ks[2]);
}

test "switcher reparte seats: varios usuarios comparten; sin seat -> cola (k=1)" {
    // PARALLEL=1: un solo seat; el primero lo toma, el segundo espera (share 0 -> chooseK lo deja en k=1)
    const one = splitLanes(2, 1, 6);
    try std.testing.expectEqual(@as(u32, 1), one[0]);
    try std.testing.expectEqual(@as(u32, 0), one[1]);
    try std.testing.expectEqual(@as(u32, 1), chooseK(.packer, 2, 1, 1, false, 0, 4));
    // PARALLEL=6 con 2 usuarios: 3 y 3
    const two = splitLanes(2, 6, 6);
    try std.testing.expectEqual(@as(u32, 3), two[0]);
    try std.testing.expectEqual(@as(u32, 3), two[1]);
    // 4 usuarios en 6 seats: 2,2,1,1
    const four = splitLanes(4, 6, 6);
    try std.testing.expectEqual(@as(u32, 2), four[0]);
    try std.testing.expectEqual(@as(u32, 1), four[3]);
    // 9 usuarios en 8 seats: el que llega de 9no no tiene seat (share 0 -> k=1)
    try std.testing.expectEqual(@as(u32, 1), chooseK(.packer, 9, 7, 8, false, 0, 4));
    try std.testing.expectEqual(@as(u32, 1), chooseK(.packer, 9, 8, 8, false, 0, 4));
    // con 2 usuarios el horizonte (blob sin secciones) reparte: 8 seats -> k=4 (no k_codo 6)
    const h2 = decidePacker(0, .none, 800, 256, false, 8, 2, 0, null);
    try std.testing.expect(h2.raid);
    try std.testing.expectEqual(@as(u32, 4), h2.k);
    // 8 usuarios en 8 seats: 1 cada uno, sin stripe (vanilla, va a la cola del engine)
    try std.testing.expect(!decidePacker(0, .none, 800, 256, false, 8, 8, 7, null).raid);
    // k explicito no puede pisar el share justo: 2 usuarios comparten 8 -> max 4
    try std.testing.expectEqual(@as(u32, 4), decidePacker(6, .explicit, 800, 256, false, 8, 2, 0, 8).k);
}

test "most window" {
    try std.testing.expectEqual(@as(u32, 7), mostForLanes(1, 32, 7));
    try std.testing.expectEqual(@as(u32, 7), mostForLanes(4, 32, 7));
    try std.testing.expectEqual(@as(u32, 4), mostForLanes(8, 32, 7));
}

test "thinking short k" {
    try std.testing.expectEqual(@as(u32, 4), chooseK(.decode, 1, 0, 8, true, 80, 0));
    try std.testing.expectEqual(@as(u32, 8), chooseK(.decode, 1, 0, 8, true, 256, 0));
}

test "seed then sisters" {
    const p = seedThenSisters(1, 0, 8, 8);
    try std.testing.expectEqual(@as(u32, 1), p.seed_k);
    try std.testing.expectEqual(@as(u32, 8), p.sister_k);
    try std.testing.expectEqual(@as(u32, 16), p.seed_tokens);
}

test "packer codo 8" {
    try std.testing.expectEqual(@as(u32, 8), chooseK(.packer, 1, 0, 8, false, 0, 8));
    try std.testing.expectEqual(@as(u32, 4), chooseK(.packer, 1, 0, 8, false, 0, 4));
    try std.testing.expectEqual(@as(u32, 4), chooseK(.packer, 1, 0, 4, false, 0, 8));
}

test "decidePacker: RAID con outline, blob, preguntas; hola no" {
    const raid = decidePacker(6, .template, 800, 256, false, 8, 1, 0, null);
    try std.testing.expect(raid.raid);
    try std.testing.expectEqual(@as(u32, 6), raid.k);
    try std.testing.expectEqualStrings("raid_outline", raid.why);

    try std.testing.expectEqualStrings("raid_horizon", decidePacker(6, .synthetic, 800, 256, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("raid_blob", decidePacker(6, .synthetic, 800, 80, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("raid_questions", decidePacker(4, .questions, 800, 256, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("raid_files", decidePacker(6, .explicit, 800, 200, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("raid_horizon", decidePacker(6, .explicit, 800, 256, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("raid_team", decidePacker(6, .explicit, 800, 256, false, 8, 3, 0, null).why);
    try std.testing.expectEqualStrings("raid_horizon", decidePacker(0, .none, 800, 256, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("chat_short", decidePacker(0, .none, 20, 256, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("chat_short", decidePacker(0, .none, 800, 80, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("prefix_short", decidePacker(6, .synthetic, 40, 256, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("single_section", decidePacker(1, .template, 800, 256, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("thinking_vanilla", decidePacker(1, .none, 40, 80, true, 8, 1, 0, null).why);
    try std.testing.expect(decidePacker(6, .template, 800, 256, true, 8, 1, 0, null).raid);
    try std.testing.expectEqualStrings("raid_horizon", decidePacker(6, .explicit, 800, 512, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("short_decode", decidePacker(6, .template, 800, 20, false, 8, 1, 0, null).why);
    try std.testing.expectEqualStrings("k_explicit_1", decidePacker(6, .template, 800, 256, false, 8, 1, 0, 1).why);
    const k4 = decidePacker(4, .list, 800, 256, false, 8, 1, 0, 4);
    try std.testing.expect(k4.raid);
    try std.testing.expectEqual(@as(u32, 4), k4.k);
    try std.testing.expectEqualStrings("raid_tools", decidePacker(4, .tools, 800, 80, false, 8, 1, 0, null).why);
}

test "decideReAct: other tools parallel; same tool / causal stay k=1" {
    const fan = [_][]const u8{ "grep", "read_file", "glob", "web_search" };
    const raid = decideReAct(&fan, false, 800, 8);
    try std.testing.expect(raid.raid);
    try std.testing.expectEqual(@as(u32, 4), raid.k);
    try std.testing.expectEqualStrings("raid_tools", raid.why);

    try std.testing.expectEqualStrings("tools_causal", decideReAct(&fan, true, 800, 8).why);
    try std.testing.expectEqual(@as(u32, 1), decideReAct(&fan, true, 800, 8).k);

    const same = [_][]const u8{ "get_weather", "Get_Weather" };
    try std.testing.expectEqualStrings("tools_same", decideReAct(&same, false, 800, 8).why);

    const one = [_][]const u8{"grep"};
    try std.testing.expectEqualStrings("tools_same", decideReAct(&one, false, 800, 8).why);

    try std.testing.expectEqual(@as(u32, 3), uniqueToolCount(&[_][]const u8{ "grep", "read_file", "grep", "Glob" }));
    const k2 = decideReAct(&fan, false, 800, 2);
    try std.testing.expectEqual(@as(u32, 2), k2.k);
}

test "decideDebug: plan+N then parallel; linear chain k=1" {
    const raid = decideDebug(4, false, 800, 8);
    try std.testing.expect(raid.raid);
    try std.testing.expectEqual(@as(u32, 4), raid.k);
    try std.testing.expectEqualStrings("raid_debug", raid.why);
    try std.testing.expectEqual(@as(u32, 16), raid.seed_tokens);
    try std.testing.expectEqualStrings("debug_causal", decideDebug(4, true, 800, 8).why);
    try std.testing.expectEqualStrings("debug_single", decideDebug(1, false, 800, 8).why);
}

test "decideCoT: vote cites k thoughts; vanilla chain k=1" {
    const vote = decideCoT(4, true, 800, 8);
    try std.testing.expect(vote.raid);
    try std.testing.expectEqual(@as(u32, 4), vote.k);
    try std.testing.expectEqualStrings("raid_cot_vote", vote.why);
    try std.testing.expectEqualStrings("thinking_vanilla", decideCoT(4, false, 800, 8).why);
    try std.testing.expectEqualStrings("thinking_vanilla", decideCoT(1, true, 800, 8).why);
}

test "wavePlan: 24 secciones a ancho 6 son 4 oleadas" {
    const p = wavePlan(24, 6);
    try std.testing.expectEqual(@as(u32, 4), p.waves);
    try std.testing.expectEqual(@as(u32, 6), p.width);
    try std.testing.expectEqual(@as(u32, 1), wavePlan(6, 6).waves);
    try std.testing.expectEqual(@as(u32, 2), wavePlan(7, 6).waves);
    try std.testing.expectEqual(@as(u32, 1), wavePlan(1, 6).waves);
}

test "depth turbo vs window" {
    try std.testing.expectEqual(@as(u32, 1), depthNext(7, 0.7, 32, 1));
    try std.testing.expectEqual(@as(u32, 7), depthNext(7, 0.95, 32, 1));
    try std.testing.expectEqual(@as(u32, 4), depthNext(7, 0.95, 32, 8));
}

test "functionItems: k roles, no pad fake" {
    var buf: [8]Stripe = undefined;
    const n = functionItems(3, &buf);
    try std.testing.expectEqual(@as(u32, 3), n);
    try std.testing.expectEqualStrings("facts", buf[0].span);
    try std.testing.expectEqualStrings("gaps", buf[1].span);
    try std.testing.expectEqualStrings("counter", buf[2].span);
    try std.testing.expectEqual(@as(u32, 8), functionItems(8, &buf));
    try std.testing.expectEqualStrings("close", buf[7].span);
}

test "splitSuperblock: cubre [0,n) sin overlap" {
    const src = "aaaa\n\nbbbb\n\ncccc\n\ndddd\n\neeee\n\nffff";
    var buf: [8]Stripe = undefined;
    const n = splitSuperblock(src, 3, 4, &buf);
    try std.testing.expect(n >= 2);
    try std.testing.expectEqual(@as(u32, 0), buf[0].start);
    try std.testing.expectEqual(@as(u32, @intCast(src.len)), buf[n - 1].end);
    var i: u32 = 1;
    while (i < n) : (i += 1) {
        try std.testing.expectEqual(buf[i - 1].end, buf[i].start);
    }
    const tiny = splitSuperblock("hola", 6, 64, &buf);
    try std.testing.expectEqual(@as(u32, 1), tiny);
}

test "efiEmpty: k_codo_job es codo 8" {
    const e = efiEmpty(8);
    try std.testing.expectEqual(@as(u32, 8), e.seats);
    try std.testing.expectEqual(@as(u32, 8), e.k_codo_job);
    try std.testing.expect(!e.probed);
}
