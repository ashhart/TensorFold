//! GLM-5.4's loop on CUDA: its middle layers run twice, the second cycle on the first's keys plus a window of its own.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cuda_pdl = @import("cuda_pdl.zig");
const cfg = @import("config.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const fw = @import("cuda_forward.zig");
const glue = @import("cuda_glue.zig");
const latent = @import("cuda_latent.zig");
const pieces_mod = @import("cuda_forward_pieces.zig");
const weights = @import("cuda_weights.zig");

/// Rows each second key set holds: a prompt chunk's, the window before it and a verify window's rollback, and room.
pub const key_rows = 2560;
/// Rows before its own that a row reads of its layer's second key set (the release's window of 128, itself included).
const reach = 127;
/// The rows before a pass a rebase keeps: the window its first row reads, and a verify window's rolled back rows.
const keep_rows = reach + 1 + fw.window_rows;
/// torch.nn.functional.rms_norm's default epsilon, fp32's own on a bf16 tensor too, which the gate's norm takes.
pub const gate_eps: f32 = std.math.floatEps(f32);

fn has(c: *const cfg.Config) bool {
    return c.loop.body > 0;
}

/// Refused before anything loads: paths that do not carry the second key set yet, and stored weights packed at load.
pub fn refused(c: *const cfg.Config, layers: usize, o: anytype) !void {
    if (!has(c)) return;
    const s = &o.settings;
    if (s.pages or s.kv8 or s.solo or s.pair or s.graphs or s.kv_host != 0 or s.kv_split or o.drafter) return error.LoopSetting;
    if (s.dense_bits != 16 or s.head_bits != 16) return error.LoopSetting;
    if (layers != c.layers and layers > c.loop.prelude + c.loop.body) return error.LoopCutShort; // a cut inside the coda
}

/// The two cycles' gates, each uploaded as [hidden weights | bias] bf16; zeros without a loop.
pub fn loadGates(L: anytype, io: std.Io, dir: []const u8) !void {
    const c = &L.w.config;
    if (!has(c)) return;
    var ck = try core.Checkpoint.openModelPrefix(L.gpa, io, dir, "loop_region_gate_1_");
    defer core.checkpoint.cache.close(&ck);
    for (&L.w.loop_gates, 0..) |*g, i| {
        var name: [40]u8 = undefined;
        const w = try ck.get(try std.fmt.bufPrint(&name, "loop_region_gate_1_{d}.weight", .{i}));
        if (w.numel() != c.hidden) return error.UnexpectedTensor;
        try L.whole(w, .bf16);
        const b = try ck.get(try std.fmt.bufPrint(&name, "loop_region_gate_1_{d}.bias", .{i}));
        if (b.numel() != 1) return error.UnexpectedTensor;
        try L.whole(b, .bf16);
        g.* = try L.put("loop_gate.{d}", .{i});
    }
}

/// A sequence's second key sets, one a looped layer: rows [base, base + key_rows) of each.
pub const Keys = struct {
    buf: cuda.DeviceBuffer,
    row: usize,
    base: usize = 0,
    end: usize = 0, // rows written: a pass starts at or before it

    fn stride(row: usize) usize {
        return (key_rows + 1) * row; // a spare row, to start a whole number of rows from the layer's first cache
    }

    /// Every set's bytes: they lie in the stream's arena, where an i32 row index reaches them from any first cache.
    pub fn bytes(c: *const cfg.Config, layers: usize) usize {
        return if (twice(c, layers)) c.loop.body * stride(c.latentRow() * 2) else 0;
    }

    /// Whether `layers` loaded layers run the second cycle: a cut model (TF_GLM_LAYERS) ends inside the first.
    fn twice(c: *const cfg.Config, layers: usize) bool {
        return has(c) and layers == c.layers;
    }

    /// The sets at `ptr`, `bytes` of the arena.
    pub fn init(d: *const cuda.Driver, c: *const cfg.Config, layers: usize, ptr: u64) ?Keys {
        if (!twice(c, layers)) return null;
        return .{ .buf = .{ .d = d, .ptr = ptr, .len = bytes(c, layers), .borrowed = true }, .row = c.latentRow() * 2 };
    }

    /// Bytes from `lc` to `p`, either first.
    fn apart(p: u64, lc: u64) !i64 {
        return (std.math.cast(i64, p) orelse return error.LoopKeysTooFar) - (std.math.cast(i64, lc) orelse return error.LoopKeysTooFar);
    }

    /// Looped layer `i`'s set, a whole number of rows from `lc`, so one token list reaches both.
    pub fn at(k: *const Keys, i: usize, lc: u64) !u64 {
        const p = k.buf.ptr + i * stride(k.row);
        const past = @mod(try apart(p, lc), @as(i64, @intCast(k.row)));
        const set = if (past == 0) p else p + (k.row - @as(u64, @intCast(past)));
        const rows = @divExact(try apart(set, lc), @as(i64, @intCast(k.row)));
        if (@abs(rows) > std.math.maxInt(i32) - key_rows) return error.LoopKeysTooFar; // a list's entries are i32
        return set;
    }

    /// Rows below `pos` a kept state carries of each set: those the row at `pos` reads.
    pub fn kept(pos: usize) usize {
        return @min(pos, reach);
    }

    /// Whether each set still has the rows a state kept at `pos` carries.
    pub fn holds(k: *const Keys, pos: usize) bool {
        return pos <= k.end and pos - kept(pos) >= k.base;
    }

    /// The sets as a restore to `pos` leaves them: the kept rows at the front, whatever the slot held before.
    pub fn hold(k: *Keys, pos: usize) void {
        k.base = pos - kept(pos);
        k.end = pos;
    }

    /// Where looped layer `i`'s kept rows start. Meaningful bytes only where `holds(pos)`; a sizing plan reads none.
    pub fn keptAt(k: *const Keys, i: usize, lc: u64, pos: usize) !u64 {
        return try k.at(i, lc) +% (pos - kept(pos)) * k.row -% k.base * k.row;
    }

    /// Room for `rows` rows at `pos`; when they run past the end, the rows a pass still reads move to the front.
    fn ready(k: *Keys, stream: cuda.Stream, caches: []const dsa_block.Caches, pos: usize, rows: usize) !void {
        if (pos == 0) {
            k.base = 0;
            k.end = 0;
        }
        if (pos > k.end or pos < k.base or (k.base > 0 and pos - k.base < reach)) return error.LoopKeysMissing;
        if (rows > key_rows - 2 * keep_rows) return error.BadWindow; // so a rebase's source stays past its destination
        if (pos + rows > k.base + key_rows) {
            const nb = pos - keep_rows; // past base + keep_rows, so past every row the copies write
            const d = k.buf.d;
            for (caches, 0..) |c, i| {
                const p = try k.at(i, c.lc);
                try d.check(d.api.cuMemcpyDtoDAsync_v2(p, p + (nb - k.base) * k.row, keep_rows * k.row, stream.handle), "cuMemcpyDtoDAsync");
            }
            k.base = nb;
        }
        k.end = pos + rows;
    }
};

/// The loop's scratch beside a Buffers: each indexed looped layer's picks until the second cycle, a cycle's input rows.
pub const Scratch = struct {
    buf: cuda.DeviceBuffer,
    picks: u64, // i32 [indexed looped layers][rows][index_topk]
    picked: u64, // i32 [indexed looped layers][rows]
    input: u64, // bf16 [rows][hidden]
    rows: usize,

    pub fn init(d: *const cuda.Driver, c: *const cfg.Config, rows: usize) !?Scratch {
        if (!has(c)) return null;
        const n = group(c, c.loop.prelude + c.loop.body - 1) + 1;
        const bytes = n * rows * c.keyWidth() * 4;
        const buf = try cuda.DeviceBuffer.alloc(d, bytes + n * rows * 4 + rows * c.hidden * 2);
        return .{ .buf = buf, .picks = buf.ptr, .picked = buf.ptr + bytes, .input = buf.ptr + bytes + n * rows * 4, .rows = rows };
    }

    /// `s` with its token lists at looped layer `j`'s own place, where its second cycle finds them.
    pub fn lists(x: *const Scratch, c: *const cfg.Config, s: dsa_block.Scratch, j: u32) dsa_block.Scratch {
        var out = s;
        out.tokens = x.picks + group(c, j) * x.rows * c.keyWidth() * 4;
        out.counts = x.picked + group(c, j) * x.rows * 4;
        return out;
    }
};

/// Looped layer `j`'s place among the looped layers that pick for themselves: its indexed layer's.
pub fn group(c: *const cfg.Config, j: u32) usize {
    var n: usize = 0;
    for (c.loop.prelude + 1..j + 1) |i| n += @intFromBool(!c.shared.isSet(i));
    return n;
}

/// The unpieced walk over the layer passes, each site as Forward.whole's; GLM-5.3's walks stay as they are.
pub fn whole(f: *const fw.Forward, R: usize) !void {
    const c = &f.ranks[0].w.config;
    const loop = c.loop;
    const passes = pieces_mod.passes(f);
    const pf = f.prefetch();
    try begin(f, R);
    for (0..passes) |i| {
        const j = pieces_mod.layerOf(f, i);
        const l0 = &f.ranks[0].w.layers[j];
        for (f.ranks) |r| {
            const l = r.w.layers[j];
            try f.pre(r, l.attn_hc, l.in_norm, R);
            try attendPass(f, r, @intCast(i), R);
            try dsa_block.fill(f.set(), f.stream, l.mixer.mla, r.b.dsa, 0, R, fw.Forward.slot(r, R));
        }
        if (f.prof) |p| p.mark(f.stream, .mla);
        if (pf) |p| try p.fork(f.stream, j, .f);
        try resolve(f, R);
        if (f.prof) |p| p.mark(f.stream, .gather_a);
        for (f.ranks) |r| {
            const l = r.w.layers[j];
            try f.pre(r, l.ffn_hc, l.post_norm, R);
            try f.ffn(r, l, R, fw.Forward.slot(r, R));
        }
        if (f.prof) |p| p.mark(f.stream, if (l0.ffn == .dense) .dense else .shared);
        // site n of a layer reads the one after it: name the one before the next pass's
        if (pf) |p| if (i + 1 < passes) try p.fork(f.stream, loop.layerOf(@intCast(i + 1)) - 1, .n);
        try resolve(f, R);
        if (f.prof) |p| p.mark(f.stream, .gather_b);
        for (f.ranks) |r| try passed(f, r, i, 0, R);
    }
    for (f.ranks) |r| try glue.streamMean(f.set(), f.stream, r.b.x, r.b.hidden, R, c.hidden, c.hc);
    if (pf) |p| try p.join(f.stream);
}

/// A prompt chunk's passes in row pieces, as Forward.pieced's: the same kernels and bits as whole's.
pub fn pieced(f: *const fw.Forward, p: *const pieces_mod.Pieces, R: usize, cut: []const [2]usize) !void {
    try begin(f, R);
    for (f.ranks) |r| try f.pre(r, r.w.layers[0].attn_hc, r.w.layers[0].in_norm, R);
    for (0..pieces_mod.passes(f)) |i| {
        const j = pieces_mod.layerOf(f, i);
        for (f.ranks) |r| try attendPass(f, r, @intCast(i), R);
        try pieces_mod.exchangePieces(f, p, i, .mixer, cut);
        try pieces_mod.gluePieces(f, p, i, .mixer, cut);
        for (f.ranks) |r| try f.ffn(r, r.w.layers[j], R, null);
        try pieces_mod.exchangePieces(f, p, i, .ffn, cut);
        try pieces_mod.gluePieces(f, p, i, .ffn, cut);
    }
}

/// Room in every sequence's second key sets for the pass's rows.
fn begin(f: *const fw.Forward, R: usize) !void {
    const loop = f.ranks[0].w.config.loop;
    const layers = f.ranks[0].w.layers.len;
    for (f.ranks) |r| {
        if (r.segs.len > 0) return error.LoopSetting;
        if (r.st.loop) |*k| try k.ready(f.stream, r.st.caches[@min(loop.prelude, layers)..@min(loop.prelude + loop.body, layers)], r.st.pos, R);
    }
}

/// Pass `i`'s attention on the normed rows, up to its out_proj.
fn attendPass(f: *const fw.Forward, r: fw.Rank, i: u32, R: usize) !void {
    const c = &r.w.config;
    const loop = c.loop;
    const j = loop.layerOf(i);
    const looped = i >= loop.prelude and i < loop.prelude + loop.body * loop.cycles;
    const k: dsa_block.Kernels = .{ .set = f.set(), .ops = f.m.ops(), .prof = f.prof, .split = f.indexSplit(r), .columns = f.dsaColumns(r), .ranks = try @import("cuda_kv_ranks.zig").of(f, r, j) };
    const a = r.w.layers[j].mixer.mla;
    if (looped and i >= loop.prelude + loop.body) return second(k, f.stream, a, r, j, R);
    const s = if (looped) r.b.loop.?.lists(c, r.b.dsa, j) else r.b.dsa;
    const nch = @min(latent.chunksFor(r.st.pos + R), r.b.nch);
    try dsa_block.body(k, f.stream, a, r.st.caches[j], s, r.b.normed, c.hidden, R, r.st.pos_dev, r.st.pos, nch, r.b.part_rows);
}

/// Rows lo..hi after pass `i`: a cycle's last blends them with the rows it began from; the next cycle's start is kept.
pub fn passed(f: *const fw.Forward, r: fw.Rank, i: usize, lo: usize, hi: usize) !void {
    const c = &r.w.config;
    const loop = c.loop;
    if (r.w.layers.len != c.layers or i + 1 < loop.prelude) return; // a cut load ends inside the first cycle
    const at = i + 1 - loop.prelude;
    if (at % loop.body != 0 or at > loop.body * loop.cycles) return;
    const cycle = at / loop.body; // the cycles behind the rows
    if (cycle > 0) try gate(f, r, cycle - 1, lo, hi);
    const D = c.hidden * 2;
    if (cycle < loop.cycles) try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(r.b.loop.?.input + lo * D, r.b.x + lo * D, (hi - lo) * D, f.stream.handle), "cuMemcpyDtoDAsync");
}

fn resolve(f: *const fw.Forward, R: usize) !void {
    if (!try @import("cuda_boundary.zig").resolvePost(f, R)) for (f.ranks) |r| try f.post(r, R);
}

/// The attention of a looped layer's second cycle up to its out_proj.
fn second(k: dsa_block.Kernels, stream: cuda.Stream, layer: dsa_block.Layer, r: fw.Rank, j: u32, rows: usize) !void {
    const c = &r.w.config;
    const st = r.st;
    const s = r.b.dsa;
    var l = layer;
    l.index.own = false; // it reads the first cycle's picks, and keeps no index keys
    try dsa_block.prepareKernels(k, stream, l, s, r.b.normed, c.hidden, rows, false);
    const first = st.caches[j].lc;
    const keys = &st.loop.?;
    const set = try keys.at(j - c.loop.prelude, first);
    const own: dsa_block.Caches = .{ .lc = set -% keys.base * keys.row, .ik = 0, .ig = 0, .pk = 0, .pk_rows = 0 };
    try dsa_block.writeLatent(k.set, stream, l, own, s, .{}, st.pos_dev, rows);
    try dsa_block.ropeQueries(k.set, stream, l, s, rows, st.pos_dev);
    try keyLists(k, stream, r, j, rows);
    try attend(k.set, stream, s, first, c.keyWidth() + c.loop.window, rows, l.heads, l.row(), l.scale());
    try latent.expandV(k.set, stream, s.ol, l.wv, s.vn, rows, l.heads, l.dv, l.lw);
}

/// The second cycle's absorbed queries over keyLists' lists of `w` rows from `first`: fp32 softmax weights.
pub fn attend(set: glue.Set, stream: cuda.Stream, s: dsa_block.Scratch, first: u64, w: usize, rows: usize, heads: usize, row: usize, scale: f32) !void {
    if (row != latent.roped_row) return error.LatentShape;
    const p = s.partials;
    const n = latent.chunksFor(w);
    try (set.mla orelse return error.NoRopedKernels).chunksOn(stream, s.qa, first, 0, .{ .tokens = s.tokens, .counts = s.counts, .w = w, .sparse = true, .fp32_weights = true }, .{ .po = p.po, .pm = p.pm, .pl = p.pl }, rows, heads, n, scale);
    try latent.merge(set, stream, p, s.ol, s.counts, rows, heads, row, n, true);
}

/// Looped layer `j`'s second cycle's key lists for the pass's rows into the scratch's token lists (tf_glm_loop_tokens).
pub fn keyLists(k: dsa_block.Kernels, stream: cuda.Stream, r: fw.Rank, j: u32, rows: usize) !void {
    const c = &r.w.config;
    const st = r.st;
    const s = r.b.dsa;
    const picked = r.b.loop.?.lists(c, s, j);
    const first = st.caches[j].lc;
    const keys = &st.loop.?;
    const set = try keys.at(j - c.loop.prelude, first);
    const w = c.keyWidth();
    // without a chosen list the first cycle attended every key
    const chosen = dsa_block.sparseRows(r.w.layers[j].mixer.mla, st.pos, rows);
    const shift = @divExact(try Keys.apart(set, first), @as(i64, @intCast(keys.row))) - @as(i64, @intCast(keys.base));
    var lists: Lists = .{ .picks = if (chosen) picked.tokens else 0, .picked = if (chosen) picked.counts else 0, .w = w, .pos = st.pos_dev, .shift = shift, .window = c.loop.window, .tokens = s.tokens, .counts = s.counts };
    if (k.ranks) |*u| if (chosen) { // the first cycle's picks, in their order, where its rows were gathered
        try u.gather(stream, first, lists.picks, lists.picked, rows, w, false);
        lists.picks = u.room.mapped;
    };
    try lists.write(k.ops, stream, rows);
}

/// One launch of the second cycle's key lists: `picks` and `picked` are zero where the first cycle attended every key.
pub const Lists = struct {
    picks: u64, // i32 [rows][w]
    picked: u64, // i32 [rows]
    w: usize,
    pos: u64, // i32: the first row's position
    shift: i64, // the second key set's position 0, in rows from the first's
    window: usize,
    tokens: u64, // i32 [rows][w + window]
    counts: u64, // i32 [rows]

    pub fn write(l: Lists, ops: cuda.Module, stream: cuda.Stream, rows: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ l.picks, l.picked, @as(c_int, @intCast(l.w)), l.pos, @as(c_longlong, l.shift), @as(c_int, @intCast(l.window)), l.tokens, l.counts }) |v| a.add(v);
        try cuda_pdl.launch(try ops.function("tf_glm_loop_tokens"), .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 128 } }, stream, &a);
    }
};

/// A cycle's end: rows lo..hi blended with the rows it started from (tf_glm_loop_gate).
fn gate(f: *const fw.Forward, r: fw.Rank, cycle: usize, lo: usize, hi: usize) !void {
    const d = r.w.config.hidden;
    const g = r.w.loop_gates[cycle];
    if (g == 0) return error.NoLoopGates;
    try gateRows(f.m.ops(), f.stream, r.b.loop.?.input + lo * d * 2, r.b.x + lo * d * 2, g, d, hi - lo);
}

/// `rows` bf16 rows of `x` in place: each blended with its row of `input` by the gate at `g` ([d weights | bias]).
pub fn gateRows(ops: cuda.Module, stream: cuda.Stream, input: u64, x: u64, g: u64, d: usize, rows: usize) !void {
    return gateRowsEps(ops, stream, input, x, g, d, rows, gate_eps);
}

/// gateRows at an epsilon of the caller's (the kernel contract plants a wrong one).
pub fn gateRowsEps(ops: cuda.Module, stream: cuda.Stream, input: u64, x: u64, g: u64, d: usize, rows: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    inline for (.{ input, x, g, g + d * 2, @as(c_int, @intCast(d)), eps }) |v| a.add(v);
    try cuda_pdl.launch(try ops.function("tf_glm_loop_gate"), .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
}

test "GLM-5.4 config: each looped layer finds its indexed layer's picks, seven lists for the release" {
    var c: cfg.Config = .{ .layers = 78, .loop = .{ .prelude = 26, .body = 28, .coda = 24 } };
    for (0..78) |i| if (i > 2 and (i < 6 or (i - 6) % 4 != 0)) c.shared.set(i);
    try std.testing.expectEqual(@as(usize, 0), group(&c, 26));
    try std.testing.expectEqual(@as(usize, 0), group(&c, 29));
    try std.testing.expectEqual(@as(usize, 1), group(&c, 30));
    try std.testing.expectEqual(@as(usize, 6), group(&c, 53));
}

test "GLM-5.4 config: each setting the loop does not carry is refused, weights packed at load too; GLM-5.3 keeps them" {
    const O = struct { mtp: bool = false, drafter: bool = false, settings: @import("cuda_ranks.zig").Settings = .{ .pair = false } };
    const c: cfg.Config = .{ .layers = 78, .loop = .{ .prelude = 26, .body = 28, .coda = 24 } };
    const flash: cfg.Config = .{ .layers = 78 };
    try refused(&c, 78, &O{});
    try refused(&c, 54, &O{});
    try std.testing.expectError(error.LoopCutShort, refused(&c, 55, &O{}));
    try refused(&c, 78, &O{ .mtp = true });
    var each: [11]O = @splat(.{});
    each[0].settings.kv_host = 2;
    each[1].drafter = true;
    each[2].settings.dense_bits = 4;
    each[3].settings.head_bits = 8;
    each[4].settings.pages = true;
    each[5].settings.kv8 = true;
    each[6].settings.solo = true;
    each[7].settings.pair = true;
    each[8].settings.graphs = true;
    each[9].settings.kv_host = 1;
    each[10].settings.kv_split = true;
    for (&each) |*o| {
        try std.testing.expectError(error.LoopSetting, refused(&c, 78, o));
        try refused(&flash, 78, o);
    }
}

test "GLM-5.4 config: a kept state's second keys are the 127 rows before it, and a restore finds them at the front" {
    const row = 1152;
    var k: Keys = .{ .buf = .{ .ptr = 0x7000000, .len = 28 * Keys.stride(row), .d = undefined }, .row = row };
    k.base = 1000;
    k.end = 3000;
    try std.testing.expect(k.holds(3000) and k.holds(1127) and !k.holds(1126) and !k.holds(3001));
    const lc = 0x500100;
    try std.testing.expectEqual(try k.at(3, lc) + (3000 - 127 - 1000) * row, try k.keptAt(3, lc, 3000));
    k.hold(3000);
    try std.testing.expectEqual(try k.at(3, lc), try k.keptAt(3, lc, 3000));
    try std.testing.expect(k.holds(3000) and k.base == 2873 and k.end == 3000);
    k.hold(60); // a short prompt keeps every row it has
    try std.testing.expect(Keys.kept(60) == 60 and k.base == 0 and k.holds(60) and k.holds(0));
}

test "GLM-5.4 config: a rebase reads only rows past those it writes, and a pass too wide for that is refused" {
    const most = key_rows - 2 * keep_rows;
    for ([_]usize{ 1, fw.prefill_rows, most, key_rows - keep_rows }) |rows| {
        var k: Keys = .{ .buf = .{ .ptr = 0, .len = 0, .d = undefined }, .row = 1152, .base = 1000, .end = 1000 + key_rows };
        k.ready(undefined, &.{}, k.end - rows + 1, rows) catch |err| { // the first position that needs one
            try std.testing.expect(rows > most and err == error.BadWindow);
            continue;
        };
        try std.testing.expect(k.base >= 1000 + keep_rows);
    }
}

test "GLM-5.4 config: a second key set lies whole rows from its first cache, either side, and inside its own bytes" {
    const row = 1152;
    const k: Keys = .{ .buf = .{ .ptr = 0x7000000, .len = 28 * Keys.stride(row), .d = undefined }, .row = row };
    for ([_]u64{ 0x100, 0x500100, 0x6ffff00, 0x8000000, 0x9000100 }) |lc| for (0..28) |i| {
        const p = try k.at(i, lc);
        try std.testing.expectEqual(@as(i64, 0), @rem(try Keys.apart(p, lc), row));
        try std.testing.expect(p >= k.buf.ptr + i * Keys.stride(row) and p + key_rows * row <= k.buf.ptr + (i + 1) * Keys.stride(row));
    };
    try std.testing.expectError(error.LoopKeysTooFar, k.at(0, 0x4000_0000_0000));
}
