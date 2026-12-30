//! Helpers for Muse Glimmer HIP exact parity tests: FP32 logit/argmax tallies, live KV downloads/hashes, and 128K runs.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const family = @import("muse_glimmer");
const platform = @import("sys");
const c = family.config;
const Engine = family.engine.Engine;

/// Tight PyTorch reference ceilings (intra-HIP path comparisons always use `checkExactBits()`).
pub const max_ref_mean_kl: f64 = 1e-3;
pub const max_ref_kl: f64 = 1e-2;
pub const max_ref_mean_abs: f64 = 0.05;
pub const max_ref_top1_abs: f32 = 0.5;
pub const max_ref_sub_ulp_ties: usize = 1;

/// One BF16 unit-in-the-last-place at finite `x` (2^(exp - 7) for normal numbers).
pub fn bf16Ulp(x: f32) f32 {
    const ax = @abs(x);
    if (!std.math.isFinite(ax)) return 0;
    const exp: u32 = (@as(u32, @bitCast(ax)) >> 23) & 0xff;
    if (exp <= 7) return @bitCast(@as(u32, 0x0001_0000));
    return @bitCast((exp - 7) << 23);
}

pub const rollover_len: usize = c.sliding_window + 320;
pub const context_128k: usize = 131072;
pub const decode_128k_steps: u32 = 64;
pub const prompt_batch_rows: usize = 32;
pub const short_prefix_len: usize = 192;
pub const short_tail_len: usize = 128;
pub const short_verify_sizes = [_]usize{ 8, 8, 8, 8, 8, 8, 8, 4, 8, 8, 4, 8, 8, 8, 8, 8, 8 };
pub const sentinel_decode: u8 = 0x5A;
pub const sentinel_verify: u8 = 0xA5;
pub const sentinel_prompt: u8 = 0x3C;

pub const KvHash = struct { digest: [32]u8, bytes: u64 };

/// Exact FP32 argmax matching torch.argmax / tf_mg_argmax_f32: first NaN wins, else largest value with lowest index.
pub fn argmaxF32(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| {
        if (std.math.isNan(row[best])) break;
        if (std.math.isNan(v) or v > row[best]) best = i;
    }
    return @intCast(best);
}

pub const Tally = struct {
    rows: usize = 0,
    elems: usize = 0,
    kl_sum: f64 = 0,
    kl_max: f64 = 0,
    flips: usize = 0,
    sub_ulp_ties: usize = 0,
    gpu_flips: usize = 0,
    nonfinite: usize = 0,
    abs_sum: f64 = 0,
    top1_max_abs: f32 = 0,
    max_abs: f32 = 0,
    bit_diffs: usize = 0,

    pub fn row(t: *Tally, ref: []const f32, got: []const f32, gpu_pick: ?u32, at: usize) void {
        var rm: f32 = -std.math.inf(f32);
        var gm: f32 = -std.math.inf(f32);
        var bad = false;
        for (ref, got) |r, g| {
            if (@as(u32, @bitCast(r)) != @as(u32, @bitCast(g))) t.bit_diffs += 1;
            if (!std.math.isFinite(r) or !std.math.isFinite(g)) {
                bad = true;
                continue;
            }
            const d = @abs(r - g);
            t.abs_sum += @as(f64, d);
            t.max_abs = @max(t.max_abs, d);
            if (r > rm) rm = r;
            if (g > gm) gm = g;
        }
        const rtop = argmaxF32(ref);
        const gtop = argmaxF32(got);
        t.rows += 1;
        t.elems += ref.len;
        if (bad) {
            t.nonfinite += 1;
            return;
        }
        t.top1_max_abs = @max(t.top1_max_abs, @abs(ref[rtop] - got[rtop]));
        var rs: f64 = 0;
        var gs: f64 = 0;
        for (ref, got) |r, g| {
            rs += @exp(@as(f64, r - rm));
            gs += @exp(@as(f64, g - gm));
        }
        const rl = @log(rs);
        const gl = @log(gs);
        var kl: f64 = 0;
        for (ref, got) |r, g| {
            const lp = @as(f64, r - rm) - rl;
            const lq = @as(f64, g - gm) - gl;
            kl += @exp(lp) * (lp - lq);
        }
        t.kl_sum += kl;
        t.kl_max = @max(t.kl_max, kl);
        if (rtop != gtop) {
            const ref_margin = ref[rtop] - ref[gtop];
            const ulp = bf16Ulp(ref[rtop]);
            if (ref_margin < ulp and kl < max_ref_mean_kl) {
                std.debug.print("  row {d} (sub-BF16-ULP tie, margin {e:.3} < ulp {e:.3}): ref top {d} ({d:.6}) over {d}; hip top {d} ({d:.6}) over {d} by {e:.3}; KL {e:.3}\n", .{ at, ref_margin, ulp, rtop, ref[rtop], gtop, gtop, got[gtop], rtop, got[gtop] - got[rtop], kl });
                t.sub_ulp_ties += 1;
            } else {
                std.debug.print("  row {d}: ref top {d} ({d:.6}) over {d} by {e:.3}; hip top {d} ({d:.6}) over {d} by {e:.3}; KL {e:.3}\n", .{ at, rtop, ref[rtop], gtop, ref_margin, gtop, got[gtop], rtop, got[gtop] - got[rtop], kl });
                t.flips += 1;
            }
        }
        if (gpu_pick) |pick| if (pick != gtop) {
            std.debug.print("  row {d}: GPU argmax pick {d} != host FP32 argmax {d} (ref top {d})\n", .{ at, pick, gtop, rtop });
            t.gpu_flips += 1;
        };
    }

    pub fn meanKl(t: Tally) f64 {
        const denom: f64 = @floatFromInt(@max(t.rows, 1));
        return t.kl_sum / denom;
    }

    pub fn meanAbs(t: Tally) f64 {
        const denom: f64 = @floatFromInt(@max(t.elems, 1));
        return t.abs_sum / denom;
    }

    pub fn report(t: Tally, name: []const u8) void {
        std.debug.print("{s}: rows {d} mean KL {e:.3} max KL {e:.3} flips {d} sub_ulp_ties {d} gpu_flips {d} nonfinite {d} mean |diff| {e:.3} top1 |diff| {e:.3} max |diff| {e:.3} bit_diffs {d}\n", .{ name, t.rows, t.meanKl(), t.kl_max, t.flips, t.sub_ulp_ties, t.gpu_flips, t.nonfinite, t.meanAbs(), t.top1_max_abs, t.max_abs, t.bit_diffs });
    }

    pub fn checkRef(t: Tally) !void {
        try std.testing.expect(t.rows > 0);
        try std.testing.expectEqual(@as(usize, 0), t.nonfinite);
        try std.testing.expectEqual(@as(usize, 0), t.flips);
        try std.testing.expect(t.sub_ulp_ties <= max_ref_sub_ulp_ties);
        try std.testing.expectEqual(@as(usize, 0), t.gpu_flips);
        try std.testing.expect(t.meanKl() < max_ref_mean_kl);
        try std.testing.expect(t.kl_max < max_ref_kl);
        try std.testing.expect(t.meanAbs() <= max_ref_mean_abs);
        try std.testing.expect(t.top1_max_abs <= max_ref_top1_abs);
    }

    pub fn checkExactBits(t: Tally) !void {
        try std.testing.expect(t.rows > 0);
        try std.testing.expectEqual(@as(usize, 0), t.nonfinite);
        try std.testing.expectEqual(@as(usize, 0), t.flips);
        try std.testing.expectEqual(@as(usize, 0), t.sub_ulp_ties);
        try std.testing.expectEqual(@as(usize, 0), t.gpu_flips);
        try std.testing.expectEqual(@as(f64, 0.0), t.kl_max);
        try std.testing.expectEqual(@as(f64, 0.0), t.meanAbs());
        try std.testing.expectEqual(@as(f32, 0.0), t.top1_max_abs);
        try std.testing.expectEqual(@as(f32, 0.0), t.max_abs);
        try std.testing.expectEqual(@as(usize, 0), t.bit_diffs);
    }
};

pub fn downloadLogitsAndPicks(e: *Engine, logits: u64, n: usize, got: []f32, picks: []i32) !void {
    try e.stream.synchronize();
    const ldev: hip.DeviceBuffer = .{ .r = e.stream.r, .ptr = @ptrFromInt(logits), .len = n * c.vocab * 4 };
    try ldev.download(0, std.mem.sliceAsBytes(got[0 .. n * c.vocab]));
    const adev: hip.DeviceBuffer = .{ .r = e.stream.r, .ptr = @ptrFromInt(e.drawer.argmaxAt()), .len = n * 4 };
    try adev.download(0, std.mem.sliceAsBytes(picks[0..n]));
}

pub fn compare(a: std.mem.Allocator, e: *Engine, logits: u64, n: usize, ref: []const f32, first: usize, t: *Tally) !void {
    try compareAndKeep(a, e, logits, n, ref, first, t, null);
}

pub fn compareAndKeep(a: std.mem.Allocator, e: *Engine, logits: u64, n: usize, ref: []const f32, first: usize, t: *Tally, keep: ?[]f32) !void {
    const got = try a.alloc(f32, n * c.vocab);
    defer a.free(got);
    const picks = try a.alloc(i32, n);
    defer a.free(picks);
    try downloadLogitsAndPicks(e, logits, n, got, picks);
    if (keep) |dst| @memcpy(dst[0 .. n * c.vocab], got);
    for (0..n) |i| t.row(ref[(first + i) * c.vocab ..][0..c.vocab], got[i * c.vocab ..][0..c.vocab], @intCast(picks[i]), first + i);
}

/// Downloads every live BF16 KV page of `slot` at `at` across all layers and planes in canonical order.
pub fn downloadLiveKvBytes(a: std.mem.Allocator, k: *const family.kv.Kv, slot: usize, at: usize) ![]u8 {
    const total: usize = @intCast(family.snap.bytes(at, 0));
    const out = try a.alloc(u8, total);
    errdefer a.free(out);
    var off: usize = 0;
    for (0..c.layers) |li| {
        const kind = family.kv.kindOf(li);
        const row = k.pages(kind, slot);
        const sp = family.snap.span(kind, at);
        const count: u64 = k.plan.count(kind);
        for (0..family.kv.planes) |plane| {
            const pbase = @as(u64, plane) * count * family.kv.plane_page;
            for (0..sp.n) |i| {
                const q = sp.first + i;
                const pg = row[if (kind == .ring) q % row.len else q];
                try k.pools[li].download(pbase + @as(u64, pg) * family.kv.plane_page, out[off..][0..family.kv.plane_page]);
                off += family.kv.plane_page;
            }
        }
    }
    try std.testing.expectEqual(total, off);
    return out;
}

/// Streams every live BF16 KV page of `slot` at `at` into SHA-256 (bounded host RAM for full 128K checks).
pub fn hashLiveKvBytes(a: std.mem.Allocator, k: *const family.kv.Kv, slot: usize, at: usize) !KvHash {
    const page_buf = try a.alloc(u8, family.kv.plane_page);
    defer a.free(page_buf);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var total: u64 = 0;
    for (0..c.layers) |li| {
        const kind = family.kv.kindOf(li);
        const row = k.pages(kind, slot);
        const sp = family.snap.span(kind, at);
        const count: u64 = k.plan.count(kind);
        for (0..family.kv.planes) |plane| {
            const pbase = @as(u64, plane) * count * family.kv.plane_page;
            for (0..sp.n) |i| {
                const q = sp.first + i;
                const pg = row[if (kind == .ring) q % row.len else q];
                try k.pools[li].download(pbase + @as(u64, pg) * family.kv.plane_page, page_buf);
                hasher.update(page_buf);
                total += family.kv.plane_page;
            }
        }
    }
    try std.testing.expectEqual(family.snap.bytes(at, 0), total);
    return .{ .digest = hasher.finalResult(), .bytes = total };
}

/// Loads optional seed token IDs from `TF_MG_IDS` when configured in the environment.
pub fn loadOptionalSeedIds(a: std.mem.Allocator) !?[]u32 {
    const ids_path = platform.getenv("TF_MG_IDS") orelse return null;
    const ids_bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, ids_path, a, .limited(4 << 20));
    defer a.free(ids_bytes);
    const parsed = try std.json.parseFromSlice([]u32, a, ids_bytes, .{});
    defer parsed.deinit();
    return try a.dupe(u32, parsed.value);
}

/// Overwrites tail KV pages in `[prompt_len, end)` of `slot` (and wide ring on sliding layers) with `sentinel`.
pub fn poisonTailKvPages(a: std.mem.Allocator, k: *const family.kv.Kv, slot: usize, prompt_len: usize, end: usize, sentinel: u8) !void {
    try std.testing.expectEqual(@as(usize, 0), prompt_len % hip.mg_attention.page);
    try std.testing.expectEqual(@as(usize, 0), end % hip.mg_attention.page);
    try std.testing.expect(end > prompt_len);
    const first_tail = prompt_len / hip.mg_attention.page;
    const end_tail = end / hip.mg_attention.page;
    const pre_ring = family.snap.span(.ring, prompt_len);
    const ring_row = k.pages(.ring, slot);
    const wide_row = k.owned[k.plan.wideAt()..][0..k.plan.wide];
    for (first_tail..end_tail) |q| {
        const pg = ring_row[q % ring_row.len];
        for (0..pre_ring.n) |i| try std.testing.expect(pg != ring_row[(pre_ring.first + i) % ring_row.len]);
    }
    const poison = try a.alloc(u8, family.kv.plane_page);
    defer a.free(poison);
    @memset(poison, sentinel);
    for (0..c.layers) |li| {
        const kind = family.kv.kindOf(li);
        const row = k.pages(kind, slot);
        if (kind == .full) try std.testing.expect(end_tail <= row.len);
        const count: u64 = k.plan.count(kind);
        for (0..family.kv.planes) |plane| {
            const pbase = @as(u64, plane) * count * family.kv.plane_page;
            for (first_tail..end_tail) |q| {
                const pg = row[if (kind == .ring) q % row.len else q];
                try k.pools[li].upload(pbase + @as(u64, pg) * family.kv.plane_page, poison);
                if (kind == .ring and wide_row.len > 0) {
                    const wpg = wide_row[q % wide_row.len];
                    try k.pools[li].upload(pbase + @as(u64, wpg) * family.kv.plane_page, poison);
                }
            }
        }
    }
}

/// Flushes wide-ring state, saves `slot`'s KV snapshot at `prompt_len`, and synchronizes `e.stream`.
pub fn savePreTail(a: std.mem.Allocator, e: *Engine, slot: usize, prompt_len: usize, retained: *family.snap.Retained) !*family.snap.Saved {
    const stage = e.scratch.h;
    const stage_bytes: usize = @intCast(e.scratch.logits - e.scratch.h);
    try e.kv.flushWide(e.stream);
    const saved = try family.snap.saveStaged(a, &e.driver, &e.ops, stage, stage_bytes, e.stream, &e.kv, slot, .{}, @intCast(prompt_len), retained);
    errdefer family.snap.drop(a, e.stream, retained, saved);
    try e.stream.synchronize();
    return saved;
}

/// Restores `pre_tail` into `slot`, drops wide-ring ownership, syncs, poisons tail pages, and hashes live KV.
pub fn restoreAndPoisonTail(a: std.mem.Allocator, e: *Engine, slot: usize, pre_tail: *family.snap.Saved, prompt_len: usize, end: usize, sentinel: u8) !KvHash {
    const stage = e.scratch.h;
    const stage_bytes: usize = @intCast(e.scratch.logits - e.scratch.h);
    try e.stream.synchronize();
    try family.snap.restoreStaged(&e.ops, stage, stage_bytes, e.stream, &e.kv, slot, .{}, pre_tail);
    e.kv.wide_slot = null;
    e.kv.wide_dirty = false;
    try e.stream.synchronize();
    try poisonTailKvPages(a, &e.kv, slot, prompt_len, end, sentinel);
    return hashLiveKvBytes(a, &e.kv, slot, end);
}

/// Parameters for the three-arm tail parity protocol (decode, verify, explicit 32-row prompt) with tail poisoning.
pub const TailParitySpec = struct {
    prompt_len: usize,
    tail_tokens: []const u32,
    verify_sizes: []const usize,
    require_8w: bool = false,
    check_next_token: bool = false,
    label: []const u8,
};

/// Runs decode, poisoned verify, and poisoned 32-row prompt over `[prompt_len, end)` checking exact logits and KV.
pub fn runTailParityArms(a: std.mem.Allocator, e: *Engine, spec: TailParitySpec) !void {
    const end = spec.prompt_len + spec.tail_tokens.len;
    var retained: family.snap.Retained = .{};
    defer _ = retained.drain(a, e.stream);
    const pre_tail = try savePreTail(a, e, 0, spec.prompt_len, &retained);
    var dropped = false;
    defer if (!dropped) family.snap.drop(a, e.stream, &retained, pre_tail);

    try poisonTailKvPages(a, &e.kv, 0, spec.prompt_len, end, sentinel_decode);
    const decode_ref = try a.alloc(f32, spec.tail_tokens.len * c.vocab);
    defer a.free(decode_ref);
    var one_pick: [1]i32 = undefined;
    for (0..spec.tail_tokens.len) |i| {
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = spec.tail_tokens[i..][0..1], .p0 = spec.prompt_len + i }};
        const logits = (try e.forwardWithArgmax(&seg, false, 1, true)).?;
        const row = decode_ref[i * c.vocab ..][0..c.vocab];
        try downloadLogitsAndPicks(e, logits, 1, row, &one_pick);
        const pick_u: u32 = @intCast(one_pick[0]);
        try std.testing.expectEqual(argmaxF32(row), pick_u);
        if (spec.check_next_token and i + 1 < spec.tail_tokens.len) try std.testing.expectEqual(spec.tail_tokens[i + 1], pick_u);
    }
    try e.stream.synchronize();
    const kv_plain = try hashLiveKvBytes(a, &e.kv, 0, end);

    const kv_poison_verify = try restoreAndPoisonTail(a, e, 0, pre_tail, spec.prompt_len, end, sentinel_verify);
    try std.testing.expect(!std.mem.eql(u8, &kv_plain.digest, &kv_poison_verify.digest));
    var verify_tally: Tally = .{};
    var off: usize = 0;
    var saw_s1 = false;
    var saw_s2 = false;
    for (spec.verify_sizes) |n| {
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = spec.tail_tokens[off..][0..n], .p0 = spec.prompt_len + off }};
        const logits = (try e.forwardWithArgmax(&seg, false, n, true)).?;
        if (spec.require_8w) {
            const smax = @max(e.round.supers[0], e.round.supers[1]);
            try std.testing.expect(e.round.verify and e.round.max_group <= 8 and smax <= 2);
            if (smax == 1) saw_s1 = true;
            if (smax == 2) saw_s2 = true;
        }
        try compare(a, e, logits, n, decode_ref, off, &verify_tally);
        off += n;
    }
    try std.testing.expectEqual(spec.tail_tokens.len, off);
    if (spec.require_8w) try std.testing.expect(saw_s1 and saw_s2);
    try e.stream.synchronize();
    const kv_verify = try hashLiveKvBytes(a, &e.kv, 0, end);
    verify_tally.report(spec.label);

    const kv_poison_prompt = try restoreAndPoisonTail(a, e, 0, pre_tail, spec.prompt_len, end, sentinel_prompt);
    try std.testing.expect(!std.mem.eql(u8, &kv_plain.digest, &kv_poison_prompt.digest));
    try std.testing.expect(!std.mem.eql(u8, &kv_poison_verify.digest, &kv_poison_prompt.digest));
    var prompt_tally: Tally = .{};
    off = 0;
    while (off < spec.tail_tokens.len) : (off += prompt_batch_rows) {
        const n = @min(prompt_batch_rows, spec.tail_tokens.len - off);
        try std.testing.expectEqual(prompt_batch_rows, n);
        const seg = [_]family.engine.Segment{.{ .slot = 0, .tokens = spec.tail_tokens[off..][0..n], .p0 = spec.prompt_len + off }};
        const logits = (try e.forwardWithArgmax(&seg, true, n, true)).?;
        try compare(a, e, logits, n, decode_ref, off, &prompt_tally);
    }
    try e.kv.flushWide(e.stream);
    try e.stream.synchronize();
    const kv_prompt = try hashLiveKvBytes(a, &e.kv, 0, end);
    prompt_tally.report(spec.label);
    std.debug.print("{s} live KV bytes verified at pos {d}: {d} bytes\n", .{ spec.label, end, kv_plain.bytes });

    try verify_tally.checkExactBits();
    try prompt_tally.checkExactBits();
    try std.testing.expectEqualSlices(u8, &kv_plain.digest, &kv_verify.digest);
    try std.testing.expectEqualSlices(u8, &kv_plain.digest, &kv_prompt.digest);

    family.snap.drop(a, e.stream, &retained, pre_tail);
    dropped = true;
    try std.testing.expect(retained.drain(a, e.stream));
    try std.testing.expectEqual(@as(usize, 0), retained.count);
}

/// In-memory HIP runtime for CPU host tests of KV snapshot save/restore, tail poisoning, and live KV hashing.
pub fn mockHipRuntime() hip.Runtime {
    const Mock = struct {
        fn malloc(out: *hip.abi.DevicePtr, n: usize) callconv(.c) hip.abi.Result {
            out.* = std.c.malloc(@max(n, 1)) orelse return 1;
            return 0;
        }
        fn free(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            std.c.free(ptr);
            return 0;
        }
        fn hostMalloc(out: *hip.abi.DevicePtr, n: usize, _: c_uint) callconv(.c) hip.abi.Result {
            return malloc(out, n);
        }
        fn h2d(dst: hip.abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) hip.abi.Result {
            const out: [*]u8 = @ptrCast(dst orelse return 1);
            @memcpy(out[0..n], src[0..n]);
            return 0;
        }
        fn d2h(dst: [*]u8, src: hip.abi.DevicePtr, n: usize) callconv(.c) hip.abi.Result {
            const in: [*]const u8 = @ptrCast(src orelse return 1);
            @memcpy(dst[0..n], in[0..n]);
            return 0;
        }
        fn h2dAsync(dst: hip.abi.DevicePtr, src: [*]const u8, n: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
            return h2d(dst, src, n);
        }
        fn d2hAsync(dst: [*]u8, src: hip.abi.DevicePtr, n: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
            return d2h(dst, src, n);
        }
        fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
            return 0;
        }
    };
    var r: hip.Runtime = undefined;
    r.api.hipMalloc = Mock.malloc;
    r.api.hipFree = Mock.free;
    r.api.hipHostMalloc = Mock.hostMalloc;
    r.api.hipHostFree = Mock.free;
    r.api.hipMemcpyHtoD = Mock.h2d;
    r.api.hipMemcpyDtoH = Mock.d2h;
    r.api.hipMemcpyHtoDAsync = Mock.h2dAsync;
    r.api.hipMemcpyDtoHAsync = Mock.d2hAsync;
    r.api.hipStreamSynchronize = Mock.sync;
    return r;
}

/// Fills KV pages `[first_page, end_page)` with deterministic per-(layer, plane, page) bytes, optionally skipping one.
pub fn writeKvPagesPattern(a: std.mem.Allocator, k: *const family.kv.Kv, slot: usize, first_page: usize, end_page: usize, seed: u8, skip_layer: ?usize, skip_plane: ?usize) !void {
    const page_buf = try a.alloc(u8, family.kv.plane_page);
    defer a.free(page_buf);
    for (0..c.layers) |li| {
        const kind = family.kv.kindOf(li);
        const row = k.pages(kind, slot);
        const count: u64 = k.plan.count(kind);
        for (0..family.kv.planes) |plane| {
            if (skip_layer == li and (skip_plane == null or skip_plane == plane)) continue;
            const pbase = @as(u64, plane) * count * family.kv.plane_page;
            for (first_page..end_page) |q| {
                const pg = row[if (kind == .ring) q % row.len else q];
                const tag: u8 = @truncate(seed +% @as(u8, @truncate(li * 7 + plane * 13 + q * 31)));
                @memset(page_buf, tag);
                try k.pools[li].upload(pbase + @as(u64, pg) * family.kv.plane_page, page_buf);
            }
        }
    }
}

pub fn buildSequence(a: std.mem.Allocator, len: usize, seed_ids: ?[]const u32) ![]u32 {
    const out = try a.alloc(u32, len);
    if (seed_ids) |src| if (src.len > 0) {
        for (out, 0..) |*dst, i| dst.* = src[i % src.len];
        return out;
    };
    var prng = std.Random.DefaultPrng.init(0x6d67_524f_4c4c);
    const rng = prng.random();
    for (out) |*dst| dst.* = rng.uintLessThan(u32, 100_000) + 16;
    return out;
}

pub const GreedyRun = struct {
    tokens: []u32,
    drafted: u64,
    accepted: u64,

    pub fn acceptanceRate(r: GreedyRun) f64 {
        if (r.drafted == 0) return 0.0;
        return @as(f64, @floatFromInt(r.accepted)) / @as(f64, @floatFromInt(r.drafted));
    }

    pub fn checkDraftAcceptance(r: GreedyRun) !void {
        try std.testing.expect(r.drafted > 0);
        try std.testing.expect(r.accepted > 0);
        try std.testing.expect(r.accepted <= r.drafted);
    }
};

pub fn runGreedy128k(a: std.mem.Allocator, dir: []const u8, drafter_dir: ?[]const u8, prompt: []const u32, max_new: u32) !GreedyRun {
    const dev: hip.Device = .{ .index = 0, .caps = hip.Device.capsOf(0) orelse return error.NoDevice, .policy = .{} };
    var problem: []const u8 = "";
    var loaded = try family.native.open(a, a, std.testing.io, dev, dir, .{
        .window = context_128k,
        .streams = 1,
        .fixed = true,
        .cache_gib = 0,
        .drafter = drafter_dir,
    }, &problem);
    defer loaded.deinit(loaded.ctx);

    var wall: lanes.backend.WallClock = .{ .io = std.testing.io };
    var s = try lanes.Stream.init(a, .{ .id = if (drafter_dir != null) "128k-draft" else "128k-plain", .prompt = prompt, .max_new = max_new });
    defer s.deinit(a);

    var drafted_wrap: ?lanes.drafted.Drafted = null;
    defer if (drafted_wrap) |*d| d.deinit();

    var facts = loaded.facts;
    const be = if (loaded.drafter) |dr| blk: {
        drafted_wrap = try lanes.drafted.Drafted.init(a, loaded.backend, dr);
        facts = drafted_wrap.?.facts(loaded.facts);
        break :blk drafted_wrap.?.backend();
    } else loaded.backend;

    var cfg = try lanes.Config.init(a, facts, loaded.rows, if (loaded.drafter != null) 16 else 0);
    defer cfg.deinit(a);
    var le = lanes.Engine.init(a, &cfg, be, wall.clock());
    defer le.deinit();
    defer le.release(&s);

    try le.addStream(&s);
    while (le.activeCount() > 0) try le.step();
    return .{ .tokens = try a.dupe(u32, s.emitted()), .drafted = s.drafted, .accepted = s.accepted };
}
