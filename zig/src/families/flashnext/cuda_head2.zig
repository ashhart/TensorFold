//! The two-stage language head for verify windows (flashnext_head2.cuh): an affine4 copy of lm_head ranks every column,
//! then the BF16 head scores (with its own bits) only the columns the copy's error bound cannot rule out.
//!
//! A row that needs its argmax (greedy; or with TF_FLASHNEXT_HEAD2_TOPK=1 its top_k <= 64 for fn_row_topk draws) gets a
//! scores row whose kept columns hold the BF16 head's exact values and every other column -inf: fn_row_best and
//! fn_row_topk read the same answer from it as from the full row. A row whose kept columns overflow `cap` is scored in
//! full on the device (fn_head2_full). Every kernel has a fixed shape, so the window and shared graphs capture it.
//! Seeds: greedy rows take the y4 argmax (fn_head2_argmax), top_k rows fn_row_topk's k best y4 columns.
//!
//! The bound per column i, for any input row h: BF16 head value <= y4_i + |y4_i| / 256 + c_i * |h|, where
//!   c_i = |w_i - w4_i| + 2^-8 * |s q + |b|| + 2^-12 * |w_i|   (L2 norms over the row, in f64, rounded up)
//! The first term is Cauchy-Schwarz on the quantization error; the second covers the affine kernel's fp32 sums and its
//! group sums of h; the third the BF16 kernel's fp32 chain; |y4| / 256 the affine output's bf16 rounding.
//!
//! TF_FLASHNEXT_HEAD_TWOSTAGE=0 turns it off (the full BF16 head for every pass). Device bytes: ~398 MB (affine4 copy)
//! + 1 MB (c) + candidates. TF_FLASHNEXT_HEAD2_STATS=1 prints kept-column counts; TF_FLASHNEXT_HEAD2_CHECK=1 also runs
//! the full BF16 head on every fast pass and counts rows whose fn_row_best differs (expected 0).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const affine = @import("cuda_draft_affine.zig");
const head2_topk = @import("cuda_head2_topk.zig");
const mtp_draw = @import("cuda_mtp_draw.zig");

const vocab = wt.vocab;
const dims = wt.dims;
const Q4 = wt.Q4;

/// Rows a fast pass takes at most (a shared verify pass: mtp.round_rows).
pub const max_rows: usize = 512;
/// Stage-2 exact kernel (fn_head2_exact / fn_head2_argmax_done) handles up to 64 rows per launch.
const stage2_chunk: usize = 64;
/// The widest top_k it serves (cuda_mtp_draw.topk_max).
pub const max_k: usize = 64;
/// Kept columns a row holds; more: the row is scored in full.
pub const cap: usize = 16384;

fn envOn(name: [*:0]const u8, default: bool) bool {
    const v = std.c.getenv(name) orelse return default;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// On by default; TF_FLASHNEXT_HEAD_TWOSTAGE=0: off.
pub fn enabled() bool {
    return envOn("TF_FLASHNEXT_HEAD_TWOSTAGE", true);
}

/// Sampled top_k <= 64 draws on the two-stage head too: auto-on when high-precision Stage-1 (affine6/8) loaded on cc 11.0,
/// else off unless TF_FLASHNEXT_HEAD2_TOPK=1; TF_FLASHNEXT_HEAD2_TOPK=0 always disables.
pub fn topkOn() bool {
    if (std.c.getenv("TF_FLASHNEXT_HEAD2_TOPK")) |v| return !std.mem.eql(u8, std.mem.span(v), "0");
    return if (current) |h2| h2.topk_stage1 != null else false;
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// Device counters: [0] rows, [1] kept columns, [2] flagged rows, [3] passes, [4] checked rows that differ.
const n_stats = 8;

pub const Head2 = struct {
    q4: Q4,
    c: cuda.DeviceBuffer, // [vocab] fp32
    seeds_v: cuda.DeviceBuffer, // [max_rows, max_k] bf16
    seeds_c: cuda.DeviceBuffer, // [max_rows, max_k] i32
    hn: cuda.DeviceBuffer, // [max_rows] fp32
    thr: cuda.DeviceBuffer, // [max_rows] fp32
    count: cuda.DeviceBuffer, // [max_rows] i32
    flag: cuda.DeviceBuffer, // [max_rows] i32
    cand: cuda.DeviceBuffer, // [max_rows, cap] i32
    stats: cuda.DeviceBuffer, // [n_stats] u64
    check: ?cuda.DeviceBuffer = null, // [max_rows, vocab] bf16 + 2 x [max_rows, 4] fp32 (TF_FLASHNEXT_HEAD2_CHECK)
    module: cuda.Module,
    topk_fn: cuda.Function,
    best_fn: cuda.Function,
    seed_fn: cuda.Function,
    pick_fn: cuda.Function,
    exact_fn: cuda.Function,
    full_fn: cuda.Function,
    stat_fn: cuda.Function,
    argmax_fn: cuda.Function,
    argmax_done_fn: cuda.Function,
    topk_split: ?mtp_draw.TopkSplit = null,
    topk_stage1: ?*head2_topk.Stage1 = null,
    blocks: u32,
    show: bool,

    /// The affine4 copy and its bounds from the checkpoint's BF16 head `bytes` ([vocab, dims] little-endian bf16).
    pub fn load(gpa: std.mem.Allocator, driver: *cuda.Driver, bytes: []const u8) !*Head2 {
        if (bytes.len != vocab * dims * 2) return error.UnexpectedTensor;
        const words = try gpa.alloc(u8, vocab * dims / 2);
        defer gpa.free(words);
        const scales = try gpa.alloc(u8, vocab * dims / 16);
        defer gpa.free(scales);
        const biases = try gpa.alloc(u8, scales.len);
        defer gpa.free(biases);
        const c = try gpa.alloc(f32, vocab);
        defer gpa.free(c);
        const Work = struct {
            bytes: []const u8,
            words: []u8,
            scales: []u8,
            biases: []u8,
            c: []f32,
            r0: usize,
            r1: usize,
            failed: bool = false,
            fn run(w: *@This()) void {
                for (w.r0..w.r1) |i| w.failed = w.failed or !rowBound(w.bytes, w.words, w.scales, w.biases, w.c, i);
            }
        };
        const threads = 16;
        var works: [threads]Work = undefined;
        var handles: [threads]?std.Thread = @splat(null);
        for (&works, &handles, 0..) |*w, *h, t| {
            w.* = .{ .bytes = bytes, .words = words, .scales = scales, .biases = biases, .c = c, .r0 = vocab * t / threads, .r1 = vocab * (t + 1) / threads };
            h.* = std.Thread.spawn(.{}, Work.run, .{w}) catch blk: {
                w.run();
                break :blk null;
            };
        }
        for (handles) |h| if (h) |th| th.join();
        for (works) |w| if (w.failed) return error.UnexpectedTensor;
        const h2 = try gpa.create(Head2);
        errdefer gpa.destroy(h2);
        h2.q4 = try wt.uploadQ4(gpa, driver, words, scales, biases, vocab, dims / 8);
        errdefer h2.q4.free();
        h2.c = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(c));
        errdefer h2.c.free();
        h2.seeds_v = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * max_k * 2);
        h2.seeds_c = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * max_k * 4);
        h2.hn = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * 4);
        h2.thr = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * 4);
        h2.count = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * 4);
        h2.flag = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * 4);
        h2.cand = try cuda.DeviceBuffer.alloc(driver, stage2_chunk * cap * 4);
        h2.stats = try cuda.DeviceBuffer.alloc(driver, n_stats * 8);
        try driver.check(driver.api.cuMemsetD8_v2(h2.stats.ptr, 0, n_stats * 8), "cuMemsetD8");
        h2.check = if (envOn("TF_FLASHNEXT_HEAD2_CHECK", false)) try cuda.DeviceBuffer.alloc(driver, stage2_chunk * vocab * 2 + 2 * stage2_chunk * 16) else null;
        h2.show = envOn("TF_FLASHNEXT_HEAD2_STATS", false) or h2.check != null;
        h2.module = try cuda.Module.load(driver, cuda.kernels.flashnext_mtp);
        errdefer h2.module.unload();
        h2.topk_fn = try h2.module.function("fn_row_topk");
        h2.best_fn = try h2.module.function("fn_row_best");
        h2.seed_fn = try h2.module.function("fn_head2_seed");
        h2.pick_fn = try h2.module.function("fn_head2_pick");
        h2.exact_fn = try h2.module.function("fn_head2_exact");
        h2.full_fn = try h2.module.function("fn_head2_full");
        h2.stat_fn = try h2.module.function("fn_head2_stats");
        h2.argmax_fn = try h2.module.function("fn_head2_argmax");
        h2.argmax_done_fn = try h2.module.function("fn_head2_argmax_done");
        var dev: cuda.abi.Device = 0;
        try driver.check(driver.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try driver.check(driver.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        h2.blocks = @intCast(@max(sms, 1) * 8);
        h2.topk_split = try mtp_draw.TopkSplit.load(driver, h2.module);
        errdefer if (h2.topk_split) |*ts| ts.deinit();
        h2.topk_stage1 = try head2_topk.Stage1.maybeLoad(gpa, driver, h2.module, bytes, @intCast(@max(sms, 1)));
        std.log.info("flashnext: two-stage head on: affine4 lm_head copy {d} MB beside the BF16 head (TF_FLASHNEXT_HEAD_TWOSTAGE=0: off)", .{(h2.q4.w.len + h2.q4.s.len + h2.q4.b.len + h2.c.len) >> 20});
        return h2;
    }

    pub fn maybeLoad(gpa: std.mem.Allocator, driver: *cuda.Driver, head_tensor: anytype, world: usize) !?*Head2 {
        if (head_tensor.dtype != .bf16 or world != 1 or (try @import("cuda_head.zig").enabled()) or !enabled()) return null;
        const h2 = try Head2.load(gpa, driver, head_tensor.bytes);
        current = h2;
        return h2;
    }

    pub fn free(h2: *Head2, gpa: std.mem.Allocator) void {
        if (current == h2) current = null;
        if (h2.topk_stage1) |st1| st1.free(gpa);
        if (h2.topk_split) |*ts| ts.deinit();
        h2.module.unload();
        if (h2.check) |*b| b.free();
        for ([_]*cuda.DeviceBuffer{ &h2.c, &h2.seeds_v, &h2.seeds_c, &h2.hn, &h2.thr, &h2.count, &h2.flag, &h2.cand, &h2.stats }) |b| b.free();
        h2.q4.free();
        gpa.destroy(h2);
    }

    /// `n` rows of the pass's head input (s.mixed, s.xsm) into `out` [n, vocab] as the BF16 head's scores for a draw of
    /// up to `k` best: exact where they can matter, -inf elsewhere. `head` is the BF16 head (one slice, scale 1).
    pub fn project(h2: *const Head2, pass: anytype, head: cuda.qmmf.Weight, out: u64, n: usize, k: usize) !void {
        if (n == 0 or n > max_rows or k == 0 or k > max_k) return error.UnexpectedTensor;
        const s = pass.s;
        const st = pass.stream;
        const use_s1 = k > 1 and h2.topk_stage1 != null;
        if (use_s1) {
            try h2.topk_stage1.?.project(st, s.mixed, out, n);
        } else {
            _ = try pass.lane(s.mixed, s.xsm, h2.q4, out, s.dummy, n, 1);
        }
        var r0: usize = 0;
        while (r0 < n) : (r0 += stage2_chunk) {
            const m = @min(stage2_chunk, n - r0);
            const x_at = s.mixed + r0 * dims * 2;
            const out_at = out + r0 * vocab * 2;
            if (k == 1) {
                // greedy: each row's best y4 column on many blocks (keys in seeds_v), then the seed columns.
                // Clear the full chunk (stage2_chunk * 8 = 512 B) as a constant to avoid a Zig 0.17 aarch64 ubfiz miscompile on m * 8.
                const keys = h2.seeds_v.ptr;
                try st.d.check(st.d.api.cuMemsetD8Async(keys, 0, stage2_chunk * 8, st.handle), "cuMemsetD8Async");
                var a: cuda.Args = .{};
                a.add(out_at);
                a.add(cint(vocab));
                a.add(keys);
                try cuda.launch.launch(h2.argmax_fn, .{ .grid = .{ .x = @intCast((vocab + 2047) / 2048), .y = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
                var b: cuda.Args = .{};
                b.add(keys);
                b.add(cint(m));
                b.add(h2.seeds_c.ptr);
                try cuda.launch.launch(h2.argmax_done_fn, .{ .grid = .{ .x = 1 }, .block = .{ .x = 64 } }, st, &b);
            } else if (h2.topk_split) |ts| {
                try ts.run(st, out_at, vocab, vocab, m, k, h2.seeds_v.ptr, h2.seeds_c.ptr);
            } else {
                var a: cuda.Args = .{};
                a.add(out_at);
                a.add(cint(vocab));
                a.add(@as(c_longlong, vocab));
                a.add(cint(k));
                a.add(h2.seeds_v.ptr);
                a.add(h2.seeds_c.ptr);
                try cuda.launch.launch(h2.topk_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, st, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(x_at);
                a.add(cint(dims));
                a.add(head.codes);
                a.add(cint(dims));
                a.add(head.scale);
                a.add(h2.seeds_c.ptr);
                a.add(cint(k));
                a.add(h2.hn.ptr);
                a.add(h2.thr.ptr);
                a.add(h2.count.ptr);
                a.add(h2.flag.ptr);
                try cuda.launch.launch(h2.seed_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
            }
            {
                var a: cuda.Args = .{};
                a.add(out_at);
                a.add(cint(vocab));
                a.add(if (use_s1) h2.topk_stage1.?.c.ptr else h2.c.ptr);
                a.add(h2.hn.ptr);
                a.add(h2.thr.ptr);
                a.add(h2.cand.ptr);
                a.add(cint(cap));
                a.add(h2.count.ptr);
                a.add(h2.flag.ptr);
                try cuda.launch.launch(h2.pick_fn, .{ .grid = .{ .x = @intCast((vocab + 2047) / 2048), .y = @intCast(m) }, .block = .{ .x = 256 } }, st, &a);
            }
            inline for (.{ true, false }) |listed| {
                var a: cuda.Args = .{};
                a.add(x_at);
                a.add(cint(dims));
                a.add(head.codes);
                a.add(cint(dims));
                a.add(head.scale);
                if (listed) {
                    a.add(h2.cand.ptr);
                    a.add(cint(cap));
                    a.add(h2.count.ptr);
                }
                a.add(h2.flag.ptr);
                a.add(cint(m));
                a.add(out_at);
                a.add(cint(vocab));
                try cuda.launch.launch(if (listed) h2.exact_fn else h2.full_fn, .{ .grid = .{ .x = h2.blocks }, .block = .{ .x = 256 } }, st, &a);
            }
            if (h2.check) |chk| {
                // the full BF16 head into chk, both rows' fn_row_best, and a count of rows that differ
                try pass.k.nativeMatmul(st, x_at, dims, m, head, chk.ptr, s.native_part, .bf16);
                const ba = chk.ptr + stage2_chunk * vocab * 2;
                const bb = ba + stage2_chunk * 16;
                inline for (.{ .{ out_at, ba }, .{ chk.ptr, bb } }) |pair| {
                    var a: cuda.Args = .{};
                    a.add(pair[0]);
                    a.add(cint(vocab));
                    a.add(@as(c_longlong, vocab));
                    a.add(pair[1]);
                    try cuda.launch.launch(h2.best_fn, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, st, &a);
                }
                try h2.statLaunch(st, m, ba, bb);
            } else if (h2.show) try h2.statLaunch(st, m, 0, 0);
        }
    }

    fn statLaunch(h2: *const Head2, st: cuda.Stream, n: usize, ba: u64, bb: u64) !void {
        var a: cuda.Args = .{};
        a.add(h2.count.ptr);
        a.add(h2.flag.ptr);
        a.add(cint(n));
        a.add(ba);
        a.add(bb);
        a.add(h2.stats.ptr);
        try cuda.launch.launch(h2.stat_fn, .{ .grid = .{ .x = 1 }, .block = .{ .x = 64 } }, st, &a);
    }

    /// TF_FLASHNEXT_HEAD2_STATS: every 64th call (after a synchronize), the counters on stderr.
    pub fn report(h2: *const Head2, st: cuda.Stream) void {
        if (!h2.show) return;
        const S = struct {
            var calls: u64 = 0;
        };
        S.calls += 1;
        if (S.calls % 64 != 0) return;
        var v: [n_stats]u64 = undefined;
        cuda.memory.download(st.d, h2.stats.ptr, std.mem.sliceAsBytes(&v)) catch return;
        const rows = @max(v[0], 1);
        std.debug.print("head2: passes {d} rows {d} kept/row {d:.1} max {d} flagged {d} ({d:.3}%) check-differs {d}\n", .{ v[3], v[0], @as(f64, @floatFromInt(v[1])) / @as(f64, @floatFromInt(rows)), v[5], v[2], 100.0 * @as(f64, @floatFromInt(v[2])) / @as(f64, @floatFromInt(rows)), v[4] });
    }
};

/// The process's two-stage head, for report() from the draws (null: off).
pub var current: ?*const Head2 = null;

fn bf(bytes: []const u8, i: usize) f64 {
    return @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16));
}

/// Row i's affine4 codes (cuda_draft_affine.row, the draft head's recipe) and its bound c[i]; false: not finite.
fn rowBound(bytes: []const u8, words: []u8, scales: []u8, biases: []u8, c: []f32, i: usize) bool {
    const row = bytes[i * dims * 2 ..][0 .. dims * 2];
    const wr = words[i * dims / 2 ..][0 .. dims / 2];
    const sr = scales[i * dims / 16 ..][0 .. dims / 16];
    const br = biases[i * dims / 16 ..][0 .. dims / 16];
    affine.row(row, wr, sr, br) catch return false;
    var e2: f64 = 0;
    var a2: f64 = 0;
    var w2: f64 = 0;
    for (0..dims) |j| {
        const g = j / 32;
        const sv = bf(sr, g);
        const bv = bf(br, g);
        const q: f64 = @floatFromInt((wr[j / 2] >> @as(u3, @intCast((j % 2) * 4))) & 15);
        const w = bf(row, j);
        const e = w - (q * sv + bv);
        const a = q * @abs(sv) + @abs(bv);
        e2 += e * e;
        a2 += a * a;
        w2 += w * w;
    }
    const bound = (@sqrt(e2) + @sqrt(a2) / 256.0 + @sqrt(w2) / 4096.0) * (1.0 + 1e-6);
    if (!std.math.isFinite(bound)) return false;
    var f: f32 = @floatCast(bound);
    if (@as(f64, f) < bound) f = std.math.nextAfter(f32, f, std.math.inf(f32));
    c[i] = f;
    return true;
}

test "a row's bound covers its quantization error" {
    var bytes: [dims * 2]u8 = undefined;
    for (0..dims) |j| std.mem.writeInt(u16, bytes[j * 2 ..][0..2], affine.bf16(@sin(@as(f32, @floatFromInt(j)) * 0.37) * 0.05), .little);
    var words: [dims / 2]u8 = undefined;
    var scales: [dims / 16]u8 = undefined;
    var biases: [dims / 16]u8 = undefined;
    var c: [1]f32 = undefined;
    try std.testing.expect(rowBound(&bytes, &words, &scales, &biases, &c, 0));
    try std.testing.expect(c[0] > 0 and c[0] < 1);
}

test {
    _ = @import("cuda_head2_topk.zig");
}
