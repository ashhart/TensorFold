//! Nanbeige4.3-3B planted faults: each moves teacher-forced top-1 away from the CPU reference, `none` keeps it.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const family = @import("nanbeige43_cuda");
const check = @import("check.zig");

const Fault = enum { none, shared_kv, skipped_norm, positions, grouping };

/// Each row's own position plus one, staged by `forward` for the `positions` fault (int32 a row on the device).
var ahead: u64 = 0;

/// Nanbeige's layer with one fault: pass 2 on pass 1's slots, no pass-end norm, q ahead of its k, KV heads rotated.
fn Planted(comptime f: Fault) type {
    return struct {
        const R = @This();
        const P = *const dense.Pass(R);
        pub const Weights = family.Weights;
        pub const Kernels = family.Kernels;

        /// The KV slot a visit writes and reads: pass 2 on pass 1's under `shared_kv`.
        pub fn cacheSlot(slot: usize, physical: usize) usize {
            return if (f == .shared_kv) slot % physical else slot;
        }

        pub fn embed(p: P) !void {
            try p.k.embed.bf16(p.s, p.m.s.ids, p.w.embed, p.m.s.h, p.rows, p.g.hidden);
        }

        pub fn layer(p: P, slot: usize) !void {
            const x = p.m.s;
            const physical = p.g.layers / 2;
            const at = slot % physical;
            const w = p.w.layers[at];
            const boundary = slot == physical;
            if (boundary and f != .skipped_norm) {
                try p.norm(x.r, p.w.norm);
                try p.carryNormalized();
            }
            try p.norm(if (at == 0 and !(boundary and f == .skipped_norm)) null else x.r, w.ln1);
            try p.projectF32(w.qkv, x.x, x.acc);
            const g = p.g;
            const rope = p.own.rope;
            try dense.rope.qkv128(rope, p.s, x.acc, null, p.m.inv, x.pos, x.q, x.kv, p.rows, g.heads, g.kv_heads);
            // q one position ahead of the k it attends to (a shift of both would cancel in RoPE); k and v go to scratch
            if (f == .positions)
                try dense.rope.qkv128(rope, p.s, x.acc, null, p.m.inv, ahead, x.q, x.wide, p.rows, g.heads, g.kv_heads);
            var kv = x.kv;
            if (f == .grouping) {
                try rotateHeads(p, x.kv, x.wide);
                kv = x.wide;
            }
            try p.attend(cacheSlot(slot, physical), x.q, kv, x.y);
            try p.project(w.o, x.y, x.r);
            try p.norm(x.r, w.ln2);
            try p.project(w.gate_up, x.x, x.wide);
            try p.siluMul(x.wide, x.y, p.g.mid);
            try p.project(w.down, x.y, x.r);
        }

        pub fn final(p: P) !void {
            try p.norm(p.m.s.r, p.w.norm);
        }

        pub fn head(w: *const Weights) cuda.qmmf.Weight {
            return w.head;
        }
    };
}

/// Each row's K heads and V heads each rotated by one inside that row (head h takes head h+1), into `dst`.
fn rotateHeads(p: anytype, src: u64, dst: u64) !void {
    const d = p.m.d;
    const hd = p.g.head_dim * 2;
    const kvw = p.g.kvWidth() * 2;
    const n = p.g.kv_heads;
    for (0..2) |part| for (0..n) |h| {
        const from = src + part * kvw + ((h + 1) % n) * hd;
        const to = dst + part * kvw + h * hd;
        const pitch = 2 * kvw;
        const c: cuda.abi.Memcpy2D = .{
            .src = from,
            .src_pitch = pitch,
            .dst = to,
            .dst_pitch = pitch,
            .width = hd,
            .height = p.rows,
        };
        try d.check(d.api.cuMemcpy2DAsync_v2(&c, p.s.handle), "cuMemcpy2DAsync");
    };
}

const Staged = cuda.DeviceBuffer;

const Case = struct { ids: []const u32, top_ids: []const [2]u32 };

/// Logits of the fixture through recipe `R`, whole into `whole` and as two chunks into `split`.
fn logits(comptime R: type, gpu: check.Gpu, d: anytype, staged: Staged, ids: []const u32, out: [2][]u16) !void {
    const whole, const split = out;
    const e: dense.pass.Engine(R) = .{ .m = d.e.m, .k = d.e.k, .own = d.e.own, .w = d.e.w, .s = d.e.s };
    const vocab = d.m.g.vocab;
    const h = ids.len / 2;
    // one forward over every row, then two chunks whose second one's pass 1 reads the first chunk's keys
    const parts = [_]struct { p0: usize, n: usize, out: []u16 }{
        .{ .p0 = 0, .n = ids.len, .out = whole },
        .{ .p0 = 0, .n = h, .out = split[0 .. h * vocab] },
        .{ .p0 = h, .n = ids.len - h, .out = split[h * vocab ..] },
    };
    for (parts) |part| {
        var next: [dense.model.round_rows]i32 = undefined;
        for (0..part.n) |i| next[i] = @intCast(part.p0 + i + 1);
        try staged.upload(0, std.mem.sliceAsBytes(next[0..part.n]));
        ahead = staged.ptr;
        const chain = [_]dense.pass.Chain{.{ .slot = 0, .p0 = part.p0, .tokens = ids[part.p0..][0..part.n] }};
        try dense.pass.forward(R, e, &chain, true, 0, part.n);
        try d.e.s.synchronize();
        try cuda.memory.download(gpu.d, d.m.s.logits, std.mem.sliceAsBytes(part.out));
    }
}

/// Each fault's teacher-forced top-1 against the fixture, after the unplanted recipe reproduces Nanbeige's bytes.
pub fn run(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len != 2) {
        std.debug.print("usage: tf-cuda-test nanbeige43-plant MODEL_DIR CASE.json\n", .{});
        return error.MissingArgument;
    }
    const a = gpu.gpa;
    const json = try std.Io.Dir.cwd().readFileAlloc(gpu.io, args[1], a, .limited(1 << 22));
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(Case, a, json, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const ids = parsed.value.ids;
    const tops = parsed.value.top_ids;
    const fits = ids.len > 1 and ids.len <= dense.model.round_rows;
    if (!fits or tops.len != ids.len) return error.BadOracleInput;
    const options: family.native.Options = .{ .context = 8192, .drafts = false };
    const opened = try family.native.open(a, gpu.io, gpu.ctx, args[0], null, options);
    defer opened.deinit(opened.ctx);
    const d = opened.target;
    try family.native.attach(opened.ctx, 0, d.m.perSlot());
    try d.m.mapPages(d.e.s, 0, &.{0}, 0);
    var staged = try cuda.DeviceBuffer.alloc(gpu.d, ids.len * 4);
    defer staged.free();
    const n = ids.len * d.m.g.vocab;
    const bufs = try a.alloc(u16, 4 * n);
    defer a.free(bufs);
    const own_whole, const own_split = .{ bufs[0..n], bufs[n .. 2 * n] };
    const whole, const split = .{ bufs[2 * n .. 3 * n], bufs[3 * n ..] };
    try logits(family, gpu, d, staged, ids, .{ own_whole, own_split });
    const vocab = d.m.g.vocab;
    std.debug.print("Nanbeige's own forward: top-1 against the FP32 oracle {d}/{d} whole, {d}/{d} in two chunks\n", .{
        top1(own_whole, vocab, tops), ids.len, top1(own_split, vocab, tops), ids.len,
    });
    var baseline: usize = 0;
    var missed: usize = 0;
    inline for (comptime std.enums.values(Fault)) |f| {
        try logits(Planted(f), gpu, d, staged, ids, .{ whole, split });
        const same_whole = std.mem.eql(u16, whole, own_whole);
        const same_split = std.mem.eql(u16, split, own_split);
        const equal = top1(split, vocab, tops);
        if (f == .none) {
            // the clean wrapper must be Nanbeige's forward byte for byte, or no fault below means anything
            if (!same_whole or !same_split) {
                std.debug.print("FAIL base: the unplanted wrapper's logits differ from Nanbeige's own forward\n", .{});
                return error.BaseDiffers;
            }
            baseline = equal;
        }
        const red = f != .none and equal < baseline;
        if (f != .none and !red) missed += 1;
        const label = if (f == .none) "BASE" else if (red) "RED" else "MISSED";
        const say: []const u8 = if (f == .none)
            "byte-identical to Nanbeige's own forward, whole and split"
        else if (same_split) "split logits equal to the base's" else "split logits differ from the base's";
        const half = d.m.g.layers / 2;
        const k1 = d.m.cache(0, false);
        const k2 = d.m.cache(Planted(f).cacheSlot(half, half), false);
        const fmt = "{s} plant {s}: two-chunk top-1 {d}/{d}, one-shot top-1 {d}/{d}; {s}; " ++
            "layer 0 keys pass 1 0x{x}, pass 2 0x{x}\n";
        std.debug.print(fmt, .{ label, @tagName(f), equal, ids.len, top1(whole, vocab, tops), ids.len, say, k1, k2 });
    }
    std.debug.print("SUMMARY Nanbeige plants: base {d}/{d}, {d} of 4 faults red\n", .{ baseline, ids.len, 4 - missed });
    if (missed > 0) return error.PlantMissed;
}

fn top1(words: []const u16, vocab: usize, tops: []const [2]u32) usize {
    var equal: usize = 0;
    for (tops, 0..) |top, row| {
        const r = words[row * vocab ..][0..vocab];
        var best: usize = 0;
        for (r, 0..) |v, i| if (bf16(v) > bf16(r[best])) {
            best = i;
        };
        equal += @intFromBool(best == top[0]);
    }
    return equal;
}

fn bf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}
