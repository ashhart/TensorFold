//! Nanbeige4.3-3B planted faults: each moves teacher-forced top-1 away from the CPU reference, `none` keeps it.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const family = @import("nanbeige43_cuda");
const check = @import("check.zig");

const Fault = enum { none, shared_kv, skipped_norm, positions, grouping };

/// Nanbeige's layer with one fault: pass 2 on pass 1's slots, no pass-end norm, q ahead of its k, KV heads shifted.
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
            try dense.rope.qkv128(p.own.rope, p.s, x.acc, null, p.m.inv, x.pos, x.q, x.kv, p.rows, g.heads, g.kv_heads);
            // q one position ahead of the k it attends to (a shift of both would cancel in RoPE); k and v go to scratch
            if (f == .positions) {
                const ahead = x.pos + 4; // the next row's position
                const rope = p.own.rope;
                try dense.rope.qkv128(rope, p.s, x.acc, null, p.m.inv, ahead, x.q, x.wide, p.rows, g.heads, g.kv_heads);
            }
            const kv = if (f == .grouping) x.kv + p.g.head_dim * 2 else x.kv;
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

const Case = struct { ids: []const u32, top_ids: []const [2]u32 };

/// Teacher-forced top-1 of each fault against the fixture: `none` must match the head, every fault must lose rows.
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
    const fits = ids.len > 0 and ids.len <= dense.model.round_rows;
    if (!fits or parsed.value.top_ids.len != ids.len) return error.BadOracleInput;
    const options: family.native.Options = .{ .context = 8192, .drafts = false };
    const opened = try family.native.open(a, gpu.io, gpu.ctx, args[0], null, options);
    defer opened.deinit(opened.ctx);
    const d = opened.target;
    try family.native.attach(opened.ctx, 0, d.m.perSlot());
    try d.m.mapPages(d.e.s, 0, &.{0}, 0);
    const vocab = d.m.g.vocab;
    const physical = d.m.g.layers / 2;
    const whole = try a.alloc(u16, ids.len * vocab);
    defer a.free(whole);
    const split = try a.alloc(u16, ids.len * vocab);
    defer a.free(split);
    var base_whole: u64 = 0;
    var baseline: usize = 0;
    var missed: usize = 0;
    inline for (comptime std.enums.values(Fault)) |f| {
        const R = Planted(f);
        const e: dense.pass.Engine(R) = .{ .m = d.e.m, .k = d.e.k, .own = d.e.own, .w = d.e.w, .s = d.e.s };
        // one forward over every row: pass 1 has read its slots before pass 2 writes any
        try dense.pass.forward(R, e, &.{.{ .slot = 0, .p0 = 0, .tokens = ids }}, true, 0, ids.len);
        try d.e.s.synchronize();
        try cuda.memory.download(gpu.d, d.m.s.logits, std.mem.sliceAsBytes(whole));
        // two chunks: the second chunk's pass 1 reads the first chunk's keys from its own slots
        const h = ids.len / 2;
        try dense.pass.forward(R, e, &.{.{ .slot = 0, .p0 = 0, .tokens = ids[0..h] }}, true, 0, h);
        try d.e.s.synchronize();
        try cuda.memory.download(gpu.d, d.m.s.logits, std.mem.sliceAsBytes(split[0 .. h * vocab]));
        try dense.pass.forward(R, e, &.{.{ .slot = 0, .p0 = h, .tokens = ids[h..] }}, true, 0, ids.len - h);
        try d.e.s.synchronize();
        try cuda.memory.download(gpu.d, d.m.s.logits, std.mem.sliceAsBytes(split[h * vocab ..]));
        const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(whole));
        if (f == .none) base_whole = hash;
        const equal = top1(split, vocab, parsed.value.top_ids);
        if (f == .none) baseline = equal;
        const red = f != .none and equal < baseline;
        if (f != .none and !red) missed += 1;
        const label = if (f == .none) "BASE" else if (red) "RED" else "MISSED";
        const k1 = d.m.cache(0, false);
        const k2 = d.m.cache(R.cacheSlot(physical, physical), false);
        const one = top1(whole, vocab, parsed.value.top_ids);
        const same: []const u8 = if (hash == base_whole) "equal to" else "differ from";
        const shared: []const u8 = if (k1 == k2) " (one slot)" else "";
        const n = ids.len;
        const fmt = "{s} plant {s}: two-chunk top-1 {d}/{d}; one-shot top-1 {d}/{d}, logits {s} the base's; " ++
            "layer 0 keys pass 1 0x{x} pass 2 0x{x}{s}\n";
        std.debug.print(fmt, .{ label, @tagName(f), equal, n, one, n, same, k1, k2, shared });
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
