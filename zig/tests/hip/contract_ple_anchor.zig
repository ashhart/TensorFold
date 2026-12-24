//! Flash Next's batched anchored BF16 PLE conv under the contract on HIP: bit-exact to shift + copy + conv + commit.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const fnx_dec = hip.launches.flashnext_decode;
const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const rows_c = contract.rows;

const taps: usize = 4;
const dilation: usize = 4;
const tail_rows: usize = dilation * (taps - 1);
const max_window: usize = 16;
const cin_rows: usize = tail_rows + max_window;
const max_active: usize = 8;

const slot_counts = [_]i32{ 1, 3, 1, 5, 2, 1, 4, 2 };
const slot_prev_n = [_]i32{ 0, 2, 14, 0, 3, 1, 5, 0 };
const stress_weights = [_]f64{ 160257.0, 160257.0, -160256.0, -160257.0 };

/// Four taps accumulated in fp32 per output channel.
fn depth(s: c.Shape) usize {
    return s.k;
}

/// Real launch or a planted control failing gate 1 (drop_nan) or gate 3 (stale_shift, drop_last_slot).
pub const Fault = enum {
    none,
    stale_shift,
    drop_last_slot,
    drop_nan,

    pub fn name(f: Fault) ?[]const u8 {
        return switch (f) {
            .none => null,
            .stale_shift => "control: tf_fn_ple_conv_anchor_batch_bf16 ignores deferred anchor shift",
            .drop_last_slot => "control: tf_fn_ple_conv_anchor_batch_bf16 zeroes the last active slot count",
            .drop_nan => "control: tf_fn_ple_conv_anchor_batch_bf16 drops planted NaN in cur",
        };
    }

    pub fn gate(f: Fault) ?c.Gate {
        return switch (f) {
            .none => null,
            .stale_shift, .drop_last_slot => .shapes,
            .drop_nan => .nonfinite,
        };
    }
};

const served = [_]c.Shape{
    .{ .rows = 5, .n = 10240, .k = taps },
    .{ .rows = 3, .n = 8192, .k = taps },
    .{ .rows = 1, .n = 2048, .k = taps },
    .{ .rows = 2, .n = 2048, .k = taps },
    .{ .rows = 8, .n = 4096, .k = taps },
};

pub fn spec() c.Spec {
    return .{
        .name = "hip tf_fn_ple_conv_anchor_batch_bf16",
        .replaces = "tf_fn_ple_shift, cur copy, tf_fn_ple_conv and single-row tail commit",
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .mids = 3,
        .out = .bf16,
        .nan = .propagate,
        .tiles = .{ .{ .size = 4, .min = 1 }, .{ .size = 2048, .step = 8, .min = 8 }, .{} },
        .served = &served,
        .sums = .{ .f16 = 100, .bf16 = 100, .exact = true },
    };
}

/// Power-of-two bucket size with trailing zero-count padded slots when active is not a power of two.
fn bucketFor(active: usize) usize {
    return std.math.ceilPowerOfTwoAssert(usize, active);
}

/// Batched anchored PLE conv over active slots in a padded bucket: out, shifted cins, and committed tails.
pub const PleAnchor = struct {
    rig: rig_.Rig,
    l: hip.Launcher,
    fault: Fault = .none,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    active: usize = 0,
    bucket: usize = 0,
    total_rows: usize = 0,
    firsts: []i32 = &.{},
    counts: []i32 = &.{},
    prev_n: []i32 = &.{},
    prev_idx: []i32 = &.{},
    cins_v: []f64 = &.{},
    tails_v: []f64 = &.{},
    cur_v: []f64 = &.{},
    gated_v: []f64 = &.{},
    h_v: []f64 = &.{},
    w_v: []f64 = &.{},
    cins_bytes: []u8 = &.{},
    tails_bytes: []u8 = &.{},
    dev_cin_ptrs: u64 = 0,
    dev_tail_ptrs: u64 = 0,
    dev_first: u64 = 0,
    dev_count: u64 = 0,
    dev_count_fault: u64 = 0,
    dev_prev_n: u64 = 0,
    dev_prev_n_zero: u64 = 0,
    dev_prev_idx: u64 = 0,
    dev_cur: u64 = 0,
    dev_w: u64 = 0,
    dev_gated: u64 = 0,
    dev_h: u64 = 0,
    out: u64 = 0,
    cins: u64 = 0,
    tails: u64 = 0,
    base_out: u64 = 0,
    base_cins: u64 = 0,
    base_tails: u64 = 0,
    base_host: []u8 = &.{},

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, fault: Fault) PleAnchor {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l.*, .fault = fault, .arena = .init(a) };
    }

    pub fn deinit(self: *PleAnchor) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *PleAnchor) g.Kernel {
        var s = spec();
        if (self.fault.name()) |name| s.name = name;
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = self.fault.gate() };
    }

    const vt = g.hooks(PleAnchor);

    fn prepareHost(self: *PleAnchor, shape: c.Shape, fill: g.Fill, seed: u64) !struct { []u8, []u8, []u8, []u8 } {
        const a = self.arena.allocator();
        self.shape = shape;
        self.active = shape.rows;
        self.bucket = bucketFor(shape.rows);
        self.firsts = try a.alloc(i32, self.bucket);
        self.counts = try a.alloc(i32, self.bucket);
        self.prev_n = try a.alloc(i32, self.bucket);
        self.prev_idx = try a.alloc(i32, self.bucket * max_window);
        @memset(self.firsts, 0);
        @memset(self.counts, 0);
        @memset(self.prev_n, 0);
        @memset(self.prev_idx, 0);
        self.total_rows = 0;
        for (0..self.active) |si| {
            self.firsts[si] = @intCast(self.total_rows);
            self.counts[si] = slot_counts[si];
            self.prev_n[si] = slot_prev_n[si];
            self.total_rows += @intCast(slot_counts[si]);
            for (0..max_window) |k| self.prev_idx[si * max_window + k] = @intCast((k * 3 + si * 5) % max_window);
        }
        // Nonzero prev_n on padded zero-count slots proves the kernel returns before reading shift metadata.
        for (self.active..self.bucket) |si| self.prev_n[si] = 3;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const w = shape.n;
        self.cins_v, self.cins_bytes = try kit.values(a, rng, .bf16, self.active * cin_rows * w, -1, 1);
        self.tails_v, self.tails_bytes = try kit.values(a, rng, .bf16, self.active * tail_rows * w, -1, 1);
        self.cur_v, const cur_b = try kit.values(a, rng, .bf16, self.total_rows * w, -1, 1);
        self.gated_v, const gated_b = try kit.values(a, rng, .bf16, self.total_rows * w, -1, 1);
        self.h_v, const h_b = try kit.values(a, rng, .bf16, self.total_rows * w, -1, 1);
        self.w_v = try kit.floats(a, rng, w * taps, -0.5, 0.5);
        if (fill == .stress) {
            for (self.cins_v, 0..) |*v, i| {
                v.* = 1.0;
                kit.put(.bf16, self.cins_bytes, i, 1.0);
            }
            for (self.tails_v, 0..) |*v, i| {
                v.* = 1.0;
                kit.put(.bf16, self.tails_bytes, i, 1.0);
            }
            for (self.cur_v, 0..) |*v, i| {
                v.* = 1.0;
                kit.put(.bf16, cur_b, i, 1.0);
            }
            for (self.gated_v, 0..) |*v, i| {
                v.* = 0.0;
                kit.put(.bf16, gated_b, i, 0.0);
            }
            for (self.h_v, 0..) |*v, i| {
                v.* = 0.0;
                kit.put(.bf16, h_b, i, 0.0);
            }
            for (0..w) |ch| for (0..taps) |j| {
                self.w_v[ch * taps + j] = stress_weights[j];
            };
        }
        if (fill == .nonfinite) self.plant(cur_b, gated_b, h_b);
        const w_b = try kit.f32Bytes(a, self.w_v);
        return .{ cur_b, gated_b, h_b, w_b };
    }

    /// Plants NaN, +Inf and -Inf across cur, tail, cin, h and gated so every exceptional class is exercised.
    fn plant(self: *PleAnchor, cur_b: []u8, gated_b: []u8, h_b: []u8) void {
        const w = self.shape.n;
        const nan = std.math.nan(f64);
        const pinf = std.math.inf(f64);
        const ninf = -std.math.inf(f64);
        // Ensure strictly positive weights on planted channels so infinities never cancel or multiply by zero.
        for ([_]usize{ 0, 1, 2, 3, 4 }) |ch| if (ch < w) {
            for (0..taps) |j| self.w_v[ch * taps + j] = 0.5;
        };
        // Slot 0 (cnt=1, prev_n=0): NaN in cur[0] propagates to out, cin and committed tail.
        self.cur_v[0] = nan;
        kit.put(.bf16, cur_b, 0, if (self.fault == .drop_nan) 0.0 else nan);
        // Slot 0 tail row 0 ch 1: +Inf reloads into cin[0], giving +Inf in out (silu(+Inf) = +Inf).
        if (1 < w) {
            self.tails_v[1] = pinf;
            kit.put(.bf16, self.tails_bytes, 1, pinf);
        }
        // Slot 1 (cnt=3, prev_n=2): -Inf in cin[2] shifts into cin[0], giving NaN in out (silu(-Inf) = NaN).
        if (self.active > 1 and 2 < w) {
            const at = (1 * cin_rows + 2) * w + 2;
            self.cins_v[at] = ninf;
            kit.put(.bf16, self.cins_bytes, at, ninf);
        }
        // Slot 2 (cnt=1, prev_n=14): +Inf in cin[tail_rows + pidx[2]] shifts into cin[0] via pidx.
        if (self.active > 2 and 3 < w) {
            const src: usize = tail_rows + @as(usize, @intCast(self.prev_idx[2 * max_window + 2]));
            const at = (2 * cin_rows + src) * w + 3;
            self.cins_v[at] = pinf;
            kit.put(.bf16, self.cins_bytes, at, pinf);
        }
        // Slot 3 (cnt=5, prev_n=0): -Inf in h preserves -Inf in out.
        if (self.active > 3 and 3 < w) {
            const r0: usize = @intCast(self.firsts[3]);
            const at = r0 * w + 3;
            self.h_v[at] = ninf;
            kit.put(.bf16, h_b, at, ninf);
        }
        // Slot 4 (cnt=2, prev_n=3): +Inf in gated preserves +Inf in out.
        if (self.active > 4 and 4 < w) {
            const r0: usize = @intCast(self.firsts[4]);
            const at = r0 * w + 4;
            self.gated_v[at] = pinf;
            kit.put(.bf16, gated_b, at, pinf);
        }
    }

    pub fn prepare(self: *PleAnchor, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > max_active or shape.n == 0 or shape.n % 8 != 0 or shape.k != taps)
            return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const cur_b, const gated_b, const h_b, const w_b = try self.prepareHost(shape, fill, seed);
        const w = shape.n;
        const row_bytes = w * 2;
        const cin_bytes = cin_rows * row_bytes;
        const tail_bytes = tail_rows * row_bytes;
        self.dev_cur = try self.rig.input(cur_b);
        self.dev_gated = try self.rig.input(gated_b);
        self.dev_h = try self.rig.input(h_b);
        self.dev_w = try self.rig.input(w_b);
        self.dev_first = try self.rig.input(std.mem.sliceAsBytes(self.firsts));
        self.dev_count = try self.rig.input(std.mem.sliceAsBytes(self.counts));
        const fault_counts = try a.dupe(i32, self.counts);
        fault_counts[self.active - 1] = 0;
        self.dev_count_fault = try self.rig.input(std.mem.sliceAsBytes(fault_counts));
        self.dev_prev_n = try self.rig.input(std.mem.sliceAsBytes(self.prev_n));
        const zero_prev_n = try a.alloc(i32, self.bucket);
        @memset(zero_prev_n, 0);
        self.dev_prev_n_zero = try self.rig.input(std.mem.sliceAsBytes(zero_prev_n));
        self.dev_prev_idx = try self.rig.input(std.mem.sliceAsBytes(self.prev_idx));
        self.out = try self.rig.output(self.total_rows * row_bytes);
        self.cins = try self.rig.output(self.active * cin_bytes);
        self.tails = try self.rig.output(self.active * tail_bytes);
        const cin_ptrs = try a.alloc(u64, self.bucket);
        const tail_ptrs = try a.alloc(u64, self.bucket);
        @memset(cin_ptrs, 0);
        @memset(tail_ptrs, 0);
        for (0..self.active) |si| {
            cin_ptrs[si] = self.cins + si * cin_bytes;
            tail_ptrs[si] = self.tails + si * tail_bytes;
        }
        // First padded slot gets guarded input sentinels (proves no writes); remaining padded slots stay null.
        if (self.bucket > self.active) {
            const pad_cin = try a.alloc(u8, cin_bytes);
            const pad_tail = try a.alloc(u8, tail_bytes);
            @memset(pad_cin, 0x3c);
            @memset(pad_tail, 0x5a);
            cin_ptrs[self.active] = try self.rig.input(pad_cin);
            tail_ptrs[self.active] = try self.rig.input(pad_tail);
        }
        self.dev_cin_ptrs = try self.rig.input(std.mem.sliceAsBytes(cin_ptrs));
        self.dev_tail_ptrs = try self.rig.input(std.mem.sliceAsBytes(tail_ptrs));
        self.base_out = try self.rig.scratch(self.total_rows * row_bytes);
        self.base_cins = try self.rig.scratch(self.active * cin_bytes);
        self.base_tails = try self.rig.scratch(self.active * tail_bytes);
        self.base_host = try a.alloc(u8, (self.total_rows + self.active * (cin_rows + tail_rows)) * row_bytes);
        return true;
    }

    pub fn run(self: *PleAnchor) !void {
        try self.rig.put(self.cins, self.cins_bytes);
        try self.rig.put(self.tails, self.tails_bytes);
        const use_count = if (self.fault == .drop_last_slot) self.dev_count_fault else self.dev_count;
        const use_prev_n = if (self.fault == .stale_shift) self.dev_prev_n_zero else self.dev_prev_n;
        try fnx_dec.pleConvAnchorBatchBf16(
            &self.l,
            self.dev_cin_ptrs,
            self.dev_tail_ptrs,
            self.dev_first,
            use_count,
            use_prev_n,
            self.dev_prev_idx,
            @ptrFromInt(self.dev_cur),
            @ptrFromInt(self.dev_w),
            @ptrFromInt(self.dev_gated),
            @ptrFromInt(self.dev_h),
            @ptrFromInt(self.out),
            @intCast(self.bucket),
            max_window,
            @intCast(self.shape.n),
            taps,
            dilation,
            self.rig.s.handle,
        );
        try self.rig.s.synchronize();
    }

    /// Per-slot tf_fn_ple_shift, cur copy, tf_fn_ple_conv and single-row tail commit on the same prepared inputs.
    pub fn replaced(self: *PleAnchor) ![]const u8 {
        try self.rig.put(self.base_cins, self.cins_bytes);
        try self.rig.put(self.base_tails, self.tails_bytes);
        const w = self.shape.n;
        const row_bytes = w * 2;
        const cin_bytes = cin_rows * row_bytes;
        const tail_bytes = tail_rows * row_bytes;
        const row_u32s: c_int = @intCast(row_bytes / 4);
        for (0..self.active) |si| {
            const cin_b = self.base_cins + si * cin_bytes;
            const tail_b = self.base_tails + si * tail_bytes;
            const r0: usize = @intCast(self.firsts[si]);
            const cnt: usize = @intCast(self.counts[si]);
            try fnx_dec.pleShift(&self.l, cin_b, tail_b, self.dev_prev_n, self.dev_prev_idx, @intCast(si), max_window, tail_rows, row_u32s, 0, self.rig.s.handle);
            try hip.raw.copy(.{ .r = self.rig.r, .ptr = @ptrFromInt(cin_b + tail_bytes), .len = cnt * row_bytes }, 0, self.dev_cur + r0 * row_bytes, cnt * row_bytes, self.rig.s.handle);
            try self.l.fn_ple_conv(@ptrFromInt(cin_b), @ptrFromInt(self.dev_w), @ptrFromInt(self.dev_gated + r0 * row_bytes), @ptrFromInt(self.dev_h + r0 * row_bytes), @ptrFromInt(self.base_out + r0 * row_bytes), 2, @intCast(cnt), @intCast(w), taps, dilation, self.rig.s.handle);
            if (cnt == 1) try hip.raw.copy(.{ .r = self.rig.r, .ptr = @ptrFromInt(tail_b), .len = tail_bytes }, 0, cin_b + row_bytes, tail_bytes, self.rig.s.handle);
        }
        try self.rig.s.synchronize();
        const out_len = self.total_rows * row_bytes;
        const cins_len = self.active * cin_bytes;
        const tails_len = self.active * tail_bytes;
        @memcpy(self.base_host[0..out_len], try self.rig.bytes(self.base_out, out_len));
        @memcpy(self.base_host[out_len .. out_len + cins_len], try self.rig.bytes(self.base_cins, cins_len));
        @memcpy(self.base_host[out_len + cins_len ..][0..tails_len], try self.rig.bytes(self.base_tails, tails_len));
        return self.base_host;
    }

    pub fn count(self: *PleAnchor) usize {
        return (self.total_rows + self.active * (cin_rows + tail_rows)) * self.shape.n;
    }

    /// Independent float64 reference (acc == null) or simulated tap accumulator (acc != null) for out, cins and tails.
    fn eval(self: *const PleAnchor, acc: ?c.Accum, order: g.Order, out: []f64, mag: ?[]f64) void {
        const w = self.shape.n;
        const out_n = self.total_rows * w;
        const cins_n = self.active * cin_rows * w;
        const dst_out = out[0..out_n];
        const dst_cins = out[out_n .. out_n + cins_n];
        const dst_tails = out[out_n + cins_n ..];
        @memcpy(dst_cins, self.cins_v);
        @memcpy(dst_tails, self.tails_v);
        if (mag) |m| @memset(m, 0);
        for (0..self.active) |si| {
            const cnt: usize = @intCast(self.counts[si]);
            const r0: usize = @intCast(self.firsts[si]);
            const prev_n = self.prev_n[si];
            const cin_base = si * cin_rows * w;
            const tail_base = si * tail_rows * w;
            if (prev_n <= 0) {
                for (0..tail_rows) |t| @memcpy(dst_cins[cin_base + t * w ..][0..w], self.tails_v[tail_base + t * w ..][0..w]);
            } else {
                const pidx = self.prev_idx[si * max_window ..][0..max_window];
                for (0..tail_rows) |t| {
                    const at: isize = @as(isize, prev_n) - @as(isize, tail_rows) + @as(isize, @intCast(t));
                    const src: usize = if (at < 0)
                        @intCast(@as(isize, tail_rows) + at)
                    else
                        tail_rows + @as(usize, @intCast(pidx[@intCast(at)]));
                    @memcpy(dst_cins[cin_base + t * w ..][0..w], self.cins_v[cin_base + src * w ..][0..w]);
                }
            }
            for (0..cnt) |lr| {
                const row_off = (r0 + lr) * w;
                @memcpy(dst_cins[cin_base + (tail_rows + lr) * w ..][0..w], self.cur_v[row_off..][0..w]);
                for (0..w) |ch| {
                    var terms: [taps]f64 = undefined;
                    var m_sum: f64 = 0;
                    for (0..taps) |j| {
                        const cv = dst_cins[cin_base + (lr + dilation * j) * w + ch];
                        terms[j] = self.w_v[ch * taps + j] * cv;
                        m_sum += @abs(terms[j]);
                    }
                    const y: f64 = if (acc) |a| rows_c.sumIn(a, order, &terms) else blk: {
                        var sum: f64 = 0;
                        for (terms) |tv| sum += tv;
                        break :blk sum;
                    };
                    const sig = 1.0 / (1.0 + @exp(-y));
                    const act = y * sig;
                    dst_out[row_off + ch] = self.h_v[row_off + ch] + (self.gated_v[row_off + ch] + act);
                    if (mag) |m| m[row_off + ch] = m_sum * kit.siluSlope(y);
                }
            }
            if (cnt == 1) {
                for (0..tail_rows) |t| {
                    @memcpy(dst_tails[tail_base + t * w ..][0..w], dst_cins[cin_base + (1 + t) * w ..][0..w]);
                }
            }
        }
    }

    pub fn reference(self: *PleAnchor, want: []f64, mag: []f64) !void {
        self.eval(null, .sequential, want, mag);
    }

    pub fn simulate(self: *PleAnchor, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.eval(acc, order, out, null);
    }
};

test "PLE anchor contract: nonfinite propagation covers all classes and padded buckets stay isolated" {
    const a = std.testing.allocator;
    var p = PleAnchor{ .rig = .{ .a = a, .r = undefined, .s = undefined }, .l = undefined, .arena = .init(a) };
    defer p.arena.deinit();
    _ = try p.prepareHost(.{ .rows = 5, .n = 32, .k = taps }, .nonfinite, 0x6b63);
    try std.testing.expectEqual(@as(usize, 8), p.bucket);
    const n = p.count();
    const want = try a.alloc(f64, n);
    defer a.free(want);
    const mag = try a.alloc(f64, n);
    defer a.free(mag);
    try p.reference(want, mag);
    var classes = [_]usize{ 0, 0, 0, 0 };
    for (want) |v| classes[@backingInt(c.classOf(v))] += 1;
    try std.testing.expect(classes[@backingInt(c.Class.finite)] > 0);
    try std.testing.expect(classes[@backingInt(c.Class.nan)] > 0);
    try std.testing.expect(classes[@backingInt(c.Class.pos_inf)] > 0);
    try std.testing.expect(classes[@backingInt(c.Class.neg_inf)] > 0);
    // Slot 0 (cnt=1) commits NaN from cur[0] into tail[tail_rows - 1][0]; slot 1 (cnt=3) leaves tail untouched.
    const w = p.shape.n;
    const out_n = p.total_rows * w;
    const cins_n = p.active * cin_rows * w;
    const tails_out = want[out_n + cins_n ..];
    try std.testing.expect(std.math.isNan(tails_out[(tail_rows - 1) * w]));
    const slot1_tail = tails_out[1 * tail_rows * w ..][0 .. tail_rows * w];
    try std.testing.expectEqualSlices(f64, p.tails_v[1 * tail_rows * w ..][0 .. tail_rows * w], slot1_tail);
}

test "PLE anchor contract: gate 4 stress inputs pass fp32 and fail fp16/bf16 by >100x in every order" {
    const a = std.testing.allocator;
    var p = PleAnchor{ .rig = .{ .a = a, .r = undefined, .s = undefined }, .l = undefined, .arena = .init(a) };
    defer p.arena.deinit();
    _ = try p.prepareHost(.{ .rows = 4, .n = 16, .k = taps }, .stress, 0x6b63);
    const s = spec();
    const n = p.count();
    const want = try a.alloc(f64, n);
    defer a.free(want);
    const mag = try a.alloc(f64, n);
    defer a.free(mag);
    const got = try a.alloc(f64, n);
    defer a.free(got);
    try p.reference(want, mag);
    for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
        try p.simulate(.f32, order, got);
        var f32_worst: f64 = 0;
        for (got, want) |gv, wv| f32_worst = @max(f32_worst, if (gv == wv) 0 else @abs(gv - wv) / c.boundExact(s, wv));
        try std.testing.expect(f32_worst <= 1.0);
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            try p.simulate(acc, order, got);
            var worst: f64 = 0;
            for (got, want) |gv, wv| {
                const allow = c.boundExact(s, wv);
                const q = if (gv == wv) 0 else if (std.math.isFinite(gv) or !std.math.isFinite(wv)) @abs(gv - wv) / allow else std.math.inf(f64);
                worst = @max(worst, q);
            }
            try std.testing.expect(worst >= 100.0);
        }
    }
}
