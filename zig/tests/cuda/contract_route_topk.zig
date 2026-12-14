//! route_rows' warp, EP, fused decode, plan and BM128 top-k under the contract: every byte tf_route_topk's.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const logits_k = @import("contract_route_rows.zig");
const fixture = @import("route_rows_exceptional_tests.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rr = cuda.route_rows;

pub const Kind = enum { warp, ep, fused_v1, fused_v2, plan_r8, bm128 };

/// A planted fault: the launch one pick short, or EP ids mapped contiguously where the baseline strides by 2.
pub const Fault = enum { none, short, contiguous };

pub const Form = struct { name: []const u8, kind: Kind, shared: bool, fault: Fault = .none };

/// RouteRows.topk's default warp form, topkEp, fusedDecode (v2) and the v1 kernel it replaced (neither served yet).
pub const forms = [_]Form{
    .{ .name = "cuda route_rows tf_route_topk_warp (shared slot)", .kind = .warp, .shared = true },
    .{ .name = "cuda route_rows tf_route_topk_warp", .kind = .warp, .shared = false },
    .{ .name = "cuda route_rows tf_route_topk_warp_ep (shared slot)", .kind = .ep, .shared = true },
    .{ .name = "cuda route_rows tf_route_topk_warp_ep", .kind = .ep, .shared = false },
    .{ .name = "cuda route_rows tf_route_fused_decode_v2 (shared slot)", .kind = .fused_v2, .shared = true },
    .{ .name = "cuda route_rows tf_route_fused_decode_v2", .kind = .fused_v2, .shared = false },
    .{ .name = "cuda route_rows tf_route_fused_decode (shared slot)", .kind = .fused_v1, .shared = true },
    .{ .name = "cuda route_rows tf_route_fused_decode", .kind = .fused_v1, .shared = false },
    .{ .name = "cuda route_rows tf_route_topk_plan_r8 (picks, weights and the grouped plan)", .kind = .plan_r8, .shared = true },
    .{ .name = "cuda route_rows tf_route_logits_topk_bm128 (shared slot)", .kind = .bm128, .shared = true },
    .{ .name = "cuda route_rows tf_route_logits_topk_bm128", .kind = .bm128, .shared = false },
    .{
        .name = "cuda route_rows control: tf_route_topk_plan_r8 one pick short of tf_route_topk and its plan",
        .kind = .plan_r8,
        .shared = true,
        .fault = .short,
    },
    .{
        .name = "cuda route_rows control: tf_route_logits_topk_bm128 one pick short of tf_route_logits then tf_route_topk",
        .kind = .bm128,
        .shared = true,
        .fault = .short,
    },
    .{
        .name = "cuda route_rows control: tf_route_topk_warp one pick short of tf_route_topk",
        .kind = .warp,
        .shared = true,
        .fault = .short,
    },
    .{
        .name = "cuda route_rows control: tf_route_topk_warp_ep with contiguous EP ids where the baseline strides by 2",
        .kind = .ep,
        .shared = true,
        .fault = .contiguous,
    },
};

/// EP ids as the authored tests map them: every second expert from 1, `local` = experts / 2.
const ep_first = 1;
const ep_stride = 2;

fn noSums(_: c.Shape) usize {
    return 0;
}

const rule = "every pick, weight and EP byte equals tf_route_topk's on the same logits (fused: tf_route_logits' " ++
    "logits): a row with NaN or Inf takes its serial float order, so NaN is never ahead of a number, an all-NaN " ++
    "row picks the padded expert NE and an exhausted row repeats expert 0; -0 equals +0; ties to the lower expert";

/// Top-k shapes: rows, experts (the gate's logit after them) and picks; 4 rows a CTA, 32 lanes, a lane a pick.
const topk_tiles = [3]c.Tile{ .{ .size = 4 }, .{ .size = 32 }, .{ .size = 32 } };
const topk_shared: []const c.Shape = &.{
    .{ .rows = 8, .n = 512, .k = 10 },
    .{ .rows = 1, .n = 512, .k = 10 },
    .{ .rows = 3, .n = 512, .k = 10 },
    .{ .rows = 16, .n = 512, .k = 10 },
    .{ .rows = 17, .n = 509, .k = 8 },
    .{ .rows = 32, .n = 510, .k = 8 },
    .{ .rows = 33, .n = 36, .k = 6 },
    .{ .rows = 64, .n = 512, .k = 10 },
    .{ .rows = 65, .n = 127, .k = 8 },
    .{ .rows = 128, .n = 512, .k = 10 },
    .{ .rows = 5, .n = 512, .k = 32 },
    .{ .rows = 2, .n = 31, .k = 1 },
};
const topk_plain: []const c.Shape = &.{
    .{ .rows = 8, .n = 511, .k = 10 },
    .{ .rows = 1, .n = 511, .k = 10 },
    .{ .rows = 16, .n = 511, .k = 10 },
    .{ .rows = 17, .n = 128, .k = 8 },
    .{ .rows = 33, .n = 37, .k = 6 },
    .{ .rows = 64, .n = 511, .k = 10 },
    .{ .rows = 128, .n = 128, .k = 8 },
    .{ .rows = 65, .n = 32, .k = 32 },
};
/// Fused shapes: rows, logits a row (the experts, then the gate when shared) and inputs; 8 rows and 8 experts a CTA.
const fused_tiles = [3]c.Tile{ .{ .size = 8 }, .{ .size = 8 }, .{ .size = 512, .step = 16, .min = 16 } };
const fused_shared: []const c.Shape = &.{
    .{ .rows = 8, .n = 513, .k = 2560 },
    .{ .rows = 1, .n = 513, .k = 2560 },
    .{ .rows = 3, .n = 513, .k = 2560 },
    .{ .rows = 16, .n = 513, .k = 2560 },
    .{ .rows = 16, .n = 510, .k = 1040 },
    .{ .rows = 3, .n = 37, .k = 1040 },
    .{ .rows = 8, .n = 129, .k = 2688 },
};
const fused_plain: []const c.Shape = &.{
    .{ .rows = 8, .n = 511, .k = 2560 },
    .{ .rows = 1, .n = 511, .k = 2560 },
    .{ .rows = 16, .n = 511, .k = 2560 },
    .{ .rows = 8, .n = 128, .k = 2688 },
    .{ .rows = 3, .n = 37, .k = 1040 },
};

/// The fused plan's top-k shapes: 1-8 rows, a warp each; at most 256 experts and 8 picks, the shared slot always.
const plan_tiles = [3]c.Tile{ .{ .size = 8 }, .{ .size = 32 }, .{ .size = 8 } };
const plan_shapes: []const c.Shape = &.{
    .{ .rows = 8, .n = 256, .k = 8 },
    .{ .rows = 1, .n = 256, .k = 8 },
    .{ .rows = 3, .n = 128, .k = 6 },
    .{ .rows = 5, .n = 37, .k = 4 },
    .{ .rows = 7, .n = 32, .k = 8 },
};
/// BM128 shapes as fused ones, but rows past the API's floor of 255: rows 1 launches 256, 129 a whole third tile.
const bm128_floor = 255;
const bm128_tiles = [3]c.Tile{ .{ .size = 129 }, .{ .size = 32 }, .{ .size = 64, .step = 32, .min = 32 } };
const bm128_shared: []const c.Shape = &.{
    .{ .rows = 1, .n = 257, .k = 2560 },
    .{ .rows = 45, .n = 129, .k = 1056 },
    .{ .rows = 128, .n = 38, .k = 2048 },
    .{ .rows = 257, .n = 9, .k = 512 },
};
const bm128_plain: []const c.Shape = &.{
    .{ .rows = 1, .n = 256, .k = 2560 },
    .{ .rows = 45, .n = 128, .k = 1056 },
    .{ .rows = 2, .n = 37, .k = 1024 },
};

fn isFused(k: Kind) bool {
    return k == .fused_v1 or k == .fused_v2;
}

/// Whether a form reads bf16 rows and a router (and makes the logits itself) rather than logits.
fn fromRows(k: Kind) bool {
    return isFused(k) or k == .bm128;
}

fn hasEp(k: Kind) bool {
    return k == .ep or isFused(k);
}

/// A control needs Flash Next's router alone: its fault must show at the first served shape.
fn served(f: Form) []const c.Shape {
    const all = switch (f.kind) {
        .fused_v1, .fused_v2 => if (f.shared) fused_shared else fused_plain,
        .plan_r8 => plan_shapes,
        .bm128 => if (f.shared) bm128_shared else bm128_plain,
        .warp, .ep => if (f.shared) topk_shared else topk_plain,
    };
    return if (f.fault != .none) all[0..1] else all;
}

pub fn spec(f: Form) c.Spec {
    return .{
        .name = f.name,
        // fused logits must be tf_route_logits' bytes, whose own registration proves the fp32 sums
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .replaces = switch (f.kind) {
            .fused_v1, .fused_v2, .bm128 => "tf_route_logits then tf_route_topk",
            .plan_r8 => "tf_route_topk, then the grouped plan of its picks",
            .warp, .ep => "tf_route_topk",
        },
        .nan = .{ .stated = rule },
        .tiles = switch (f.kind) {
            .fused_v1, .fused_v2 => fused_tiles,
            .plan_r8 => plan_tiles,
            .bm128 => bm128_tiles,
            .warp, .ep => topk_tiles,
        },
        .served = served(f),
    };
}

/// The kernel's EP map: expert ep_first + ep_stride * i is local id i below `local`; any other expert is `local`.
fn epId(p: i32, local: usize) i32 {
    const d = @as(i64, p) - ep_first;
    const most: i64 = @intCast(local);
    if (d < 0 or @mod(d, ep_stride) != 0 or @divTrunc(d, ep_stride) >= most) return @intCast(most);
    return @intCast(@divTrunc(d, ep_stride));
}

/// Experts and picks at a shape: a fused shape's n is the logits a row, a top-k shape's k its picks.
fn picksOf(f: Form, shape: c.Shape) [2]usize {
    if (!fromRows(f.kind)) return .{ shape.n, shape.k };
    const ne = shape.n -| @intFromBool(f.shared);
    return .{ ne, @min(@as(usize, if (f.kind == .bm128) 8 else 10), ne) };
}

/// Whether RouteRows launches the form at the shape; prepare refuses the rest (tile edges only).
fn fits(f: Form, shape: c.Shape) bool {
    const ne, const k = picksOf(f, shape);
    if (shape.rows == 0 or ne == 0 or (f.fault == .short and k < 2)) return false;
    if (f.kind == .plan_r8) return shape.rows <= 8 and ne <= 256 and k > 0 and k <= 8 and k <= ne;
    if (f.kind == .bm128) return shape.k > 0 and shape.k % 32 == 0 and ne <= 256 and k > 0;
    if (isFused(f.kind)) return rr.canFuse(shape.rows, shape.k, ne, k);
    return k > 0 and k <= rr.warp_picks and k <= ne and ne <= rr.warp_experts;
}

fn pickAt(picks: []const u8, i: usize) i32 {
    return std.mem.readInt(i32, picks[4 * i ..][0..4], .little);
}

fn putAt(buf: []u8, i: usize, v: i32) void {
    std.mem.writeInt(i32, buf[4 * i ..][0..4], v, .little);
}

/// Members (row * slots + pick) by expert in pick order, items (expert, offset, count) for those picked, their count.
fn planOf(picks: []const u8, rows: usize, k: usize, slots: usize, experts: usize, plan: []u8) void {
    var off: i32 = 0;
    var active: usize = 0;
    for (0..experts) |e| {
        var got: i32 = 0;
        for (0..rows) |r| for (0..k) |j| if (pickAt(picks, r * slots + j) == @as(i32, @intCast(e))) {
            putAt(plan, @intCast(off + got), @intCast(r * slots + j));
            got += 1;
        };
        if (got == 0) continue;
        for ([3]i32{ @intCast(e), off, got }, 0..) |v, i| putAt(plan, rows * k + 3 * active + i, v);
        off += got;
        active += 1;
    }
    putAt(plan, rows * k + 3 * experts, @intCast(active));
}

/// Top-k shape: rows, experts, picks; fused shape: rows, logits a row, inputs (10 picks at most).
pub const TopK = struct {
    rig: rig_.Rig,
    form: Form,
    route: *const rr.RouteRows,
    shape: c.Shape = undefined,
    /// The rows launched: the shape's, or past BM128's floor
    rows: usize = 0,
    fill: g.Fill = .random,
    x: u64 = 0,
    w: u64 = 0,
    l: u64 = 0,
    logits: u64 = 0,
    picks: u64 = 0,
    wts: u64 = 0,
    ep: u64 = 0,
    members: u64 = 0,
    items: u64 = 0,
    counts: u64 = 0,
    arrive: u64 = 0,
    base: u64 = 0,
    want: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *TopK) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn kernel(self: *TopK) g.Kernel {
        const control: ?g.Gate = if (self.form.fault == .none) null else .shapes;
        return .{ .spec = spec(self.form), .ctx = self, .vt = &vt, .control = control };
    }

    const vt = g.hooks(TopK);

    fn fused(self: *const TopK) bool {
        return isFused(self.form.kind);
    }

    fn experts(self: *const TopK) usize {
        return picksOf(self.form, self.shape)[0];
    }

    fn topK(self: *const TopK) usize {
        return picksOf(self.form, self.shape)[1];
    }

    /// Two slots past the picks and the shared one: a stray write there differs from the poison (the plan: exact).
    fn slots(self: *const TopK) usize {
        if (self.form.kind == .plan_r8) return self.topK() + 1;
        return self.topK() + @intFromBool(self.form.shared) + 2;
    }

    fn local(self: *const TopK) usize {
        return self.experts() / 2;
    }

    fn logitBytes(self: *const TopK) usize {
        return if (self.fused()) self.rows * self.shape.n * 4 else 0;
    }

    fn rowBytes(self: *const TopK) usize {
        return self.rows * self.slots() * 4;
    }

    /// The plan's members (a pick each), items (expert, offset, count for each expert) and its count of items.
    fn planBytes(self: *const TopK) usize {
        if (self.form.kind != .plan_r8) return 0;
        return (self.rows * self.topK() + 3 * self.experts() + 1) * 4;
    }

    /// The logits the replaced launches make first: all of them when the form reads rows.
    fn logitScratch(self: *const TopK) usize {
        return if (fromRows(self.form.kind)) self.rows * self.shape.n * 4 else 0;
    }

    pub fn prepare(self: *TopK, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        self.rows = shape.rows + if (self.form.kind == .bm128) @as(usize, bm128_floor) else 0;
        self.fill = fill;
        if (!fits(self.form, shape)) return false;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x746f706b);
        if (fromRows(self.form.kind)) try self.bf16Inputs(prng.random()) else try self.logitInputs(prng.random());
        if (self.fused()) self.logits = try self.rig.output(self.logitBytes());
        self.picks = try self.rig.output(self.rowBytes());
        self.wts = try self.rig.output(self.rowBytes());
        if (hasEp(self.form.kind)) self.ep = try self.rig.output(self.rowBytes());
        if (self.form.kind == .plan_r8) {
            const members = self.rows * self.topK() * 4;
            self.members = try self.rig.output(members);
            self.items = try self.rig.output(self.planBytes() - members - 4);
            self.counts = try self.rig.output(4);
        }
        if (self.fused()) self.arrive = try self.rig.scratch(rr.arrive_bytes);
        self.base = try self.rig.scratch(self.logitScratch() + 2 * self.rowBytes());
        return true;
    }

    /// Logits in sixteenths (ties, both zeros), the gate's after them; gate 1: rows 0-6 the authored exceptional kinds.
    fn logitInputs(self: *TopK, rng: std.Random) !void {
        const a = self.rig.gpu.gpa;
        const sh = self.shape;
        const ld = sh.n + 1;
        const l = try a.alloc(f32, self.rows * ld);
        defer a.free(l);
        for (l) |*v| {
            v.* = @as(f32, @floatFromInt(rng.uintLessThan(u32, 64))) / 16 - 2;
            if (v.* == 0 and rng.boolean()) v.* = @bitCast(@as(u32, 0x80000000));
        }
        if (self.fill == .nonfinite) for (0..@min(self.rows, 7)) |r| {
            for (0..sh.n) |i| l[r * ld + i] = fixture.value(r, i);
            l[r * ld + sh.n] = 1;
        };
        self.l = try self.rig.input(std.mem.sliceAsBytes(l));
    }

    /// bf16 rows and a router whose every fifth expert repeats the one before (tied logits); gate 1 plants x.
    fn bf16Inputs(self: *TopK, rng: std.Random) !void {
        const a = self.rig.gpu.gpa;
        const sh = self.shape;
        const d = sh.k;
        const x = try a.alloc(u16, self.rows * d);
        defer a.free(x);
        const w = try a.alloc(u16, sh.n * d);
        defer a.free(w);
        for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        for (w, 0..) |*v, i| v.* = if (i / d % 5 == 4) w[i - d] else c.toBf16((rng.float(f32) * 2 - 1) * 0.05);
        if (self.fill == .nonfinite) {
            // row 0 all NaN; rows 1-3 infinities, NaN where the router is 0; row 4 zeros, every expert tied
            for (0..sh.n) |j| if (j % 4 == 0) {
                w[j * d + d / 2] = 0;
            };
            const inf = std.math.inf(f32);
            const put = [_]struct { usize, usize, f32 }{
                .{ 0, d / 3, std.math.nan(f32) },
                .{ 1, d / 2, inf },
                .{ 2, d / 2, -inf },
                .{ 3, 0, inf },
                .{ 3, d - 1, -inf },
            };
            for (put) |p| if (p[0] < self.rows) {
                x[p[0] * d + p[1]] = c.toBf16(p[2]);
            };
            if (self.rows > 4) @memset(x[4 * d ..][0..d], 0);
        }
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.w = try self.rig.input(std.mem.sliceAsBytes(w));
    }

    pub fn run(self: *TopK) !void {
        const sh = self.shape;
        const r = self.route;
        const s = self.rig.s;
        const k = if (self.form.fault == .short) self.topK() - 1 else self.topK();
        const stride: usize = if (self.form.fault == .contiguous) 1 else ep_stride;
        const ne = self.experts();
        const slots_ = self.slots();
        const shared = self.form.shared;
        switch (self.form.kind) {
            .warp => try r.topkOn(.warp, s, self.l, sh.n + 1, ne, k, self.picks, self.wts, slots_, self.rows, shared),
            .ep => try r.topkEp(
                s,
                self.l,
                sh.n + 1,
                ne,
                k,
                self.picks,
                self.wts,
                slots_,
                self.rows,
                shared,
                self.ep,
                ep_first,
                stride,
                self.local(),
            ),
            .fused_v1, .fused_v2 => {
                var f = r.*;
                // the same arguments, as the authored tests swap it
                if (self.form.kind == .fused_v1) f.fused_v2_fn = r.fused_fn;
                try f.fusedDecode(
                    s,
                    self.x,
                    sh.k,
                    self.w,
                    self.logits,
                    self.rows,
                    sh.k,
                    sh.n,
                    ne,
                    k,
                    self.picks,
                    self.wts,
                    slots_,
                    shared,
                    self.ep,
                    ep_first,
                    stride,
                    self.local(),
                    self.arrive,
                );
            },
            .plan_r8 => try r.topkPlanR8(s, self.l, sh.n + 1, ne, k, self.rows, k + 1, self.picks, self.wts, self.members, self.items, self.counts),
            .bm128 => if (!try r.logitsTopkBm128(s, self.x, sh.k, self.w, self.picks, self.wts, self.rows, sh.k, ne, k, slots_, shared)) {
                return error.Bm128Refused;
            },
        }
        try s.synchronize();
    }

    /// tf_route_logits (from rows) then tf_route_topk on the same inputs, EP ids or the plan from its picks.
    pub fn replaced(self: *TopK) ![]const u8 {
        const a = self.rig.gpu.gpa;
        const sh = self.shape;
        const s = self.rig.s;
        const lb = self.logitBytes();
        const ls = self.logitScratch();
        const n4 = self.rowBytes();
        const k = self.topK();
        const slots_ = self.slots();
        const local_: i32 = @intCast(self.local());
        const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.base, .len = ls + 2 * n4 };
        try b.fill8(0xff, s.handle); // the outputs' poison, so the slots no launch writes compare too
        var l = self.l;
        var ld = sh.n + 1;
        if (fromRows(self.form.kind)) {
            var full = sh;
            full.rows = self.rows;
            try logits_k.launchForm(self.route, .logits, s, self.x, sh.k, self.w, self.base, full);
            l = self.base;
            ld = sh.n;
        }
        const p = self.base + ls;
        try self.route.topkOn(.block, s, l, ld, self.experts(), k, p, p + n4, slots_, self.rows, self.form.shared);
        self.want.clearRetainingCapacity();
        try self.want.appendSlice(a, try self.rig.bytes(self.base + ls - lb, lb + 2 * n4));
        if (self.form.kind == .plan_r8) try self.appendPlan();
        if (hasEp(self.form.kind)) {
            try self.want.appendNTimes(a, 0xff, n4);
            const picks = self.want.items[lb..][0..n4];
            const ep = self.want.items[lb + 2 * n4 ..][0..n4];
            for (0..self.rows) |r| for (0..k + @intFromBool(self.form.shared)) |j| {
                const at = r * slots_ + j;
                const id = if (j < k) epId(pickAt(picks, at), self.local()) else local_;
                std.mem.writeInt(i32, ep[4 * at ..][0..4], id, .little);
            };
        }
        if (self.fused()) {
            const counters = try self.rig.bytes(self.arrive, rr.arrive_bytes);
            if (!std.mem.allEqual(u8, counters, 0)) return error.ArrivalsNotZero;
        }
        return self.want.items;
    }

    /// The replaced picks' plan: members by expert, an item per expert picked, their count; the rest keeps the poison.
    fn appendPlan(self: *TopK) !void {
        const start = self.want.items.len;
        try self.want.appendNTimes(self.rig.gpu.gpa, 0xff, self.planBytes());
        planOf(self.want.items[0..self.rowBytes()], self.rows, self.topK(), self.slots(), self.experts(), self.want.items[start..]);
    }

    pub fn count(self: *TopK) usize {
        return self.logitBytes() + @as(usize, if (hasEp(self.form.kind)) 3 else 2) * self.rowBytes() + self.planBytes();
    }

    pub fn reference(_: *TopK, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// Gate 1: the inherited kernels' bytes, then the rule's rows: all NaN, exhausted, and NaN every third expert.
    pub fn check(self: *TopK, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        if (std.mem.indexOfDiff(u8, got, try self.replaced())) |at| {
            const what = spec(self.form).replaces.?;
            return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from {s}'s", .{ at, got.len, what });
        }
        if (self.fill != .nonfinite) return null;
        if (self.rows < 5) return "fewer than 5 rows: the planted rows are missing";
        const picks = got[self.logitBytes()..][0..self.rowBytes()];
        const ne = self.experts();
        const k = self.topK();
        const n = self.slots();
        const padded: i32 = @intCast(ne);
        const nan_row: usize = if (fromRows(self.form.kind)) 0 else 1;
        for (0..k) |j| if (pickAt(picks, nan_row * n + j) != padded) {
            const why = "all-NaN row {d}'s pick {d} is not the padded expert {d}";
            return try std.fmt.bufPrint(&self.msg, why, .{ nan_row, j, ne });
        };
        if (fromRows(self.form.kind)) return null;
        for (0..k) |j| if (pickAt(picks, 3 * n + j) != 0) {
            return try std.fmt.bufPrint(&self.msg, "exhausted row 3's pick {d} is not expert 0", .{j});
        };
        if (k > ne - (ne + 2) / 3) return null;
        for (0..k) |j| if (@mod(pickAt(picks, j), 3) == 0) {
            return try std.fmt.bufPrint(&self.msg, "row 0's pick {d} names NaN expert {d}", .{ j, pickAt(picks, j) });
        };
        return null;
    }
};

test "every served route top-k shape launches, each control has a pick to drop, EP ids as the authored map" {
    const t = std.testing;
    for (forms) |f| for (spec(f).served) |x| try t.expect(fits(f, x));
    try t.expect(!fits(forms[4], .{ .rows = 8, .n = 1, .k = 2560 })); // the gate alone: no experts
    try t.expect(!fits(forms[0], .{ .rows = 8, .n = 512, .k = 33 }));
    try t.expectEqual(@as(i32, 0), epId(1, 256));
    try t.expectEqual(@as(i32, 3), epId(7, 256));
    try t.expectEqual(@as(i32, 256), epId(2, 256));
    try t.expectEqual(@as(i32, 256), epId(0, 256));
    try t.expectEqual(@as(i32, 256), epId(513, 256));
    _ = &TopK.prepare;
    _ = &TopK.run;
    _ = &TopK.replaced;
    _ = &TopK.check;
    _ = &TopK.kernel;
}

test "the fused plan's replacement groups picks by expert in pick order and leaves a padded pick and spare items poisoned" {
    // 2 rows, 2 picks and the shared slot, 4 experts: row 0 picks 2 then 0, row 1 picks 2 then the padded expert 4
    var picks: [6 * 4]u8 = undefined;
    for ([_]i32{ 2, 0, 4, 2, 4, 4 }, 0..) |v, i| putAt(&picks, i, v);
    var plan: [(4 + 12 + 1) * 4]u8 = @splat(0xff);
    planOf(&picks, 2, 2, 3, 4, &plan);
    const want = [_]i32{ 1, 0, 3, -1, 0, 0, 1, 2, 1, 2, -1, -1, -1, -1, -1, -1, 2 };
    for (want, 0..) |v, i| try std.testing.expectEqual(v, pickAt(&plan, i));
}
