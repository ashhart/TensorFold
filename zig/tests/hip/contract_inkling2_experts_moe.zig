//! Inkling 2's HIP gate/up, down and combine under the contract: every output's bits equal HIP-DOT-Q4's.
const std = @import("std");
const core = @import("core");
const K = @import("inkling2_experts_hip");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_inkling2_experts_ref.zig");
const fills = @import("contract_inkling2_experts_fill.zig");
const bf = @import("bf16_round");

const c = core.contract.spec;
const g = core.contract.gates;

pub const Kind = enum { nv_gu, mx_gu, nv_down, mx_down, combine };

/// What a cell's inputs cover beyond its kind: every decode pair, a distinct expert a route, or the order rows.
pub const Cover = enum { plain, decode, distinct, order };

/// A control's planted fault: in the device's inputs, or a dot order other than HIP-DOT-Q4's (a control kernel).
pub const Plant = enum { none, halves, x_ulp, late_scale, bf16_weights, serial, w32, quarters, seq_join, right_join, unfused };

/// The control kernel a plant runs: its planted order, or the served kernel.
pub fn orderOf(p: Plant) K.Order {
    return switch (p) {
        .serial => .serial,
        .w32 => .w32,
        .quarters => .quarters,
        .seq_join => .seq_join,
        .right_join => .right_join,
        .unfused => .unfused,
        else => .served,
    };
}

/// The checkpoints whose expert geometry the contract covers (hip_experts.zig mini and tiny_mini).
pub const Geo = enum {
    mini,
    tiny_mini,

    pub fn of(x: Geo) K.Geometry {
        return switch (x) {
            .mini => K.mini,
            .tiny_mini => K.tiny_mini,
        };
    }
};

fn isGu(k: Kind) bool {
    return k == .nv_gu or k == .mx_gu;
}

fn format(k: Kind) ref.Format {
    return if (k == .nv_gu or k == .nv_down) .nvfp4 else .mxfp8;
}

fn depth(s: c.Shape) usize {
    return ref.q4Depth(s.k);
}

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

/// A geometry's served shapes: decode (1 and 4 tokens) and prompt (16 and 64) rows, the combine up to 2,048 tokens.
fn Served(comptime geo: Geo) type {
    const x = geo.of();
    // tokens whose routes each read their own expert: Mini's 32 and 64 routes, tiny-inkling2-mini's 4 and all 16
    const distinct: [2]usize = if (geo == .mini) .{ 4, 8 } else .{ 1, x.experts / x.topk };
    return struct {
        const gu_full = [_]c.Shape{ sh(1, x.width, x.hidden), sh(4, x.width, x.hidden), sh(16, x.width, x.hidden), sh(64, x.width, x.hidden) };
        const gu_smoke = [_]c.Shape{ sh(1, x.width, x.hidden), sh(4, x.width, x.hidden) };
        const down_full = [_]c.Shape{ sh(1, x.hidden, x.width), sh(4, x.hidden, x.width), sh(16, x.hidden, x.width), sh(64, x.hidden, x.width) };
        const down_smoke = [_]c.Shape{ sh(1, x.hidden, x.width), sh(4, x.hidden, x.width) };
        const combine_full = [_]c.Shape{ sh(1, x.hidden, x.topk), sh(16, x.hidden, x.topk), sh(2048, x.hidden, x.topk) };
        const combine_smoke = [_]c.Shape{ sh(1, x.hidden, x.topk), sh(16, x.hidden, x.topk) };
        // every (code, scale) pair: Mini's 32 one-hot routes of 2,304 rows hold 73,728 of them
        const decode = [_]c.Shape{sh(4, x.hidden, x.width)};
        // HIP-DOT-Q4's order rows at one token (one route an expert) and eight (several, a pass serving four)
        const order_gu = [_]c.Shape{ sh(1, x.width, x.hidden), sh(8, x.width, x.hidden) };
        const order_down = [_]c.Shape{ sh(1, x.hidden, x.width), sh(8, x.hidden, x.width) };
        const distinct_gu = [_]c.Shape{ sh(distinct[0], x.width, x.hidden), sh(distinct[1], x.width, x.hidden) };
        const distinct_down = [_]c.Shape{ sh(distinct[0], x.hidden, x.width), sh(distinct[1], x.hidden, x.width) };
    };
}

const nan_rule = "a NaN output is 0x7fc0; an id past the experts gives a NaN row (gate/up, down) or is skipped (combine); " ++
    "every other output has HIP-DOT-Q4's bits";

fn label(geo: Geo, k: Kind, plant: Plant, cover: Cover) []const u8 {
    if (cover == .order) return order_labels[@backingInt(geo)][@backingInt(k)][@backingInt(plant)];
    return switch (geo) {
        .mini => miniLabel(k, plant, cover),
        .tiny_mini => tiny_labels[@backingInt(k)][@backingInt(plant)][@backingInt(cover)],
    };
}

/// Every tiny-inkling2-mini name by kind, plant and cover, formatted once.
const tiny_labels = blk: {
    @setEvalBranchQuota(2_000_000);
    const kinds = std.enums.values(Kind);
    const plants = std.enums.values(Plant);
    const covers = std.enums.values(Cover);
    var out: [kinds.len][plants.len][covers.len][]const u8 = undefined;
    for (kinds) |k| for (plants) |p| for (covers) |cv| {
        out[@backingInt(k)][@backingInt(p)][@backingInt(cv)] = tinyLabel(k, p, cv);
    };
    break :blk out;
};

/// Every order cell's and order control's name by geometry, kind and plant, formatted once.
const order_labels = blk: {
    @setEvalBranchQuota(2_000_000);
    const geos = std.enums.values(Geo);
    const kinds = std.enums.values(Kind);
    const plants = std.enums.values(Plant);
    var out: [geos.len][kinds.len][plants.len][]const u8 = undefined;
    for (geos) |x| for (kinds) |k| for (plants) |p| {
        out[@backingInt(x)][@backingInt(k)][@backingInt(p)] = if (k == .combine) "" else orderLabel(x, k, p);
    };
    break :blk out;
};

fn orderLabel(comptime geo: Geo, comptime k: Kind, comptime plant: Plant) []const u8 {
    const p = std.fmt.comptimePrint;
    const at = if (geo == .mini) "" else " at tiny-inkling2-mini";
    const fault = switch (plant) {
        .serial => "one ascending unfused chain (the serial order)",
        .w32 => "W32 lanes: input e to lane (e div 8) mod 32, a butterfly join",
        .quarters => "four contiguous quarters as its chains",
        .seq_join => "the sequential join ((c0 + c1) + c2) + c3",
        .right_join => "the join c0 + (c1 + (c2 + c3))",
        .unfused => "each product rounded before its add",
        else => "",
    };
    if (plant == .none) return p("inkling2_experts hip {s}{s} on HIP-DOT-Q4's order rows (chains, lanes, quarters, overflow; 1 and 8 tokens)", .{ symbol(k), at });
    return p("control: inkling2_experts hip {s}{s} on the order rows, {s}", .{ symbol(k), at, fault });
}

fn miniLabel(k: Kind, plant: Plant, cover: Cover) []const u8 {
    if (cover == .distinct) return switch (k) {
        .nv_gu => "inkling2_experts hip tf_ink2_nvfp4_gu, every route a distinct expert (4 and 8 tokens)",
        .mx_gu => "inkling2_experts hip tf_ink2_mxfp8_gu, every route a distinct expert (4 and 8 tokens)",
        .nv_down => "inkling2_experts hip tf_ink2_nvfp4_down, every route a distinct expert (4 and 8 tokens)",
        .mx_down => "inkling2_experts hip tf_ink2_mxfp8_down, every route a distinct expert (4 and 8 tokens)",
        .combine => unreachable,
    };
    if (cover == .decode) return if (k == .mx_down) "inkling2_experts hip tf_ink2_mxfp8_down at every (code, scale) pair, scale 255 as 2^128 (one-hot rows)" else "inkling2_experts hip tf_ink2_nvfp4_down at every (code, scale) pair, both nibbles, eight amax (one-hot rows)";
    return switch (plant) {
        .none => switch (k) {
            .nv_gu => "inkling2_experts hip tf_ink2_nvfp4_gu (w13 2,304 -> 2 x 1,152, softcapped SwiGLU, ids 0-7)",
            .mx_gu => "inkling2_experts hip tf_ink2_mxfp8_gu (w13 2,304 -> 2 x 1,152, softcapped SwiGLU, ids 120-127)",
            .nv_down => "inkling2_experts hip tf_ink2_nvfp4_down (w2 1,152 -> 2,304, ids 0-7)",
            .mx_down => "inkling2_experts hip tf_ink2_mxfp8_down (w2 1,152 -> 2,304, ids 120-127)",
            .combine => "inkling2_experts hip tf_ink2_combine (8 routes over 128 experts, fp32 from zero by ascending id)",
        },
        .halves => "control: inkling2_experts hip nvfp4 gate/up given w13 as gate rows then up rows, not interleaved",
        .x_ulp => "control: inkling2_experts hip mxfp8 gate/up with one input a bf16 step up (bit equality must see it)",
        .late_scale => "control: inkling2_experts hip nvfp4 down reading each row's scales one group late",
        .bf16_weights => "control: inkling2_experts hip combine given its fp32 route weights rounded to bf16",
        else => unreachable,
    };
}

fn symbol(comptime k: Kind) []const u8 {
    return switch (k) {
        .nv_gu => "tf_ink2_nvfp4_gu",
        .mx_gu => "tf_ink2_mxfp8_gu",
        .nv_down => "tf_ink2_nvfp4_down",
        .mx_down => "tf_ink2_mxfp8_down",
        .combine => "tf_ink2_combine",
    };
}

/// A tiny-inkling2-mini registration's name, its numbers from hip_experts.zig tiny_mini.
fn tinyLabel(comptime k: Kind, comptime plant: Plant, comptime cover: Cover) []const u8 {
    const x = K.tiny_mini;
    const p = std.fmt.comptimePrint;
    const what = switch (k) {
        .nv_gu, .mx_gu => p("w13 {d} -> 2 x {d}, softcapped SwiGLU, top-{d} of {d} experts", .{ x.hidden, x.width, x.topk, x.experts }),
        .nv_down, .mx_down => p("w2 {d} -> {d}, top-{d} of {d} experts", .{ x.width, x.hidden, x.topk, x.experts }),
        .combine => p("{d} routes over {d} experts, fp32 from zero by ascending id", .{ x.topk, x.experts }),
    };
    const held = fills.held_plain;
    const ids = if (cover == .distinct) p(", every route a distinct expert (1 and {d} tokens)", .{x.experts / x.topk}) else if (k == .combine) "" else if (format(k) == .nvfp4) p(", ids 0-{d}", .{held - 1}) else p(", ids {d}-{d}", .{ x.experts - held, x.experts - 1 });
    const fault = switch (plant) {
        .none => "",
        .halves => ", given w13 as gate rows then up rows, not interleaved",
        .x_ulp => ", one input a bf16 step up",
        .late_scale => ", each row's scales read one group late",
        .bf16_weights => ", its fp32 route weights rounded to bf16",
        else => "",
    };
    return p("{s}inkling2_experts hip {s} at tiny-inkling2-mini ({s}{s}){s}", .{ if (plant == .none) "" else "control: ", symbol(k), what, ids, fault });
}

pub fn spec(geo: Geo, k: Kind, plant: Plant, cover: Cover, profile: Profile) c.Spec {
    return switch (geo) {
        inline else => |x| specAt(x, k, plant, cover, profile),
    };
}

fn specAt(comptime geo: Geo, k: Kind, plant: Plant, cover: Cover, profile: Profile) c.Spec {
    const S = Served(geo);
    const full = profile == .full;
    var s: c.Spec = .{ .name = label(geo, k, plant, cover), .accum = .f32, .depth = depth, .out = .bf16, .served = &.{}, .nan = .{ .stated = nan_rule } };
    s.served = if (cover == .decode) &S.decode else if (cover == .order) (if (isGu(k)) &S.order_gu else &S.order_down) else if (cover == .distinct) (if (isGu(k)) &S.distinct_gu else &S.distinct_down) else switch (k) {
        .nv_gu, .mx_gu => if (full) &S.gu_full else &S.gu_smoke,
        .nv_down, .mx_down => if (full) &S.down_full else &S.down_smoke,
        .combine => if (full) &S.combine_full else &S.combine_smoke,
    };
    // edges: outputs at 1, 63, 64 and 65 (64 a block); reductions around four chunks of 32, NVFP4 by half chunks
    const step: usize = if (format(k) == .nvfp4) 16 else 32;
    if (cover == .plain) s.tiles = .{ .{}, .{ .size = K.block_outputs }, if (k == .combine) .{} else .{ .size = 128, .step = step, .min = step } };
    return s;
}

pub const Moe = struct {
    rig: Rig,
    k: *const K.Kernels,
    geo: Geo,
    kind: Kind,
    plant: Plant = .none,
    cover: Cover = .plain,
    profile: Profile = .full,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    first: usize = 0, // the id of the matrix's expert 0: MXFP8 cells hold the geometry's last experts
    x: []u16 = &.{},
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    amax: []f32 = &.{},
    ids: []i32 = &.{},
    cw: []f32 = &.{},
    want: []u16 = &.{},
    dev: Dev = .{},
    msg: [200]u8 = undefined,

    const Dev = struct { x: u64 = 0, codes: u64 = 0, scales: u64 = 0, amax: u64 = 0, den: u64 = 0, ids: u64 = 0, cw: u64 = 0, y: u64 = 0 };
    pub const den: f32 = 2695.75;

    pub fn deinit(self: *Moe) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Moe) void {
        const a = self.rig.a;
        a.free(self.x);
        a.free(self.codes);
        a.free(self.scales);
        a.free(self.amax);
        a.free(self.ids);
        a.free(self.cw);
        a.free(self.want);
        self.* = .{ .rig = self.rig, .k = self.k, .geo = self.geo, .kind = self.kind, .plant = self.plant, .cover = self.cover, .profile = self.profile };
    }

    pub fn kernel(self: *Moe) g.Kernel {
        return .{ .spec = spec(self.geo, self.kind, self.plant, self.cover, self.profile), .ctx = self, .vt = &vt, .control = if (self.plant == .none) null else .shapes };
    }

    const vt = g.hooks(Moe);

    fn routes(self: *const Moe) usize {
        return self.shape.rows * self.geo.of().topk;
    }

    pub fn count(self: *const Moe) usize {
        return (if (self.kind == .combine) self.shape.rows else self.routes()) * self.shape.n;
    }

    /// The matrix the kernel reads: w13 (2n rows an expert) for gate/up, w2 (n rows) for down.
    pub fn mat(self: *const Moe) ref.Mat {
        const f = format(self.kind);
        return .{ .format = f, .rows = (if (isGu(self.kind)) @as(usize, 2) else 1) * self.shape.n, .k = self.shape.k, .codes = self.codes, .scales = self.scales, .amax = self.amax, .den = den, .first = self.first };
    }

    pub fn prepare(self: *Moe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const topk = self.geo.of().topk;
        if (shape.rows == 0 or shape.n == 0 or shape.rows * topk > K.max_rows) return false;
        if (self.kind == .combine and shape.k != topk) return false;
        if (self.kind != .combine and (shape.k == 0 or shape.k > K.max_k or shape.k % ref.group(format(self.kind)) != 0)) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        try fills.make(self, prng.random());
        try self.upload();
        return true;
    }

    /// The device's buffers (a control's carry its fault); codes and scales start `first` experts early.
    fn upload(self: *Moe) !void {
        const a = self.rig.a;
        const d = &self.dev;
        d.ids = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        d.y = try self.rig.output(self.count() * 2);
        if (self.kind == .combine) {
            d.x = try self.rig.input(std.mem.sliceAsBytes(self.x));
            const w = try a.dupe(f32, self.cw);
            defer a.free(w);
            if (self.plant == .bf16_weights) for (w) |*v| {
                v.* = bf.round32(v.*);
            };
            d.cw = try self.rig.input(std.mem.sliceAsBytes(w));
            return;
        }
        const x = try a.dupe(u16, self.x);
        defer a.free(x);
        if (self.plant == .x_ulp) x[0] +%= 1;
        d.x = try self.rig.input(std.mem.sliceAsBytes(x));
        const m = self.mat();
        const codes = try a.dupe(u8, self.codes);
        defer a.free(codes);
        const scales = try a.dupe(u8, self.scales);
        defer a.free(scales);
        const rb = m.rowBytes();
        const rs = m.rowScales();
        for (0..m.count()) |e| for (0..m.rows) |r| {
            const at = e * m.rows + r;
            if (self.plant == .halves) { // row r of the halves layout: gate rows 0..n-1, then up rows
                const src = e * m.rows + (if (r < self.shape.n) 2 * r else 2 * (r - self.shape.n) + 1);
                @memcpy(codes[at * rb ..][0..rb], self.codes[src * rb ..][0..rb]);
                @memcpy(scales[at * rs ..][0..rs], self.scales[src * rs ..][0..rs]);
            }
            if (self.plant == .late_scale) for (0..rs) |j| {
                scales[at * rs + j] = self.scales[at * rs + (j + 1) % rs];
            };
        };
        const expert_codes = m.rows * rb;
        const expert_scales = m.rows * rs;
        d.codes = try self.rig.input(codes) - self.first * expert_codes;
        d.scales = try self.rig.input(scales) - self.first * expert_scales;
        if (m.format == .nvfp4) {
            d.amax = try self.rig.input(std.mem.sliceAsBytes(self.amax)) - self.first * 4;
            d.den = try self.rig.input(std.mem.asBytes(&den));
        }
    }

    fn weights(self: *const Moe) K.Weights {
        const d = self.dev;
        return .{ .format = if (format(self.kind) == .nvfp4) .nvfp4 else .mxfp8, .codes = d.codes, .scales = d.scales, .amax = d.amax, .den = d.den };
    }

    pub fn run(self: *Moe) !void {
        const d = self.dev;
        const x = self.geo.of();
        const call: K.Call = .{ .rows = @intCast(self.shape.rows), .n = @intCast(self.shape.n), .k = @intCast(self.shape.k), .topk = x.topk, .experts = x.experts };
        const which = orderOf(self.plant);
        switch (self.kind) {
            .nv_gu, .mx_gu => try K.gateUpAs(self.k, self.rig.s, which, self.weights(), d.x, d.ids, d.y, call),
            .nv_down, .mx_down => try K.downAs(self.k, self.rig.s, which, self.weights(), d.x, d.ids, d.y, call),
            .combine => try K.combine(self.k, self.rig.s, d.x, d.ids, d.cw, d.y, call),
        }
        try self.rig.s.synchronize();
    }

    /// HIP-DOT-Q4's outputs on the true inputs, once a prepare.
    fn expected(self: *Moe) ![]const u16 {
        if (self.want.len == self.count()) return self.want;
        const a = self.rig.a;
        self.want = try a.alloc(u16, self.count());
        const x = self.geo.of();
        if (self.kind == .combine) {
            try ref.combine(a, self.x, self.ids, self.cw, self.shape.n, x.topk, x.experts, self.want);
        } else try ref.project(a, .{ .mat = self.mat(), .x = self.x, .ids = self.ids, .n = self.shape.n, .topk = x.topk, .experts = x.experts, .gate_up = isGu(self.kind) }, self.want);
        return self.want;
    }

    pub fn reference(self: *Moe, out: []f64, mag: []f64) !void {
        for (out, mag, try self.expected()) |*o, *m, h| {
            o.* = if (h == ref.nan_bits) std.math.nan(f64) else bf.value(h);
            m.* = @abs(o.*);
        }
    }

    /// Gate 4 on the stress rows: every row and token is the same, so one replay serves every output.
    pub fn simulate(self: *Moe, acc: c.Accum, order: g.Order, out: []f64) !void {
        std.debug.assert(self.fill == .stress);
        @memset(out, fills.simulate(self, acc, order));
    }

    /// Every output's bits against HIP-DOT-Q4's; at gate 1, NaN and finite outputs both occur.
    pub fn check(self: *Moe, at: g.Gate) !?[]const u8 {
        const want = try self.expected();
        const out = try self.rig.outputBytes();
        var nans: usize = 0;
        for (want, 0..) |w, i| {
            const got = std.mem.readInt(u16, out[2 * i ..][0..2], .little);
            if (w == ref.nan_bits) nans += 1;
            if (got != w) {
                const fmt = "at {d}x{d}x{d} output {d} (route {d}, column {d}) is 0x{x:0>4} where HIP-DOT-Q4 gives 0x{x:0>4}";
                const sh_ = self.shape;
                return std.fmt.bufPrint(&self.msg, fmt, .{ sh_.rows, sh_.n, sh_.k, i, i / sh_.n, i % sh_.n, got, w }) catch "an output differs";
            }
        }
        if (at == .nonfinite and (nans == 0 or nans == want.len)) return "the planted values give no mix of NaN and finite outputs: no proof";
        return null;
    }
};
