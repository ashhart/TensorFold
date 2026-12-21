//! Opt-in CASE MoE selector (`tf_moe_select_pruned`) under the HIP kernel contract, with full-denominator control.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;

pub const Mode = enum { exact, case1, case2, case3, ctl_renorm };

const odd = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
const pick_rule = "top keep_k of top_k routed logits (NaN last, lower index breaks ties) over full top_k softmax; " ++
    "bf16-rounded weights and shared sigmoid gate";

fn none(_: c.Shape) usize {
    return 0;
}

/// Round an f64 to the nearest BF16 value (ties to even), widened back to f64.
fn roundBf16(v: f64) f64 {
    const f: f32 = @floatCast(v);
    if (!std.math.isFinite(f)) return @as(f64, f);
    const bits: u32 = @bitCast(f);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = (bits +% 0x7fff +% lsb) & 0xffff_0000;
    return @as(f64, @as(f32, @bitCast(rounded)));
}

fn dropOf(mode: Mode) usize {
    return switch (mode) {
        .exact => 0,
        .case1 => 1,
        .case2 => 2,
        .case3, .ctl_renorm => 3,
    };
}

/// Served Qwen3.5/3.6 MoE shapes (E=128/205/256, top_k=8) at 1-row fused plan and multi-row decode/prefill.
pub fn spec(mode: Mode) c.Spec {
    const served = &[_]c.Shape{
        .{ .rows = 1, .n = 205, .k = 8 },
        .{ .rows = 16, .n = 256, .k = 8 },
        .{ .rows = 512, .n = 205, .k = 8 },
        .{ .rows = 1, .n = 128, .k = 8 },
    };
    const name = switch (mode) {
        .exact => "hip ops tf_moe_select_pruned (keep_k == top_k, matches tf_moe_select)",
        .case1 => "hip ops tf_moe_select_pruned (opt-in TF_HIP_MOE_PRUNE=case1)",
        .case2 => "hip ops tf_moe_select_pruned (opt-in TF_HIP_MOE_PRUNE=case2)",
        .case3 => "hip ops tf_moe_select_pruned (opt-in TF_HIP_MOE_PRUNE=case3)",
        .ctl_renorm => "control: tf_moe_select_pruned renormalizing over kept slots instead of full top_k",
    };
    return .{
        .name = name,
        .accum = .none,
        .depth = none,
        .out = .raw,
        .replaces = if (mode == .exact) "tf_moe_select" else null,
        .nan = .{ .stated = pick_rule },
        .tiles = .{ .{}, .{ .size = 32, .min = 8 }, .{} },
        .served = served,
    };
}

pub const MoePruneCase = struct {
    rig: rig_.Rig,
    mode: Mode,
    l: *const hip.Launcher,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    x: []f64 = &.{}, // [rows][experts + 1]
    in_logits: u64 = 0,
    out: [4]u64 = @splat(0),
    base: [4]u64 = @splat(0),
    msg: [220]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, mode: Mode) MoePruneCase {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .mode = mode, .l = l, .arena = .init(a) };
    }

    pub fn deinit(self: *MoePruneCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *MoePruneCase) g.Kernel {
        return .{
            .spec = spec(self.mode),
            .ctx = self,
            .vt = if (self.mode == .exact) &vt_exact else &vt_pruned,
            .control = if (self.mode == .ctl_renorm) .shapes else null,
        };
    }

    const vt_exact = g.hooks(MoePruneCase);
    const vt_pruned = blk: {
        var v = vt_exact;
        v.replaced = null;
        break :blk v;
    };

    fn keepK(self: *const MoePruneCase) usize {
        const drop = @min(dropOf(self.mode), self.shape.k - 1);
        return self.shape.k - drop;
    }

    fn outSlots(self: *const MoePruneCase) usize {
        return self.keepK() + 1;
    }

    fn planned(self: *const MoePruneCase) bool {
        return self.shape.rows == 1;
    }

    pub fn prepare(self: *MoePruneCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 2 or shape.n > 1024 or shape.k < 2 or shape.k > 31 or shape.k > shape.n)
            return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.in_logits = 0;
        self.out = @splat(0);
        self.base = @splat(0);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stride = shape.n + 1;
        self.x = try a.alloc(f64, shape.rows * stride);
        for (self.x) |*v| v.* = @as(f64, @floatFromInt(rng.uintLessThan(u32, 48))) / 16.0 - 1.5;
        if (fill == .nonfinite) {
            for (odd, 0..) |v, i| if (i < shape.rows) {
                self.x[i * stride + (2 * i + 1) % shape.n] = v;
            };
            if (shape.rows >= 4) {
                self.x[3 * stride + 0] = std.math.nan(f64);
                self.x[3 * stride + 1] = std.math.nan(f64);
            }
            if (shape.rows >= 5) {
                for (0..shape.n) |e| self.x[4 * stride + e] = std.math.nan(f64);
            }
        }
        self.in_logits = try self.rig.input(try kit.f32Bytes(a, self.x));
        const slot_bytes = shape.rows * self.outSlots() * 4;
        const lens = [_]usize{ slot_bytes, slot_bytes, 3 * 32 * 4, 32 * 4 };
        for (lens, 0..) |len, i| {
            if (i >= 2 and !self.planned()) break;
            self.out[i] = try self.rig.output(len);
            if (self.mode != .exact) continue;
            self.base[i] = try self.rig.scratch(len);
            const poison = try a.alloc(u8, len);
            @memset(poison, 0xff);
            try self.rig.put(self.base[i], poison);
        }
        return true;
    }

    pub fn run(self: *MoePruneCase) !void {
        const s = self.shape;
        const keep_k = self.keepK();
        const arg_top_k: c_int = if (self.mode == .ctl_renorm) @intCast(keep_k) else @intCast(s.k);
        try self.l.tf_moe_select_pruned(
            @ptrFromInt(self.in_logits),
            @ptrFromInt(self.out[0]),
            @ptrFromInt(self.out[1]),
            if (self.planned()) @ptrFromInt(self.out[2]) else null,
            if (self.planned()) @ptrFromInt(self.out[3]) else null,
            if (self.planned()) 32 else 0,
            @intCast(s.rows),
            @intCast(s.n),
            arg_top_k,
            @intCast(keep_k),
            self.rig.s.handle,
        );
        try self.rig.s.synchronize();
    }

    /// Stock `tf_moe_select` bytes on the exact same inputs (used when `keep_k == top_k`).
    pub fn replaced(self: *MoePruneCase) ![]const u8 {
        const s = self.shape;
        try self.l.tf_moe_select(
            @ptrFromInt(self.in_logits),
            @ptrFromInt(self.base[0]),
            @ptrFromInt(self.base[1]),
            if (self.planned()) @ptrFromInt(self.base[2]) else null,
            if (self.planned()) @ptrFromInt(self.base[3]) else null,
            if (self.planned()) 32 else 0,
            @intCast(s.rows),
            @intCast(s.n),
            @intCast(s.k),
            self.rig.s.handle,
        );
        try self.rig.s.synchronize();
        const a = self.arena.allocator();
        var all: std.ArrayList(u8) = .empty;
        const slot_bytes = s.rows * self.outSlots() * 4;
        const lens = [_]usize{ slot_bytes, slot_bytes, 3 * 32 * 4, 32 * 4 };
        for (self.base, lens, 0..) |at, len, i| {
            if (i >= 2 and !self.planned()) break;
            try all.appendSlice(a, try self.rig.bytes(at, len));
        }
        return all.items;
    }

    pub fn count(self: *MoePruneCase) usize {
        const slot_bytes = self.shape.rows * self.outSlots() * 4;
        return 2 * slot_bytes + if (self.planned()) @as(usize, 4 * 32 * 4) else 0;
    }

    pub fn reference(_: *MoePruneCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn say(self: *MoePruneCase, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    fn better(va: f64, ia: usize, vb: f64, ib: usize) bool {
        const na = std.math.isNan(va);
        const nb = std.math.isNan(vb);
        if (!na and nb) return true;
        if (na and !nb) return false;
        if (!na and !nb) return va > vb or (va == vb and ia < ib);
        return ia < ib;
    }

    pub fn check(self: *MoePruneCase, _: g.Gate) !?[]const u8 {
        const a = self.arena.allocator();
        const s = self.shape;
        const n = s.n;
        const stride = n + 1;
        const keep_k = self.keepK();
        const slots = self.outSlots();
        const ids = try a.dupe(u8, try self.rig.bytes(self.out[0], s.rows * slots * 4));
        const wts = try a.dupe(u8, try self.rig.bytes(self.out[1], s.rows * slots * 4));
        const order = try a.alloc(usize, n);
        for (0..s.rows) |r| {
            const row_x = self.x[r * stride ..][0..stride];
            for (0..n) |e| order[e] = e;
            for (0..s.k) |k| {
                var best = k;
                for (k + 1..n) |j| if (better(row_x[order[j]], order[j], row_x[order[best]], order[best])) {
                    best = j;
                };
                std.mem.swap(usize, &order[k], &order[best]);
            }
            const top = row_x[order[0]];
            var ex: [32]f64 = undefined;
            var total: f64 = 0;
            for (0..s.k) |k| {
                ex[k] = @exp(row_x[order[k]] - top);
                total += ex[k];
            }
            for (0..keep_k) |k| {
                const got_id = std.mem.readInt(i32, ids[(r * slots + k) * 4 ..][0..4], .little);
                const want_id: i32 = @intCast(order[k]);
                if (got_id != want_id) return self.say("row {d} slot {d}: pick {d}, expected {d}", .{ r, k, got_id, want_id });
                const got_w: f64 = @as(f32, @bitCast(std.mem.readInt(u32, wts[(r * slots + k) * 4 ..][0..4], .little)));
                const want_w = roundBf16(ex[k] / total);
                if (std.math.isNan(want_w)) {
                    if (!std.math.isNan(got_w)) return self.say("row {d} slot {d}: expected NaN weight, got {d:.6}", .{ r, k, got_w });
                } else {
                    const tol = @max(@abs(want_w) * 0x1p-6, 1e-30);
                    if (!(@abs(got_w - want_w) <= tol)) return self.say("row {d} slot {d}: weight {d:.7}, expected {d:.7}", .{ r, k, got_w, want_w });
                }
            }
            const sh_id = std.mem.readInt(i32, ids[(r * slots + keep_k) * 4 ..][0..4], .little);
            if (sh_id != @as(i32, @intCast(n))) return self.say("row {d} shared slot: pick {d}, expected {d}", .{ r, sh_id, n });
            const got_sh: f64 = @as(f32, @bitCast(std.mem.readInt(u32, wts[(r * slots + keep_k) * 4 ..][0..4], .little)));
            const gate = roundBf16(row_x[n]);
            const want_sh = roundBf16(1.0 / (1.0 + @exp(-gate)));
            const sh_tol = @max(@abs(want_sh) * 0x1p-6, 1e-30);
            if (!(@abs(got_sh - want_sh) <= sh_tol)) return self.say("row {d} shared weight {d:.7}, expected {d:.7}", .{ r, got_sh, want_sh });
        }
        if (!self.planned()) return null;
        const items = try self.rig.bytes(self.out[2], 3 * 32 * 4);
        for (0..32) |k| {
            const real = k < slots;
            const id = if (real) std.mem.readInt(i32, ids[4 * k ..][0..4], .little) else 0;
            const want = [3]i32{ id, if (real) @intCast(k) else 0, @intFromBool(real) };
            for (want, 0..) |v, j| if (std.mem.readInt(i32, items[(3 * k + j) * 4 ..][0..4], .little) != v)
                return self.say("plan item {d} field {d} is not {d}", .{ k, j, v });
        }
        const members = try self.rig.bytes(self.out[3], 32 * 4);
        for (0..slots) |k| if (std.mem.readInt(i32, members[4 * k ..][0..4], .little) != @as(i32, @intCast(k)))
            return self.say("plan member {d} is not {d}", .{ k, k });
        return null;
    }
};
