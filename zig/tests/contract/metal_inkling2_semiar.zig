//! Semi-AR BF16 device contracts. Check mixed token, state and floating outputs in their native layouts.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const c = ct.spec;
const g = ct.gates;
const r = @import("rig.zig");
const sa = @import("tensorfold").inkling2_semiar_host;
const k = sa.kernels;
const abi = sa.abi;
const dense = @import("metal_inkling2_semiar_dense.zig");
const attention = @import("metal_inkling2_semiar_attention.zig");
const E = mtl.ComputeEncoder;
const H = sa.config.hidden;
const D = sa.config.conv_projection;
const top = sa.config.top_k;
const bf = c.toBf16;
const Op = enum {
    tok_inject,
    conv_carry,
    norm_slice,
    select,
    land,
    embed,
    norm,
    conv,
    swiglu,
    block_qkv,
    ctx_kv,
    attn_part,
    attn_block,
    attn_merge,
    top16_part,
    top16_merge,

    fn label(op: Op) []const u8 {
        return switch (op) {
            inline else => |tag| @field(k.Op, @tagName(tag)).label(),
        };
    }
};

fn depth(s: c.Shape) usize {
    return s.k;
}

fn float(v: usize) f32 {
    return @floatFromInt(v);
}

const Probe = struct {
    rig: r.Rig,
    suite: *Suite,
    op: Op,
    control: bool,
    bad: bool = false,
    stress: bool = false,
    shape: c.Shape = undefined,
    refs: [16]k.Ref = undefined,

    const vt = blk: {
        var hooks = g.hooks(Probe);
        hooks.output = output;
        break :blk hooks;
    };

    // Gate 4 reads the reduction itself, not the first scratch output of the composite launch.
    fn output(ctx: *anyopaque) ![]const u8 {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        if (!p.stress) return p.rig.outputBytes();
        if (!try p.rig.intact()) return error.GuardChanged;
        return switch (p.op) {
            .select => p.data(0, u8, 12)[8..9],
            .attn_part, .attn_block => p.data(12, u8, 4),
            .attn_merge => p.data(13, u8, 2),
            else => p.data(7, u8, 2),
        };
    }

    fn kernel(p: *Probe, name: []const u8) g.Kernel {
        const served: []const c.Shape = switch (p.op) {
            .top16_part, .top16_merge => &.{ .{ .rows = 8, .n = 65536, .k = 16 }, .{ .rows = 8, .n = 200058, .k = 16 } },
            .conv_carry, .tok_inject, .attn_block => &.{.{ .rows = 16, .n = H, .k = 8 }},
            else => &.{.{ .rows = 8, .n = H, .k = 8 }},
        };
        return .{ .ctx = p, .vt = &vt, .control = if (p.control) .shapes else null, .spec = .{
            .name = name,
            .accum = switch (p.op) {
                .embed, .norm, .norm_slice, .block_qkv, .ctx_kv, .attn_part, .attn_block, .attn_merge, .select => .f32,
                else => .none,
            },
            .depth = depth,
            .out = switch (p.op) {
                .select => .raw,
                .attn_part, .attn_block => .f32,
                else => .bf16,
            },
            .sums = switch (p.op) {
                .embed, .norm, .norm_slice, .block_qkv, .ctx_kv => .{ .bf16 = 1.5, .why = "one BF16 ulp separates the rounded RMS endpoints; half sums overflow" },
                else => .{},
            },
            .served = served,
            .nan = .{ .stated = switch (p.op) {
                .top16_part, .top16_merge, .select => "short candidate lists are rejected before indexing",
                .land => "a nonfinite chance stops the walk",
                else => "the affected BF16 outputs are NaN; independent rows retain their values",
            } },
        } };
    }

    pub fn release(p: *Probe) void {
        p.rig.reset();
    }

    fn deinit(p: *Probe) void {
        p.release();
        p.rig.deinit();
    }

    pub fn data(p: *Probe, i: usize, comptime T: type, n: usize) []T {
        const v = p.refs[i];
        return @as([*]T, @ptrCast(@alignCast(v.buf.contents() + v.off)))[0..n];
    }

    pub fn buf(p: *Probe, i: usize, comptime T: type, n: usize, init: T, kind: enum { input, output, scratch }) ![]T {
        const size = @sizeOf(T) * n;
        const slot = switch (kind) {
            .input => blk: {
                const host = try p.rig.a.alloc(T, n);
                defer p.rig.a.free(host);
                @memset(host, init);
                break :blk try p.rig.input(std.mem.sliceAsBytes(host));
            },
            .output => try p.rig.output(size),
            .scratch => try p.rig.scratch(size),
        };
        p.refs[i] = .{ .buf = slot.buf, .off = slot.off };
        const v = p.data(i, T, n);
        if (kind != .input) @memset(v, init);
        return v;
    }

    fn prepareRows(p: *Probe) !void {
        const x = try p.buf(0, u16, 16 * H, 0, .input);
        for (x, 0..) |*v, i| v.* = bf(if ((i / H) % 3 == 0) -1 else 1);
        if (p.bad) {
            x[0] = bf(std.math.nan(f32));
            x[8 * H] = bf(std.math.nan(f32));
        }
        _ = try p.buf(1, u16, H, bf(2), .input);
        const ids = try p.buf(2, u32, 8, 0, .input);
        for (ids, 0..) |*id, i| id.* = @intCast(if (p.control and p.op == .embed) i else 7 - i);
        _ = try p.buf(3, u16, 16 * D, bf(0.5), .input);
        _ = try p.buf(4, u16, 2 * H, bf(1), .input);
        _ = try p.buf(5, u16, H, 0, .input);
        if (p.op == .conv_carry) _ = try p.buf(6, u16, sa.storage.carryWords(), 0, .output);
        const rows: usize = if (p.op == .conv_carry or p.op == .tok_inject) 16 else 8;
        _ = try p.buf(7, u16, rows * H, 0xffff, .output);
    }

    fn prepareWalk(p: *Probe) !void {
        const walk = try p.buf(0, u32, abi.walk_words, 0, if (p.op == .select) .output else .input);
        if (p.op == .land) {
            const raw = [_]u32{ 0x3f400003, 0x3f2aaaa8, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000 };
            @memcpy(walk[abi.proposal_rows + 1 ..][0..7], &raw);
            if (p.bad) walk[abi.proposal_rows + 2] = 0x7fc00000;
            _ = try p.buf(1, abi.CalibrationHeader, 1, .{}, .output);
            _ = try p.buf(2, f32, abi.proposal_rows, 0, .output);
            return;
        }
        const cand = try p.buf(1, i32, 8 * 2 * top, 0, .input);
        for (0..8) |row| for (0..top) |j| {
            cand[row * 2 * top + j] = if (p.bad and row == 3) -1 else @intCast(j);
            cand[row * 2 * top + top + j] = @bitCast(float(j));
        };
        _ = try p.buf(2, u32, 8, 1, .input);
        _ = try p.buf(3, f32, 8 * 256, 1, .input);
        _ = try p.buf(4, u16, top * 256, bf(1), .input);
        const succ = try p.buf(5, u16, top * 256, 0, .input);
        @memset(succ[5 * 256 ..][0..256], bf(1));
        _ = try p.buf(6, abi.DraftKey, 1, .{}, .input);
    }

    fn prepareTop(p: *Probe) !void {
        const n = p.shape.n;
        const chunks = (n + 2047) / 2048;
        const scores = try p.buf(0, u16, 8 * n, 0, .input);
        for (0..8) |row| for (0..top) |i| {
            scores[(row + 1) * n - 1 - i] = bf(float(top - i));
        };
        if (p.bad) {
            @memset(scores[0..n], bf(std.math.nan(f32)));
            @memset(scores[n..][0..n], bf(-std.math.inf(f32)));
            @memset(scores[2 * n ..][0 .. n - 15], bf(std.math.inf(f32)));
        }
        // Move the winning score from the last chunk to the first.
        if (p.control and p.op == .top16_part) std.mem.swap(u16, &scores[0], &scores[n - 1]);
        const ids = try p.buf(1, u32, n, 0, .input);
        for (ids, 0..) |*id, i| id.* = @intCast(n - 1 - i);
        _ = try p.buf(2, f32, 8 * chunks * top, 0, .output);
        _ = try p.buf(3, i32, 8 * chunks * top, 0, .output);
        _ = try p.buf(4, i32, 8 * 2 * top, 0, .output);
    }

    // Zero queries give unit weights; FP16 and BF16 lose the residual in sequential, pairwise, strided and XOR orders.
    const residual = [_]f32{ 8192, 1, 1, -8192 };

    fn stressInputs(p: *Probe) void {
        switch (p.op) {
            .embed, .norm, .norm_slice => for (p.data(0, u16, 16 * H), 0..) |*x, i| {
                x.* = bf(if (i % 2 == 0) 260 else 128);
            },
            .block_qkv, .ctx_kv => for (p.data(if (p.op == .block_qkv) 3 else 1, u16, 128), 0..) |*x, i| {
                x.* = bf(if (i % 2 == 0) 260 else 258);
            },
            .select => {
                const succ = p.data(5, u16, top * 256)[5 * 256 ..][0..256];
                @memset(succ, 0);
                for (residual, 0..) |v, i| succ[i] = bf(v);
                p.data(1, i32, 8 * 2 * top)[5 * top + 5] = @bitCast(@as(f32, 13.5));
            },
            .attn_merge => {
                const n = 8 * 32 * sa.storage.attn_chunks;
                @memset(p.data(10, f32, n), 0);
                @memset(p.data(11, f32, n), 1);
                const values = p.data(12, f32, n * 128);
                @memset(values, 0);
                for (residual, 0..) |v, i| values[i * 128] = v;
            },
            .attn_part, .attn_block => {
                const values = p.data(2, u16, 16 * sa.config.kv_width);
                @memset(values, 0);
                for (residual, 0..) |v, i| @memset(values[i * sa.config.kv_width ..][0..sa.config.kv_width], bf(v));
            },
            else => unreachable,
        }
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        var terms: [H]f64 = @splat(0);
        switch (p.op) {
            .select, .attn_merge, .attn_part, .attn_block => {
                const n: usize = if (p.op == .select) 256 else 16;
                for (residual, 0..) |v, i| terms[i] = v;
                const sum = ct.rows.sumIn(acc, order, terms[0..n]);
                out[0] = switch (p.op) {
                    .attn_merge => sum / sa.storage.attn_chunks,
                    .select => if (13.5 + sum >= 15) 5 else 15,
                    else => sum,
                };
            },
            else => {
                const wide = p.op == .embed or p.op == .norm or p.op == .norm_slice;
                const n: usize = if (wide) H else 128;
                const x = p.data(if (wide) 0 else if (p.op == .block_qkv) 3 else 1, u16, n);
                for (x, 0..) |bits, i| {
                    const v: f64 = c.fromBf16(bits);
                    terms[i] = v * v;
                }
                const ss = ct.rows.sumIn(acc, order, terms[0..n]);
                const first = c.fromBf16(bf(@floatCast(c.fromBf16(x[0]) / @sqrt(ss / float(n) + 1e-6))));
                out[0] = if (wide) 2 * first else first;
            },
        }
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.release();
        _ = seed;
        p.bad = fill == .nonfinite;
        p.stress = fill == .stress;
        p.shape = shape;
        switch (p.op) {
            .tok_inject, .conv_carry, .norm_slice, .embed, .norm, .conv, .swiglu => try p.prepareRows(),
            .select, .land => try p.prepareWalk(),
            .top16_part, .top16_merge => try p.prepareTop(),
            else => try attention.prepare(p),
        }
        if (p.stress) p.stressInputs();
        return true;
    }

    pub fn run(p: *Probe) !void {
        const a = &p.suite.pipes.?;
        const b = &p.refs;
        const pass = p.rig.begin();
        const e = pass.e;
        switch (p.op) {
            .embed => k.embed(E, a, e, 8, b[0], b[1], b[2], b[7], 1e-6),
            .norm => k.norm(E, a, e, 8, b[0], if (p.control) b[4] else b[1], b[7]),
            .norm_slice => k.normSlice(E, a, e, 1, b[0], b[1], b[7], 16, if (p.control) 0 else 8, 8),
            .tok_inject => k.tokInject(E, a, e, 1, b[1], b[0], b[0], b[1], b[5], b[7], !p.control),
            .conv => k.conv(E, a, e, 8, b[0], b[3], if (p.control) b[0] else b[4], b[7], 0, false),
            .conv_carry => k.convCarry(E, a, e, 1, b[0], b[3], b[4], b[7], b[6], abi.carryArgs(0, 0, 1, if (p.control) 2 else 3, @intCast(sa.storage.carryWords()))),
            .swiglu => {
                var up = b[0];
                if (p.control) up.off += H * 2;
                k.swiglu(E, a, e, 8, H, b[0], up, b[7]);
            },
            .select => k.select(E, a, e, 1, b[2], b[1], b[3], b[4], b[5], b[0], b[6], abi.selectorArgs(0, false, !p.control)),
            .land => {
                var header = (sa.policy.Policy{}).header(1, 15, 0, false, &.{});
                if (p.control) header.tau1 = 0.51;
                p.data(1, abi.CalibrationHeader, 1)[0] = header;
                k.land(E, a, e, 1, b[0], b[1], b[2], false);
            },
            .top16_part, .top16_merge => k.top16(E, a, e, 8, @intCast(p.shape.n), b[0], b[2], b[3], b[1], (p.shape.n == 65536) != (p.control and p.op == .top16_merge), b[4]),
            else => attention.run(p, e, a),
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        if (p.stress) return 1;
        return if (p.op == .conv_carry or p.op == .tok_inject) 16 * H else 8 * H;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        if (p.stress) {
            try p.simulate(.none, .sequential, want);
            mag[0] = @abs(want[0]);
            return;
        }
        const x = p.data(0, u16, 16 * H);
        for (want, mag, 0..) |*v, *m, i| {
            const row = i / H;
            const j = switch (p.op) {
                .embed => (7 - row) * H + i % H,
                .norm_slice => 8 * H + i,
                else => i,
            };
            const z = c.fromBf16(x[j]);
            v.* = switch (p.op) {
                .conv, .conv_carry => 1.5 * (z + if (row > 0) c.fromBf16(x[i - H]) else 0),
                .tok_inject => if (row == 0) z else if (row >= 8) 2 else 2 + std.math.tanh(@as(f64, 2)) * (2 * z),
                .swiglu => z * z / (1 + @exp(-z)),
                .norm, .norm_slice, .embed => if (std.math.isNan(c.fromBf16(x[j / H * H]))) std.math.nan(f64) else 2 * z,
                else => unreachable,
            };
            m.* = @abs(v.*);
        }
    }

    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        if (!try p.rig.intact()) return "guard changed";
        switch (p.op) {
            .top16_part, .top16_merge => {
                const n = p.shape.n;
                const out = p.data(4, i32, 8 * 2 * top);
                for (0..8) |row| for (0..top) |i| {
                    const id: i32 = if (p.bad and row < 3) -1 else @intCast(if (n == 65536) i else n - 1 - i);
                    if (out[row * 2 * top + i] != id) return "top candidate id or invalid row";
                    if (id >= 0 and @as(f32, @bitCast(out[row * 2 * top + top + i])) != float(top - i)) return "top score";
                };
            },
            .select => {
                const walk = p.data(0, i32, abi.walk_words);
                if (walk[0] != 1 or walk[1] != 15 or walk[2] != 5) return "selector bypass or successor";
                if (p.bad and walk[3] != -1) return "invalid candidate reached the codebook";
                if (!p.bad) for (walk[3..8]) |id| if (id != 5) return "successor";
            },
            .land => {
                const h = p.data(1, abi.CalibrationHeader, 1)[0];
                if (h.held != 7 or h.continues != @intFromBool(!p.bad)) return "FP32 continuation threshold";
                if (@abs(h.reach - (if (p.bad) @as(f32, 0) else 0.5)) > 1e-6) return "calibrated reach";
            },
            .tok_inject, .conv_carry, .norm_slice, .embed, .norm, .conv, .swiglu => {
                const n = p.count();
                const temp = try p.rig.a.alloc(f64, 2 * n);
                defer p.rig.a.free(temp);
                try p.reference(temp[0..n], temp[n..]);
                for (p.data(7, u16, n), temp[0..n]) |v, w| {
                    if (std.math.isNan(w)) {
                        if (!std.math.isNan(c.fromBf16(v))) return "lost nonfinite";
                    } else if (bf(@floatCast(w)) != v) return "BF16 row";
                }
                if (p.op == .conv_carry) {
                    const saved = sa.storage.convWord(0, 0, 0);
                    if (!std.mem.eql(u16, p.data(6, u16, sa.storage.carryWords())[saved..][0..H], p.data(0, u16, n)[7 * H ..][0..H])) return "saved conv row";
                }
            },
            else => return attention.check(p),
        }
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,
    dots: std.ArrayList(*dense.Probe) = .empty,
    pipes: ?k.Pipelines = null,

    fn add(s: *Suite, op: anytype, name: []const u8, control: bool, only: ?[]const u8) !void {
        if (only) |text| if (std.mem.indexOf(u8, name, text) == null) return;
        if (s.pipes == null) s.pipes = try k.Pipelines.load(s.device);
        const rig = r.Rig{ .a = s.a, .device = s.device, .queue = s.queue };
        if (@TypeOf(op) == dense.Kind) {
            const p = try s.a.create(dense.Probe);
            errdefer s.a.destroy(p);
            p.* = .{ .rig = rig, .pipes = &s.pipes.?, .kind = op, .swapped = control };
            try ct.register(s.a, &s.dots, s.kernels, p, p.kernel(name));
        } else {
            const p = try s.a.create(Probe);
            errdefer s.a.destroy(p);
            p.* = .{ .rig = rig, .suite = s, .op = op, .control = control };
            try ct.register(s.a, &s.probes, s.kernels, p, p.kernel(name));
        }
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for (std.enums.values(Op)) |op| try s.add(op, op.label(), false, only);
        inline for (std.enums.values(dense.Kind)) |op| try s.add(op, @field(k.Op, @tagName(op)).label(), false, only);
        inline for (std.enums.values(Op)) |op| try s.add(op, "metal inkling2 semiar control " ++ @tagName(op), true, only);
        inline for (std.enums.values(dense.Kind)) |op| try s.add(op, "metal inkling2 semiar control " ++ @tagName(op) ++ " swapped weights", true, only);
    }

    pub fn deinit(s: *Suite) void {
        inline for (.{ &s.probes, &s.dots }) |list| {
            for (list.items) |p| {
                p.deinit();
                s.a.destroy(p);
            }
            list.deinit(s.a);
        }
        if (s.pipes) |*p| p.deinit();
    }
};
