//! Clean-room Metal launchers for routed `utq.v1` experts: gate and up with SwiGLU, then down, per routed pair.

const std = @import("std");
const utq = @import("core").utq;
const sources = @import("kernel_sources");
const dense = @import("dense.zig");
const proj = @import("proj.zig");

pub const Code = dense.Code;
pub const moe_source: []const u8 = sources.core_utq_moe;
pub const group_threads: usize = 1024;

/// Exact C-ABI argument layout matching `UtqMoeArgs` in `utq_moe.metal`.
pub const Args = extern struct {
    rows: u32,
    top_k: u32,
    experts: u32,
    hidden: u32,
    inter: u32,
    k_pad: u32,
    inter_pad: u32,
    gate: CodeArgs,
    up: CodeArgs,
    down: CodeArgs,
};

pub const CodeArgs = extern struct {
    bpw_x2: u32,
    shift: u32,
    lut: u32,

    pub fn of(c: Code) CodeArgs {
        return .{ .bpw_x2 = c.bpw_x2, .shift = c.cb.shift(), .lut = @intCast(c.cb.offset()) };
    }
};

/// Exact C-ABI per-expert descriptor matching `UtqExpertDesc` in `utq_moe.metal`.
pub const ExpertDesc = extern struct {
    word_off: u64,
    bpw_x2: u16,
    shift: u16,
    lut: u32,

    pub fn of(word_off: u64, c: Code) ExpertDesc {
        return .{ .word_off = word_off, .bpw_x2 = c.bpw_x2, .shift = @intCast(c.cb.shift()), .lut = @intCast(c.cb.offset()) };
    }
};

comptime {
    if (@sizeOf(Args) != 64) @compileError("UtqMoeArgs ABI mismatch");
    if (@sizeOf(ExpertDesc) != 16) @compileError("UtqExpertDesc ABI mismatch");
}

pub const Shape = struct { experts: usize, top_k: usize, hidden: usize, inter: usize };

fn pad128(v: usize) usize {
    return (v + 127) & ~@as(usize, 127);
}

fn cast(v: usize) !u32 {
    return std.math.cast(u32, v) orelse return error.InvalidUtqDispatch;
}

/// Validates one routed layer's shape, codes and pair count.
pub fn makeArgs(s: Shape, rows: usize, gate: Code, up: Code, down: Code) !Args {
    if (rows == 0 or s.experts == 0 or s.experts > 256 or s.top_k == 0 or s.hidden == 0 or s.inter == 0) return error.InvalidUtqDispatch;
    if (pad128(@max(s.hidden, s.inter)) > dense.narrow_k_max) return error.InvalidUtqDispatch;
    for ([_]Code{ gate, up, down }) |c| if (!utq.luts.validRateCodebook(c.bpw_x2, c.cb)) return error.InvalidRateCodebook;
    const pairs = std.math.mul(usize, rows, s.top_k) catch return error.InvalidUtqDispatch;
    _ = try cast(std.math.mul(usize, pairs, pad128(@max(s.hidden, s.inter))) catch return error.InvalidUtqDispatch);
    return .{
        .rows = try cast(rows),
        .top_k = try cast(s.top_k),
        .experts = try cast(s.experts),
        .hidden = try cast(s.hidden),
        .inter = try cast(s.inter),
        .k_pad = try cast(pad128(s.hidden)),
        .inter_pad = try cast(pad128(s.inter)),
        .gate = .of(gate),
        .up = .of(up),
        .down = .of(down),
    };
}

/// Byte offsets of the wide path's shared scratch: rotated rows, rotated activations, and the pair grouping.
pub const Scratch = struct {
    x_rot: usize,
    a_rot: usize,
    order: usize,
    chunks: usize,
    grid: usize,
    total: usize,

    pub fn init(s: Shape, rows: usize) !Scratch {
        const pairs = try std.math.mul(usize, rows, s.top_k);
        var at: usize = 0;
        const x_rot = at;
        at = try next(at, try dense.rotBytes(pad128(s.hidden), rows));
        const a_rot = at;
        at = try next(at, try dense.rotBytes(pad128(s.inter), pairs));
        const order = at;
        at = try next(at, try std.math.mul(usize, pairs, 4));
        const chunks = at;
        at = try next(at, try std.math.mul(usize, pairs / dense.Shape.wide.rows() + s.experts, 16));
        const grid = at;
        return .{ .x_rot = x_rot, .a_rot = a_rot, .order = order, .chunks = chunks, .grid = grid, .total = try next(at, 24) };
    }

    fn next(at: usize, bytes: usize) !usize {
        return (try std.math.add(usize, try std.math.add(usize, at, bytes), 255)) & ~@as(usize, 255);
    }
};

/// Parameterized routed-expert pipelines, specialized for one layer's gate/up and down codes.
pub fn MoeFor(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Ref = dense.DenseFor(M).Ref;
        /// One routed projection over all experts (`meta` is non-null for per-expert rates/codebooks).
        pub const Experts = struct { words: Ref, scales: Ref, signs: Ref, code: Code, meta: ?Ref = null };
        pub const Layer = struct { gate: Experts, up: Experts, down: Experts };
        /// One call's tensors: BF16 rows, picks, activations, expert outputs, and wide scratch.
        pub const Call = struct { x: Ref, picks: Ref, acts: Ref, out: Ref, lut: Ref, scratch: ?Ref = null };

        const GateUp = struct { gate: Code, up: Code, rows: M.Pipeline, wide: M.Pipeline };
        const Down = struct { code: Code, rows: M.Pipeline, wide: M.Pipeline };

        a: std.mem.Allocator,
        rot: M.Pipeline,
        group: M.Pipeline,
        gate_up: std.ArrayList(GateUp) = .empty,
        down: std.ArrayList(Down) = .empty,
        pe_gu: ?[2]M.Pipeline = null,
        pe_down: ?[2]M.Pipeline = null,
        /// Widest row count the per-pair kernels take; both kernel sets give identical bits.
        narrow_max: usize = 16,

        pub fn load(a: std.mem.Allocator, device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, moe_source, M.CompileOptions.mlx());
            defer lib.deinit();
            const rot = try M.Pipeline.init(device, lib, "utq_moe_rot", false);
            errdefer rot.deinit();
            const group = try M.Pipeline.init(device, lib, "utq_moe_group", false);
            errdefer group.deinit();
            return .{ .a = a, .rot = rot, .group = group };
        }

        pub fn deinit(s: *Self) void {
            if (s.pe_gu) |p| for (p) |x| x.deinit();
            if (s.pe_down) |p| for (p) |x| x.deinit();
            for (s.gate_up.items) |p| {
                p.rows.deinit();
                p.wide.deinit();
            }
            for (s.down.items) |p| {
                p.rows.deinit();
                p.wide.deinit();
            }
            s.gate_up.deinit(s.a);
            s.down.deinit(s.a);
            s.group.deinit();
            s.rot.deinit();
            s.* = undefined;
        }

        fn pair(s: *Self, device: M.Device, code: ?Code, comptime stem: []const u8) ![2]M.Pipeline {
            // Gate and up codes that differ read their constants from the argument buffer.
            const text = if (code) |c| try dense.specialize(s.a, moe_source, c) else try s.a.dupe(u8, moe_source);
            defer s.a.free(text);
            const lib = try M.Library.fromSource(device, text, M.CompileOptions.mlx());
            defer lib.deinit();
            const rows = try M.Pipeline.init(device, lib, stem ++ "_rows", false);
            errdefer rows.deinit();
            const wide = try M.Pipeline.init(device, lib, stem ++ "_wide", false);
            errdefer wide.deinit();
            if (rows.maxThreads() < dense.Shape.narrow.threads() or wide.maxThreads() < dense.Shape.wide.threads()) return error.Gate5LimitsFailed;
            return .{ rows, wide };
        }

        /// Builds the pipelines `l` needs unless an earlier layer already did.
        pub fn prepare(s: *Self, device: M.Device, l: Layer) !void {
            if ((l.gate.meta != null) != (l.up.meta != null)) return error.InvalidUtqDispatch;
            if (l.gate.meta != null) {
                if (s.pe_gu == null) s.pe_gu = try s.pair(device, null, "utq_moe_gate_up_pe");
            } else if (s.gateUp(l) == null) {
                const p = try s.pair(device, if (l.gate.code.eql(l.up.code)) l.gate.code else null, "utq_moe_gate_up");
                errdefer for (p) |x| x.deinit();
                try s.gate_up.append(s.a, .{ .gate = l.gate.code, .up = l.up.code, .rows = p[0], .wide = p[1] });
            }
            if (l.down.meta != null) {
                if (s.pe_down == null) s.pe_down = try s.pair(device, null, "utq_moe_down_pe");
            } else if (s.downOf(l) == null) {
                const p = try s.pair(device, l.down.code, "utq_moe_down");
                errdefer for (p) |x| x.deinit();
                try s.down.append(s.a, .{ .code = l.down.code, .rows = p[0], .wide = p[1] });
            }
        }

        fn gateUp(s: *const Self, l: Layer) ?*const GateUp {
            for (s.gate_up.items) |*p| if (p.gate.eql(l.gate.code) and p.up.eql(l.up.code)) return p;
            return null;
        }

        fn downOf(s: *const Self, l: Layer) ?*const Down {
            for (s.down.items) |*p| if (p.code.eql(l.down.code)) return p;
            return null;
        }

        /// The per-pair gate and up products of `rows` rows with SwiGLU, into `c.acts`.
        pub fn gateUpRows(s: *const Self, enc: M.ComputeEncoder, l: Layer, shape: Shape, c: Call, rows: usize) !void {
            const args = try makeArgs(shape, rows, l.gate.code, l.up.code, l.down.code);
            const is_pe = l.gate.meta != null;
            if (is_pe != (l.up.meta != null)) return error.InvalidUtqDispatch;
            enc.setPipeline(if (is_pe) (s.pe_gu orelse return error.InvalidRateCodebook)[0] else (s.gateUp(l) orelse return error.InvalidRateCodebook).rows);
            inline for (.{ l.gate.words, l.gate.scales, l.up.words, l.up.scales, l.gate.signs, c.lut, c.x, c.picks, c.acts }, 0..) |r, i|
                enc.setBuffer(r.buf, r.off, i);
            if (is_pe) {
                enc.setBuffer(l.gate.meta.?.buf, l.gate.meta.?.off, 9);
                enc.setBuffer(l.up.meta.?.buf, l.up.meta.?.off, 10);
                enc.setValue(args, 11);
            } else {
                enc.setValue(args, 9);
            }
            enc.setThreadgroupMemory(args.k_pad * 2, 0);
            enc.dispatchGroups(.{ .width = (shape.inter + 31) / 32, .height = rows * shape.top_k, .depth = 1 }, each);
            enc.barrier();
        }

        /// The per-pair down products of `c.acts`, into `c.out`.
        pub fn downRows(s: *const Self, enc: M.ComputeEncoder, l: Layer, shape: Shape, c: Call, rows: usize) !void {
            const args = try makeArgs(shape, rows, l.gate.code, l.up.code, l.down.code);
            enc.setPipeline(if (l.down.meta != null) (s.pe_down orelse return error.InvalidRateCodebook)[0] else (s.downOf(l) orelse return error.InvalidRateCodebook).rows);
            inline for (.{ l.down.words, l.down.scales, l.down.signs, c.lut, c.acts, c.picks, c.out }, 0..) |r, i|
                enc.setBuffer(r.buf, r.off, i);
            if (l.down.meta) |m| {
                enc.setBuffer(m.buf, m.off, 7);
                enc.setValue(args, 8);
            } else {
                enc.setValue(args, 7);
            }
            enc.setThreadgroupMemory(args.inter_pad * 2, 0);
            enc.dispatchGroups(.{ .width = (shape.hidden + 31) / 32, .height = rows * shape.top_k, .depth = 1 }, each);
            enc.barrier();
        }

        const each: M.Size = .{ .width = dense.Shape.narrow.threads(), .height = 1, .depth = 1 };

        /// Encodes every routed pair of `rows` rows into `c.acts` and `c.out`.
        pub fn encode(s: *const Self, enc: M.ComputeEncoder, l: Layer, shape: Shape, c: Call, rows: usize) !void {
            const is_pe_gu = l.gate.meta != null;
            if (is_pe_gu != (l.up.meta != null)) return error.InvalidUtqDispatch;
            const gu_wide = if (is_pe_gu) (s.pe_gu orelse return error.InvalidRateCodebook)[1] else (s.gateUp(l) orelse return error.InvalidRateCodebook).wide;
            const dn_wide = if (l.down.meta != null) (s.pe_down orelse return error.InvalidRateCodebook)[1] else (s.downOf(l) orelse return error.InvalidRateCodebook).wide;
            const args = try makeArgs(shape, rows, l.gate.code, l.up.code, l.down.code);
            const threads: M.Size = .{ .width = dense.Shape.wide.threads(), .height = 1, .depth = 1 };
            if (rows <= s.narrow_max) {
                try s.gateUpRows(enc, l, shape, c, rows);
                return s.downRows(enc, l, shape, c, rows);
            }
            const base = c.scratch orelse return error.InvalidUtqDispatch;
            const at = try Scratch.init(shape, rows);
            const x_rot = shift(base, at.x_rot);
            const a_rot = shift(base, at.a_rot);
            const order = shift(base, at.order);
            const chunks = shift(base, at.chunks);
            const grid = shift(base, at.grid);
            enc.setPipeline(s.group);
            inline for (.{ c.picks, order, chunks, grid }, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setValue(args, 4);
            const table = (shape.experts * 4 + 15) & ~@as(usize, 15);
            enc.setThreadgroupMemory(table, 0);
            enc.setThreadgroupMemory(table, 1);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = @min(group_threads, s.group.maxThreads()), .height = 1, .depth = 1 });
            enc.barrier();
            try s.rotate(enc, c.x, l.gate.signs, x_rot, shape.hidden, args.k_pad, rows);
            enc.setPipeline(gu_wide);
            inline for (.{ l.gate.words, l.gate.scales, l.up.words, l.up.scales, x_rot, c.lut, order, chunks, c.acts }, 0..) |r, i|
                enc.setBuffer(r.buf, r.off, i);
            if (is_pe_gu) {
                enc.setBuffer(l.gate.meta.?.buf, l.gate.meta.?.off, 9);
                enc.setBuffer(l.up.meta.?.buf, l.up.meta.?.off, 10);
                enc.setValue(args, 11);
            } else {
                enc.setValue(args, 9);
            }
            enc.setThreadgroupMemory(dense.Shape.wide.sumBytes(), 0);
            enc.setThreadgroupMemory(dense.Shape.wide.sumBytes(), 1);
            enc.dispatchIndirect(grid.buf, grid.off, threads);
            enc.barrier();
            try s.rotate(enc, c.acts, l.down.signs, a_rot, shape.inter, args.inter_pad, rows * shape.top_k);
            enc.setPipeline(dn_wide);
            inline for (.{ l.down.words, l.down.scales, a_rot, c.lut, order, chunks, c.out }, 0..) |r, i|
                enc.setBuffer(r.buf, r.off, i);
            if (l.down.meta) |m| {
                enc.setBuffer(m.buf, m.off, 7);
                enc.setValue(args, 8);
            } else {
                enc.setValue(args, 7);
            }
            enc.setThreadgroupMemory(dense.Shape.wide.sumBytes(), 0);
            enc.dispatchIndirect(grid.buf, grid.off + 12, threads);
            enc.barrier();
        }

        fn rotate(s: *const Self, enc: M.ComputeEncoder, x: Ref, signs: Ref, out: Ref, width: usize, k_pad: usize, rows: usize) !void {
            enc.setPipeline(s.rot);
            inline for (.{ x, signs, out }, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setValue(try proj.makeRotArgs(width, k_pad, rows), 3);
            enc.dispatchGroups(.{ .width = k_pad / utq.format.hadamard_block, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }

        fn shift(r: Ref, by: usize) Ref {
            return .{ .buf = r.buf, .off = r.off + by };
        }
    };
}

test "utq metal moe host: argument guards and disjoint wide scratch" {
    const code: Code = .{ .bpw_x2 = 6, .cb = .gauss128_i8 };
    const shape: Shape = .{ .experts = 256, .top_k = 8, .hidden = 2048, .inter = 512 };
    const a = try makeArgs(shape, 3, code, code, code);
    try std.testing.expectEqual(@as(u32, 2048), a.k_pad);
    try std.testing.expectEqual(@as(u32, 25), a.down.shift);
    try std.testing.expectError(error.InvalidUtqDispatch, makeArgs(shape, 0, code, code, code));
    try std.testing.expectError(error.InvalidUtqDispatch, makeArgs(.{ .experts = 256, .top_k = 8, .hidden = dense.narrow_k_max + 1, .inter = 512 }, 1, code, code, code));
    try std.testing.expectError(error.InvalidUtqDispatch, makeArgs(.{ .experts = 256, .top_k = 8, .hidden = 2048, .inter = dense.narrow_k_max + 1 }, 1, code, code, code));
    try std.testing.expectError(error.InvalidRateCodebook, makeArgs(shape, 1, code, .{ .bpw_x2 = 5, .cb = .gauss1024_i8 }, code));
    const s = try Scratch.init(shape, 2048);
    try std.testing.expectEqual(@as(usize, 2048 * 2048 * 2), s.a_rot);
    try std.testing.expectEqual(@as(usize, s.a_rot + 2048 * 8 * 512 * 2), s.order);
    try std.testing.expectEqual(@as(usize, (1024 + 256) * 16), s.grid - s.chunks);
}
