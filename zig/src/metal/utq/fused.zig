//! Clean-room fused UTQ launchers: matrices sharing one input, and the hyper-connection boundary around them.

const std = @import("std");
const sources = @import("kernel_sources");
const dense = @import("dense.zig");

pub const source: []const u8 = sources.core_utq_fused;
pub const max_slots = 4;

/// Weight encodings a slot reads, in the shader's numbering.
pub const Kind = enum(u32) { trellis, int8_gs64, bf16 };
/// What a slot applies to its BF16 product.
pub const Act = enum(u32) { none, silu, inject };

/// Exact C-ABI argument layout matching `UtqSlot` in `utq_fused.metal`.
pub const SlotArgs = extern struct { first: u32 = 0, n: u32 = 0, y_stride: u32 = 0, kind: Kind = .bf16, act: Act = .none };

/// Exact C-ABI argument layout matching `UtqMultiArgs` in `utq_fused.metal`.
pub const MultiArgs = extern struct {
    k: u32,
    n_cb: u32,
    slots: u32,
    streams: u32,
    bpw_x2: u32,
    cb_shift: u32,
    lut_off: u32,
    rows: u32,
    slot: [max_slots]SlotArgs = @splat(.{}),
};

/// Exact C-ABI argument layout matching `UtqHcArgs` in `utq_fused.metal`.
pub const HcArgs = extern struct {
    hidden: u32,
    streams: u32,
    low: u32,
    round_mid: u32,
    branch: u32,
    eps: f32,

    /// One threadgroup holds a row of every stream in BF16 beside its partial sums.
    pub fn check(a: HcArgs) !void {
        const wide = std.math.mul(u32, a.hidden, a.streams) catch return error.InvalidUtqDispatch;
        if (a.hidden == 0 or a.hidden % 256 != 0 or a.streams < 2 or a.streams > 8 or wide > 8192) return error.InvalidUtqDispatch;
        if (a.low == 0 or a.low % 64 != 0) return error.InvalidUtqDispatch;
    }
};

comptime {
    if (@sizeOf(MultiArgs) != 112 or @sizeOf(HcArgs) != 24) @compileError("UTQ fused argument ABI mismatch");
}

/// Parameterized fused pipelines, specialized for every dense trellis code a checkpoint stores.
pub fn FusedFor(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Ref = dense.DenseFor(M).Ref;
        /// One matrix of a shared input; `code` and `signs` describe trellis slots only.
        pub const Slot = struct {
            kind: Kind,
            w: Ref,
            s: Ref,
            signs: ?Ref = null,
            code: ?dense.Code = null,
            n: usize,
            y: Ref,
            y_stride: usize,
            act: Act = .none,
        };
        const Multi = struct { code: ?dense.Code, rows: M.Pipeline, wide: M.Pipeline };

        a: std.mem.Allocator,
        multi: std.ArrayList(Multi) = .empty,
        enter: M.Pipeline,
        up_mix: M.Pipeline,

        pub fn load(a: std.mem.Allocator, device: M.Device, codes: []const dense.Code) !Self {
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            const enter = try M.Pipeline.init(device, lib, "utq_hc_enter", false);
            errdefer enter.deinit();
            const up_mix = try M.Pipeline.init(device, lib, "utq_hc_up_mix", false);
            errdefer up_mix.deinit();
            if (enter.maxThreads() < 1024 or up_mix.maxThreads() < 512) return error.Gate5LimitsFailed;
            var out: Self = .{ .a = a, .enter = enter, .up_mix = up_mix };
            errdefer out.dropMulti();
            try out.add(device, null);
            for (codes) |code| if (out.find(code) == null) try out.add(device, code);
            return out;
        }

        fn add(s: *Self, device: M.Device, code: ?dense.Code) !void {
            const text = if (code) |c| try dense.specialize(s.a, source, c) else try s.a.dupe(u8, source);
            defer s.a.free(text);
            const lib = try M.Library.fromSource(device, text, M.CompileOptions.mlx());
            defer lib.deinit();
            const rows = try M.Pipeline.init(device, lib, "utq_multi_rows", false);
            errdefer rows.deinit();
            const wide = try M.Pipeline.init(device, lib, "utq_multi_wide", false);
            errdefer wide.deinit();
            if (rows.maxThreads() < 512 or wide.maxThreads() < 512) return error.Gate5LimitsFailed;
            try s.multi.append(s.a, .{ .code = code, .rows = rows, .wide = wide });
        }

        fn dropMulti(s: *Self) void {
            for (s.multi.items) |p| {
                p.wide.deinit();
                p.rows.deinit();
            }
            s.multi.deinit(s.a);
        }

        pub fn deinit(s: *Self) void {
            s.dropMulti();
            s.up_mix.deinit();
            s.enter.deinit();
            s.* = undefined;
        }

        fn find(s: *const Self, code: ?dense.Code) ?*const Multi {
            for (s.multi.items) |*p| {
                const have = p.code orelse {
                    if (code == null) return p;
                    continue;
                };
                if (code) |c| if (c.eql(have)) return p;
            }
            return null;
        }

        /// Whether one code and one sign vector serve every trellis slot, as one dispatch requires.
        pub fn fits(slots: []const Slot) bool {
            if (slots.len == 0 or slots.len > max_slots) return false;
            var first: ?Slot = null;
            for (slots) |slot| if (slot.kind == .trellis) {
                const code = slot.code orelse return false;
                const signs = slot.signs orelse return false;
                const f = first orelse {
                    first = slot;
                    continue;
                };
                if (!f.code.?.eql(code) or !sameRef(f.signs.?, signs)) return false;
            };
            return true;
        }

        fn sameRef(x: Ref, y: Ref) bool {
            return x.buf.gpuAddress() + x.off == y.buf.gpuAddress() + y.off;
        }

        pub fn groups(slots: []const Slot) usize {
            var total: usize = 0;
            for (slots) |slot| total += (slot.n + 31) / 32;
            return total;
        }

        /// Projects `rows` rows of `k` BF16 values through every slot. Quick groups read `rot`, the rotated rows.
        pub fn encodeMulti(s: *const Self, enc: M.ComputeEncoder, slots: []const Slot, x: Ref, lut: Ref, k: usize, rows: usize, streams: usize, shape: dense.Shape, rot: ?Ref) !void {
            if (!fits(slots) or shape == .wide or rows == 0 or k == 0 or k % 8 != 0) return error.InvalidUtqDispatch;
            var code: ?dense.Code = null;
            var args: MultiArgs = .{
                .k = try dense.cast(k),
                .n_cb = try dense.cast((k + 127) / 128 * 16),
                .slots = @intCast(slots.len),
                .streams = try dense.cast(streams),
                .bpw_x2 = 0,
                .cb_shift = 0,
                .lut_off = 0,
                .rows = try dense.cast(rows),
            };
            var first: usize = 0;
            for (slots, args.slot[0..slots.len]) |slot, *out| {
                if (slot.n == 0 or slot.y_stride < slot.n) return error.InvalidUtqDispatch;
                if (slot.kind == .int8_gs64 and k % 64 != 0) return error.InvalidUtqDispatch;
                out.* = .{ .first = try dense.cast(first), .n = try dense.cast(slot.n), .y_stride = try dense.cast(slot.y_stride), .kind = slot.kind, .act = slot.act };
                first += (slot.n + 31) / 32;
                if (slot.kind == .trellis) code = slot.code;
            }
            if (code) |c| {
                args.bpw_x2 = c.bpw_x2;
                args.cb_shift = c.cb.shift();
                args.lut_off = @intCast(c.cb.offset());
                if (shape == .quick and rot == null) return error.InvalidUtqDispatch;
                if (k > dense.narrow_k_max) return error.InvalidUtqDispatch;
            }
            const pipes = s.find(code) orelse return error.InvalidRateCodebook;
            enc.setPipeline(if (shape == .narrow) pipes.rows else pipes.wide);
            // Unused slots repeat slot 0, so every declared binding stays valid.
            for (0..max_slots) |i| {
                const slot = slots[if (i < slots.len) i else 0];
                enc.setBuffer(slot.w.buf, slot.w.off, i);
                enc.setBuffer(slot.s.buf, slot.s.off, 4 + i);
                const signs = slot.signs orelse x;
                if (shape == .narrow) enc.setBuffer(signs.buf, signs.off, 8 + i);
                enc.setBuffer(slot.y.buf, slot.y.off, 14 + i);
            }
            if (shape == .quick) {
                const from = rot orelse x;
                enc.setBuffer(from.buf, from.off, 8);
            }
            enc.setBuffer(lut.buf, lut.off, 12);
            enc.setBuffer(x.buf, x.off, 13);
            enc.setValue(args, 18);
            enc.setThreadgroupMemory(if (shape == .quick) shape.sumBytes() else if (code != null) args.n_cb * 16 else 16, 0);
            const high = std.math.divCeil(usize, rows, shape.rows()) catch unreachable;
            enc.dispatchGroups(.{ .width = first, .height = high, .depth = 1 }, .{ .width = shape.threads(), .height = 1, .depth = 1 });
            enc.barrier();
        }

        /// Writes `branch` back into every stream of `h` when given, then the streams' RMS norms into `normed`.
        pub fn encodeEnter(s: *const Self, enc: M.ComputeEncoder, args: HcArgs, h: Ref, branch: ?[2]Ref, norm: Ref, normed: Ref, rows: usize) !void {
            try args.check();
            var a = args;
            a.branch = @intFromBool(branch != null);
            const from = branch orelse [2]Ref{ h, h };
            const wide: usize = a.hidden * a.streams;
            enc.setPipeline(s.enter);
            inline for (.{ h, from[0], from[1], norm, normed }, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setValue(a, 5);
            enc.setThreadgroupMemory(wide * 2, 0);
            enc.setThreadgroupMemory((wide / 32 * 4 + 15) & ~@as(usize, 15), 1);
            enc.setThreadgroupMemory((wide / 256 * 4 + 15) & ~@as(usize, 15), 2);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
            enc.barrier();
        }

        /// The `int8_gs64` up projection of `low` for every stream, gated by `normed` into the mixed input.
        pub fn encodeUpMix(s: *const Self, enc: M.ComputeEncoder, args: HcArgs, w: Ref, scales: Ref, low: Ref, normed: Ref, mixed: Ref, rows: usize) !void {
            try args.check();
            enc.setPipeline(s.up_mix);
            inline for (.{ w, scales, low, normed, mixed }, 0..) |r, i| enc.setBuffer(r.buf, r.off, i);
            enc.setValue(args, 5);
            enc.setThreadgroupMemory(args.streams * 16 * 32 * 4, 0);
            enc.dispatchGroups(.{ .width = args.hidden / 32, .height = rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
            enc.barrier();
        }
    };
}

test "utq metal fused host: boundary geometry fails closed" {
    const good: HcArgs = .{ .hidden = 2048, .streams = 4, .low = 256, .round_mid = 0, .branch = 0, .eps = 1e-6 };
    try good.check();
    for ([_]HcArgs{
        .{ .hidden = 2048, .streams = 8, .low = 256, .round_mid = 0, .branch = 0, .eps = 1e-6 },
        .{ .hidden = 2000, .streams = 4, .low = 256, .round_mid = 0, .branch = 0, .eps = 1e-6 },
        .{ .hidden = 2048, .streams = 4, .low = 100, .round_mid = 0, .branch = 0, .eps = 1e-6 },
    }) |bad| try std.testing.expectError(error.InvalidUtqDispatch, bad.check());
}
