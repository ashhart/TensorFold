//! A projection's products: one cuBLASLt bf16 GEMM, or its activations quantized once and a scaled GEMM a part.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const kern = @import("kernels.zig");
const Scaled = @import("scaled.zig").Scaled;
const scaleBytes = @import("weights_packed.zig").scaleBytes;
const Linear = cuda.cublaslt.Linear;

pub const workspace_bytes = 32 << 20;
const plans_most = 512;

/// Quantized activations: the norm-side rows (`norm`, a pass's rows) or an FFN step's (`mid`).
pub const Side = enum { norm, mid };

const Room = struct { q: u64 = 0, sf: u64 = 0 };

pub const Projector = struct {
    gpa: std.mem.Allocator,
    lt: cuda.cublaslt.Library,
    workspace: cuda.DeviceBuffer,
    quantized: ?cuda.DeviceBuffer = null,
    rooms: [2]Room = .{ .{}, .{} },
    linears: std.AutoHashMapUnmanaged([3]u64, Linear) = .empty,
    scaled: std.AutoHashMapUnmanaged([5]u64, Scaled) = .empty,

    /// Rooms of `shapes[side]` = (rows, widest input) quantized activations, when the checkpoint is quantized.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, shapes: [2][2]usize, quantized: bool) !Projector {
        var p: Projector = .{ .gpa = gpa, .lt = try cuda.cublaslt.Library.open(), .workspace = undefined };
        errdefer p.lt.close();
        p.workspace = try cuda.DeviceBuffer.alloc(d, workspace_bytes);
        errdefer p.workspace.free();
        if (!quantized) return p;
        var sizes: [4]usize = undefined;
        for (shapes, 0..) |s, i| {
            sizes[2 * i] = std.mem.alignForward(usize, s[0] * s[1], 256);
            sizes[2 * i + 1] = std.mem.alignForward(usize, scaleBytes(s[0], s[1]), 256);
        }
        var total: usize = 0;
        for (sizes) |s| total += s;
        var b = try cuda.DeviceBuffer.alloc(d, total);
        errdefer b.free();
        try b.fill8(0, null); // padding starts zero; the quantizers rewrite only the rows a pass uses
        p.quantized = b;
        var at = b.ptr;
        for (&p.rooms, 0..) |*r, i| {
            r.q = at;
            r.sf = at + sizes[2 * i];
            at += sizes[2 * i] + sizes[2 * i + 1];
        }
        return p;
    }

    pub fn deinit(p: *Projector) void {
        var it = p.linears.valueIterator();
        while (it.next()) |l| l.deinit();
        p.linears.deinit(p.gpa);
        var si = p.scaled.valueIterator();
        while (si.next()) |l| l.deinit();
        p.scaled.deinit(p.gpa);
        if (p.quantized) |*b| b.free();
        p.workspace.free();
        p.lt.close();
    }

    /// Where `w`'s quantized input goes on `side`.
    pub fn input(p: *const Projector, side: Side, w: weights.Proj) kern.Kernels.Quantized {
        const r = p.rooms[@backingInt(side)];
        return .{ .q = r.q, .sf = r.sf, .scale = w.in_scale, .nvfp4 = w.algo == .nvfp4 };
    }

    /// y [rows, width] (bf16) = x [rows, k] (bf16) projected by every part of `w`.
    pub fn run(p: *Projector, k: *const kern.Kernels, s: cuda.Stream, w: weights.Proj, x: u64, y: u64, rows: usize) !void {
        if (w.algo == .bf16) return p.linear(s, x, w.parts[0].w, y, rows, w.width(), w.k);
        const in = p.input(.norm, w);
        if (w.algo == .fp8) try k.quantFp8(s, x, in.q, w.in_scale, rows * w.k) else try k.quantNvfp4(s, x, in.q, in.sf, w.in_scale, rows, w.k);
        try p.fromQuantized(s, w, .norm, 0, y, rows);
    }

    /// y = rows `row0` .. `row0 + rows` of `side`'s quantized input (row0 a multiple of 128) times `w`.
    pub fn fromQuantized(p: *Projector, s: cuda.Stream, w: weights.Proj, side: Side, row0: usize, y: u64, rows: usize) !void {
        if (row0 % 128 != 0) return error.UnalignedRows;
        const r = p.rooms[@backingInt(side)];
        const width = w.width();
        const q = r.q + if (w.algo == .fp8) row0 * w.k else row0 * w.k / 2;
        const sf = r.sf + (row0 / 128) * (std.mem.alignForward(usize, w.k / 16, 4) / 4) * 512;
        for (w.parts[0..w.count]) |part| {
            const gemm = try p.plan(w.algo, rows, part.n, w.k, width);
            try gemm.run(w.in_scale * part.scale, q, sf, part.w, part.sf, y + 2 * part.col, p.workspace.ptr, workspace_bytes, s.handle);
        }
    }

    fn plan(p: *Projector, algo: @import("quant.zig").Algo, m: usize, n: usize, k: usize, ldd: usize) !*const Scaled {
        const key = [5]u64{ @backingInt(algo), m, n, k, ldd };
        if (p.scaled.count() >= plans_most and !p.scaled.contains(key)) {
            var it = p.scaled.valueIterator();
            while (it.next()) |l| l.deinit();
            p.scaled.clearRetainingCapacity();
        }
        const got = try p.scaled.getOrPut(p.gpa, key);
        if (!got.found_existing) got.value_ptr.* = Scaled.init(&p.lt, algo, m, n, k, ldd, workspace_bytes, p.rooms[0].sf) catch |e| {
            std.log.err("no {s} product for {d} x {d} x {d} (rows {d} apart)", .{ @tagName(algo), m, n, k, ldd });
            p.scaled.removeByPtr(got.key_ptr);
            return e;
        };
        return got.value_ptr;
    }

    /// y [rows, n] = x [rows, k] . w [n, k]^T, a cuBLASLt plan kept a shape.
    pub fn linear(p: *Projector, s: cuda.Stream, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize) !void {
        const key = [3]u64{ rows, n, k };
        if (p.linears.count() >= plans_most and !p.linears.contains(key)) {
            var it = p.linears.valueIterator();
            while (it.next()) |l| l.deinit();
            p.linears.clearRetainingCapacity();
        }
        const got = try p.linears.getOrPut(p.gpa, key);
        if (!got.found_existing) got.value_ptr.* = Linear.init(&p.lt, rows, n, k, .bf16, workspace_bytes) catch |e| {
            p.linears.removeByPtr(got.key_ptr);
            return e;
        };
        try got.value_ptr.run(x, w, y, p.workspace.ptr, workspace_bytes, s.handle);
    }
};
