//! Metal dispatch of the exact Q4_K projections; every launch is bounds-checked against its buffers first.
const std = @import("std");
const mtl = @import("metal");
const q4k = @import("q4k.zig");
const Ref = @import("store.zig").Ref;

pub const Args = q4k.Args;

pub const Kernels = struct {
    pipes: [q4k.symbols.len]mtl.Pipeline,

    pub fn init(dev: mtl.Device, lib: mtl.Library) !Kernels {
        var k: Kernels = undefined;
        var made: usize = 0;
        errdefer for (k.pipes[0..made]) |p| p.deinit();
        for (&k.pipes, q4k.symbols) |*p, name| {
            p.* = try mtl.Pipeline.init(dev, lib, name, false);
            made += 1;
            if (p.maxThreads() < q4k.threads) return error.Q4kThreadgroupTooSmall;
        }
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        for (k.pipes) |p| p.deinit();
    }

    /// `y = x W^T` in BF16 with the canonical FP32 order; a launch that would leave a buffer panics.
    pub fn project(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, a: Args) void {
        if (k.refusal(x, w, y, a)) |why| std.debug.panic("Q4_K projection refused: {s}", .{why});
        const l = q4k.launch(a);
        e.setPipeline(k.pipes[l.variant]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(l.groups, 1, 1), mtl.Size.of(l.threads, 1, 1));
    }

    /// Why a launch would be unsafe, or null: a weight these kernels do not own, or a read or write past a buffer.
    pub fn refusal(k: *const Kernels, x: Ref, w: Ref, y: Ref, a: Args) ?[]const u8 {
        if (w.q4k != k) return "the weight is not a Q4_K reference of these kernels";
        q4k.check(a, room(w, 1), room(x, 2), room(y, 2)) catch |err| return @errorName(err);
        return null;
    }

    /// The `Kernels.dense` hook; Q4_K never writes the FP32 logits, so an FP32 output is refused.
    pub fn dense(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, a: anytype) void {
        if (f32_out) std.debug.panic("Q4_K projection refused: FP32 output", .{});
        k.project(e, x, w, y, .{ .K = a.K, .N = a.N, .rows = a.rows, .x_stride = a.x_stride, .y_stride = a.y_stride });
    }

    /// The four attention inputs read `x` only, so they need no barrier between them.
    pub fn qkvg(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wq: Ref, wk: Ref, wv: Ref, wg: Ref, yq: Ref, yk: Ref, yv: Ref, yg: Ref, a: anytype) void {
        k.project(e, x, wq, yq, .{ .K = a.K, .N = a.Q, .rows = a.rows, .x_stride = a.K, .y_stride = a.Q });
        k.project(e, x, wk, yk, .{ .K = a.K, .N = a.KV, .rows = a.rows, .x_stride = a.K, .y_stride = a.KV });
        k.project(e, x, wv, yv, .{ .K = a.K, .N = a.KV, .rows = a.rows, .x_stride = a.K, .y_stride = a.KV });
        k.project(e, x, wg, yg, .{ .K = a.K, .N = a.Q, .rows = a.rows, .x_stride = a.K, .y_stride = a.Q });
    }

    /// Gate and up as BF16, then the BF16 path's own SwiGLU kernel, as its non-NAX fallback does.
    pub fn gateUpSwiglu(k: *const Kernels, base: anytype, e: mtl.ComputeEncoder, x: Ref, wg: Ref, wu: Ref, act: Ref, gate: Ref, up: Ref, args: anytype) void {
        const a: Args = .{ .K = args.K, .N = args.N, .rows = args.rows, .x_stride = args.x_stride, .y_stride = args.y_stride };
        k.project(e, x, wg, gate, a);
        k.project(e, x, wu, up, a);
        if (room(act, 2) < @as(u64, a.rows) * a.N or a.N % 4 != 0) std.debug.panic("Q4_K SwiGLU refused: activation extent", .{});
        if (e.dispatchType() == .concurrent) e.barrier();
        base.swiglu(e, gate, up, act, a.rows * a.N);
    }
};

/// Elements of `size` bytes from the reference to the end of its buffer.
fn room(r: Ref, size: u64) u64 {
    const len: u64 = r.buf.length();
    return if (r.off >= len or r.off % size != 0) 0 else (len - r.off) / size;
}
