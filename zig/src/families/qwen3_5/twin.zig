//! One- and two-row projections through core's scalar twin, kept per shape only where it gives the 2B tiles' bits.
const std = @import("std");
const mtl = @import("metal");
const simd = @import("core").row_projection.simd;
const wts = @import("weights.zig");
const kernels = @import("kernels.zig");

const max_shapes = 8;
const Shape = struct { n: usize, k: usize, calls: [simd.max_scalar_rows]simd.Call };

pub const Twins = struct {
    pipelines: simd.Pipelines,
    shapes: [max_shapes]Shape = undefined,
    len: usize = 0,

    pub fn init(device: mtl.Device) !Twins {
        return .{ .pipelines = try simd.Pipelines.load(device) };
    }

    /// Rows 1-2 of an n x k projection take the twin from now on; `load` adds only shapes whose bits it checked.
    pub fn add(t: *Twins, n: usize, k: usize) !void {
        if (t.len == max_shapes) return error.TooManyTwinShapes;
        const one = try simd.call(&t.pipelines, n, k, 1, true, false, 0);
        const two = try simd.call(&t.pipelines, n, k, 2, true, false, 0);
        t.shapes[t.len] = .{ .n = n, .k = k, .calls = .{ one, two } };
        t.len += 1;
    }

    /// The twin's call for `rows` rows of an n x k projection, or null where the 2B's tiles keep it.
    pub fn call(t: *const Twins, n: usize, k: usize, rows: usize) ?simd.Call {
        if (rows == 0 or rows > simd.max_scalar_rows) return null;
        for (t.shapes[0..t.len]) |s| if (s.n == n and s.k == k) return s.calls[rows - 1];
        return null;
    }

    pub fn deinit(t: *Twins) void {
        t.pipelines.deinit();
    }
};

pub fn matrix(l: wts.Linear) simd.Matrix {
    return .{ .w = l.weight.buffer, .w_off = l.weight.offset, .scales = l.scales.buffer, .s_off = l.scales.offset, .biases = l.biases.buffer, .b_off = l.biases.offset, .n = l.outputs, .k = l.inputs };
}

/// Checks each projection shape once on this chip; a shape keeps the twin only where every bit equals the tiles'.
pub fn load(device: mtl.Device, ks: *const kernels.Kernels, w: *const wts.Weights) !Twins {
    var t = try Twins.init(device);
    errdefer t.pipelines.deinit();
    var seen: [16][2]usize = undefined;
    var count: usize = 0;
    const all = inventory(w);
    outer: for (all.items[0..all.len]) |l| {
        for (seen[0..count]) |s| if (s[0] == l.outputs and s[1] == l.inputs) continue :outer;
        if (count == seen.len) break;
        seen[count] = .{ l.outputs, l.inputs };
        count += 1;
        if (ks.projection(l.outputs, l.inputs) == null) continue;
        const ok = try exact(device, &t.pipelines, ks, l);
        std.log.info("qwen35: {d}x{d} rows 1-2 take {s}", .{ l.outputs, l.inputs, if (ok) "the scalar twin" else "the tiles (the twin's bits differ on this chip)" });
        if (ok and t.len < max_shapes) try t.add(l.outputs, l.inputs);
    }
    return t;
}

pub fn inventory(w: *const wts.Weights) struct { items: [1 + 8 * @import("config.zig").layers]wts.Linear, len: usize } {
    var all: [1 + 8 * w.blocks.len]wts.Linear = undefined;
    var n_all: usize = 0;
    all[n_all] = w.head();
    n_all += 1;
    for (w.blocks) |b| {
        for ([_]wts.Linear{ b.gate, b.up, b.down }) |l| put(&all, &n_all, l);
        switch (b.mixer) {
            .delta => |d| for ([_]wts.Linear{ d.qkv, d.z, d.a, d.b, d.out }) |l| put(&all, &n_all, l),
            .attention => |a| for ([_]wts.Linear{ a.q, a.k, a.v, a.out }) |l| put(&all, &n_all, l),
        }
    }
    return .{ .items = all, .len = n_all };
}

pub fn outputBuffers(device: mtl.Device, bytes: usize) ![3]mtl.Buffer {
    var outs: [3]mtl.Buffer = undefined;
    var initialized: usize = 0;
    errdefer for (outs[0..initialized]) |out| out.deinit();
    for (&outs) |*out| {
        out.* = try device.buffer(bytes, mtl.ResourceOptions.shared);
        initialized += 1;
    }
    return outs;
}

fn put(list: []wts.Linear, n: *usize, l: wts.Linear) void {
    list[n.*] = l;
    n.* += 1;
}

/// The 2B's own tiles at 8 rows against the twin one row at a time and two rows at a time, on the real weights.
fn exact(device: mtl.Device, p: *const simd.Pipelines, ks: *const kernels.Kernels, l: wts.Linear) !bool {
    const rows = 8;
    const n = l.outputs;
    const k = l.inputs;
    const m = matrix(l);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const x = try device.buffer(rows * k * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    var prng = std.Random.DefaultPrng.init(0x35_0001);
    for (x.slice(u16, rows * k)) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) * 2 - 1)) >> 16);
    const outs = try outputBuffers(device, rows * n * 2);
    defer for (outs) |o| o.deinit();
    const own = ks.projection(n, k).?;
    const one = try simd.call(p, n, k, 1, true, false, 0);
    const two = try simd.call(p, n, k, 2, true, false, 0);
    const queue = try device.queue();
    defer queue.deinit();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(own.pipeline);
    e.setBuffer(x, 0, 0);
    e.setValue([2]i32{ rows, @intCast(k) }, 1);
    e.setBuffer(m.w, m.w_off, 2);
    e.setBuffer(m.scales, m.s_off, 3);
    e.setBuffer(m.biases, m.b_off, 4);
    e.setValue([1]f32{1}, 5);
    e.setBuffer(outs[0], 0, 6);
    e.dispatchThreads(mtl.Size.of(own.threads * ((n + own.columns - 1) / own.columns), (rows + 7) / 8, 1), mtl.Size.of(own.threads, 1, 1));
    for (0..rows) |r| simd.encode(e, one, m, x, r * k * 2, outs[1], r * n * 2);
    for (0..rows / 2) |r| simd.encode(e, two, m, x, 2 * r * k * 2, outs[2], 2 * r * n * 2);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("qwen35 twin check: {s}", .{why});
        return error.SimdCheckFailed;
    }
    const tiles = outs[0].slice(u16, rows * n);
    return std.mem.eql(u16, tiles, outs[1].slice(u16, rows * n)) and std.mem.eql(u16, tiles, outs[2].slice(u16, rows * n));
}
