//! Hy4-flash's dense EXL3 projections on tensor units; a row's bits never depend on the rows beside it.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("../../core/exl3_projection.zig");
const nax = @import("../../core/exl3_nax.zig");
const exl3 = @import("exl3_weights.zig");

pub const View = x3.View;

/// Rows one matmul launch carries: through here every launch adds a row's products in the same order.
pub const tile_rows: usize = nax.launch.sk8_rows;
/// The rotated inputs and fp32 sums of one call: a 1,024-row prompt chunk of the widest layer.
const scratch_bytes: usize = 128 << 20;
/// A prompt chunk of kv_a's stored rows, before their trim.
const pad_bytes: usize = 1024 * 640 * 2;
/// The most projections one input feeds (Engram's value and four stream keys).
const most_outs = 8;

/// One projection with its trellis in K order; `n` columns are the checkpoint's, `m.n` the stored ones.
pub const Matrix = struct {
    m: x3.Matrix,
    kind: nax.FastKind,
    n: u32,

    pub fn upload(owner: anytype, w: exl3.Dense) !Matrix {
        const g = w.projection.geometry;
        const k: usize = g.k();
        const n: usize = g.n();
        const halves: u16 = @intCast(g.k2());
        const kind = nax.FastKind.from(.mul1, halves) orelse return error.UnsupportedHy4Exl3Width;
        const bytes = try nax.repackedBytes(k, n, .{ .halves = halves });
        const source = w.projection.parts.trellis.bytes;
        if (source.len != bytes or w.n == 0 or w.n > n) return error.BadHy4Trellis;
        const trellis = try owner.alloc(bytes);
        repack(source, trellis.slice(u8, bytes), k / 16, n / 32, bytes / (k / 16) / (n / 32));
        return .{
            .m = .{
                .trellis = .{ .buffer = trellis },
                .suh = .{ .buffer = try owner.upload(w.projection.parts.suh.bytes) },
                .svh = .{ .buffer = try owner.upload(w.projection.parts.svh.bytes) },
                .k = k,
                .n = n,
                .width = .{ .halves = halves },
            },
            .kind = kind,
            .n = @intCast(w.n),
        };
    }
};

/// tf_exl3_repack_k on the host: [k tiles][n pairs] to [n pairs][k tiles], a pair being two neighbouring tiles.
fn repack(source: []const u8, out: []u8, k_tiles: usize, pairs: usize, pair_bytes: usize) void {
    for (0..pairs) |p| for (0..k_tiles) |t| {
        const from = (t * pairs + p) * pair_bytes;
        const to = (p * k_tiles + t) * pair_bytes;
        @memcpy(out[to..][0..pair_bytes], source[from..][0..pair_bytes]);
    };
}

/// One projection of a call and where its rows go, `m.n` elements apart.
pub const Out = struct { w: Matrix, y: View };

pub const Kernels = struct {
    rotate: x3.Pipelines,
    units: nax.Pipelines,
    split: mtl.Pipeline,
    scratch: mtl.Buffer,
    padded: mtl.Buffer,

    pub fn load(device: mtl.Device) !Kernels {
        return loadWith(device, scratch_bytes);
    }

    pub fn loadWith(device: mtl.Device, bytes: usize) !Kernels {
        if (!device.tensorUnits()) return error.Hy4Exl3DenseNeedsTensorUnits;
        var rotate = try x3.Pipelines.load(device);
        errdefer rotate.deinit();
        var units = try nax.Pipelines.load(device);
        errdefer units.deinit();
        const lib = try mtl.Library.fromSource(device, sources.hy4_flash_tensor_dispatch, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var split = try mtl.Pipeline.init(device, lib, "tf_hy4_qkv_split", false);
        errdefer split.deinit();
        const scratch = try device.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer scratch.deinit();
        return .{ .rotate = rotate, .units = units, .split = split, .scratch = scratch, .padded = try device.buffer(pad_bytes, mtl.ResourceOptions.shared) };
    }

    pub fn deinit(self: *Kernels) void {
        self.padded.deinit();
        self.scratch.deinit();
        self.split.deinit();
        self.units.deinit();
        self.rotate.deinit();
        self.* = undefined;
    }

    /// y = x W^T for every projection of one input. The scratch is shared: put a barrier between two calls.
    pub fn encode(self: *const Kernels, e: mtl.ComputeEncoder, x: View, outs: []const Out, rows: usize) !void {
        if (outs.len == 0 or outs.len > most_outs or rows == 0) return error.BadHy4Exl3Call;
        var per_row: usize = 0;
        for (outs) |o| per_row += o.w.m.k * 2 + o.w.m.n * 4;
        const fit = self.scratch.length() / per_row;
        const most = if (rows <= fit) rows else fit / tile_rows * tile_rows;
        if (most == 0) return error.ShortHy4Scratch;
        var at: usize = 0;
        while (at < rows) : (at += most) {
            if (at != 0) e.barrier();
            try self.pass(e, x, outs, at, @min(most, rows - at));
        }
    }

    fn pass(self: *const Kernels, e: mtl.ComputeEncoder, x: View, outs: []const Out, first: usize, rows: usize) !void {
        var rotated: [most_outs]View = undefined;
        var sums: [most_outs]View = undefined;
        var end: usize = 0;
        for (outs, 0..) |o, i| {
            rotated[i] = .{ .buffer = self.scratch, .offset = end };
            end += try x3.rotatedBytes(o.w.m.k, rows);
            sums[i] = .{ .buffer = self.scratch, .offset = end };
            end += try nax.sumsBytes(o.w.m.n, rows);
        }
        if (end > self.scratch.length()) return error.ShortHy4Scratch;
        for (outs, 0..) |o, i| {
            const k = o.w.m.k;
            try nax.encodeRotateIn(&self.rotate, e, o.w.m, .{ .buffer = x.buffer, .offset = x.offset + first * k * 2 }, rotated[i], span(o.w.m, rows));
        }
        e.barrier();
        for (outs, 0..) |o, i| {
            const m = o.w.m;
            var at: usize = 0;
            while (at < rows) : (at += tile_rows) {
                const from: View = .{ .buffer = self.scratch, .offset = rotated[i].offset + at * m.k * 2 };
                const to: View = .{ .buffer = self.scratch, .offset = sums[i].offset + at * m.n * 4 };
                try self.units.encodeMatmul(e, m, o.w.kind, m.trellis.buffer, m.trellis.offset, from, to, @min(tile_rows, rows - at));
            }
        }
        e.barrier();
        for (outs, 0..) |o, i| {
            const n = o.w.m.n;
            try nax.encodeRotateOut(&self.rotate, e, o.w.m, sums[i], .{ .buffer = o.y.buffer, .offset = o.y.offset + first * n * 2 }, span(o.w.m, rows));
        }
    }

    /// Where `rows` rows of a padded projection land before their trim; null past a prompt chunk.
    pub fn pad(self: *const Kernels, rows: usize, stored: usize) ?View {
        return if (rows * stored * 2 <= self.padded.length()) .{ .buffer = self.padded } else null;
    }

    /// The first `n` of each row's `stored` columns, packed: kv_a keeps 576 of the 640 its tiles fill.
    pub fn trim(self: *const Kernels, e: mtl.ComputeEncoder, from: View, to: View, rows: usize, n: u32, stored: u32) void {
        e.setPipeline(self.split);
        for ([_]View{ from, to, to, to }, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
        // Metal's uint3 has the same 16-byte ABI as uint4
        e.setValue([4]u32{ n, stored - n, 0, 0 }, 4);
        e.dispatchThreads(mtl.Size.of(n, rows, 1), mtl.Size.of(128, 1, 1));
    }
};

fn span(m: x3.Matrix, rows: usize) x3.Rows {
    return .{ .count = rows, .x_stride = m.k, .y_stride = m.n };
}
