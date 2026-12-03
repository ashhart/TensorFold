//! AGX Thor (sm_110): Flash Next's prompt GEMMs that production's thor_dense path runs on cuBLAS (each layer's GDN and
//! attention projections, n-gram key and value, shared expert and hyper-connection up projections, and the final mixer's
//! up) take cuda.thor_lane in prompt passes. Hyper-connection down projections and the MTP head stay on qmmf.cu.
//! Attached once at load, after the layers: every plan is built and every cuBLASLt kernel loaded then.
//! On by default on cc 11.0 (TF_THOR_LANE=0 keeps qmmf.cu); any other GPU: nothing.
const std = @import("std");
const cuda = @import("cuda");
const load = @import("cuda_prompt_load.zig");
const wt = @import("cuda_prompt_wt.zig");

const Q4 = wt.Q4;

/// The marked faces of one layer, in production's order (hc down omitted on purpose).
fn faces(l: *const load.Layer, out: *[9]?*const Q4) []const ?*const Q4 {
    out.* = @splat(null);
    out[0] = &l.attn_hc.up;
    out[1] = &l.mlp_hc.up;
    out[2] = &l.proj;
    out[3] = &l.out;
    out[4] = &l.key;
    out[5] = &l.val;
    if (l.native_experts) |*e| for (&e.shared, 0..) |*q, i| {
        out[6 + i] = q;
    };
    return out[0..];
}

/// Loads the lane (null: nothing to do), marks and prepares the faces, and hands it to `lane`.
pub fn attach(gpa: std.mem.Allocator, io: std.Io, lane: *cuda.qmmf.Lane, d: *const cuda.Driver, stream: cuda.Stream, layers: []const load.Layer, mixer: *const wt.HcW) !void {
    const t = (try cuda.thor_lane.Thor.load(d)) orelse return;
    errdefer t.unload();
    const began = std.Io.Clock.awake.now(io).toNanoseconds();
    var list: std.ArrayList(*const Q4) = .empty;
    defer list.deinit(gpa);
    var buf: [9]?*const Q4 = undefined;
    for (layers) |*l| for (faces(l, &buf)) |q| if (q) |p| if (p.native != null) try list.append(gpa, p);
    if (mixer.up.native != null) try list.append(gpa, &mixer.up);
    var kmax: usize = 0;
    var nmax: usize = 0;
    for (list.items) |p| {
        kmax = @max(kmax, p.native.?.k);
        nmax = @max(nmax, p.native.?.n);
    }
    const rows = t.min_rows;
    var x = try cuda.DeviceBuffer.alloc(d, @max(rows * kmax * 2, 2));
    defer x.free();
    var y = try cuda.DeviceBuffer.alloc(d, @max(rows * nmax * 4, 4));
    defer y.free();
    try d.check(d.api.cuMemsetD8Async(x.ptr, 0, x.len, stream.handle), "cuMemsetD8Async");
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(gpa);
    var marked: usize = 0;
    for (list.items) |p| {
        const w = p.native.?;
        var scales: ?[]const u8 = null;
        if (w.mode == .mxfp8) {
            try host.resize(gpa, p.s.len);
            try p.s.download(0, host.items);
            scales = host.items;
        }
        if (try t.prepare(stream, w, scales, x.ptr, y.ptr)) marked += 1;
    }
    try stream.synchronize();
    const ms = @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds() - began, 1_000_000);
    std.log.info("thor lane: {d} of {d} prompt GEMMs (production's thor_dense faces) on cuBLASLt from {d} rows, {d} kept on qmmf.cu; plans and kernels ready at load ({d} ms; {s}=0 keeps qmmf.cu)", .{ marked, list.items.len, rows, list.items.len - marked, ms, cuda.thor_lane.env });
    lane.thor = t;
}

/// AGX Thor's solo prompt rows when TF_FLASHNEXT_CHUNK_SOLO is unset: 11264 (3 passes @ 32k, 1 pass @ 8k,
/// keeping 28.1 GiB BF16 KV cold and >= 26.1 GiB pure KV even with --prompt-cache-gib 2, safely >= 25.3 GiB floor;
/// TF_FLASHNEXT_CHUNK_SOLO=16384 reaches 2 passes @ 32k with 25.7 GiB KV when prompt cache is 0).
pub const thor_chunk: usize = 11264;
pub fn defaultChunk(capability: u32) ?usize {
    return if (capability == cuda.thor_lane.capability) thor_chunk else null;
}

test "Thor's pass: 11264 rows on compute capability 11.0 only" {
    try std.testing.expectEqual(@as(?usize, 11264), defaultChunk(110));
    try std.testing.expectEqual(@as(?usize, null), defaultChunk(121));
    try std.testing.expectEqual(@as(?usize, null), defaultChunk(0));
}
