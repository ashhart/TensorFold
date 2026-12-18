//! Shared launches and block sums for the Nemotron 3.5 Decision contract fixtures.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("core").contract.spec;
const g = @import("core").contract.gates;
pub const Rig = @import("contract_rig.zig").Rig;
pub const gm = @import("nemotron").glue_math;
pub const fam = @import("nemotron_decision");
pub const nd = fam.kernels;

/// The model's widths: hidden 4096, ffn 14336, 32 query and 8 key heads of 128.
pub const hidden = 4096;
pub const ffn = 14336;
pub const heads = 32;
pub const kv_heads = 8;
pub const head_dim = 128;
pub const eps: f32 = 1e-5;
pub const threads = 256;

/// Release both the device allocations and the host arena after each kernel's gates.
pub fn hooks(comptime T: type) g.VTable {
    const H = struct {
        fn release(ctx: *anyopaque) void {
            const self: *T = @ptrCast(@alignCast(ctx));
            self.rig.finishGates();
            _ = self.arena.reset(.free_all);
        }
    };
    var vt = g.hooks(T);
    vt.release = H.release;
    return vt;
}

pub fn launch(rig: *Rig, f: cuda.Function, gx: usize, gy: usize, smem: u32, values: anytype) !void {
    var args: cuda.Args = .{};
    inline for (values) |v| args.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(gx), .y = @intCast(gy) }, .block = .{ .x = threads }, .shared = smem }, rig.s, &args);
    try rig.s.synchronize();
}

/// Segment and tile tables from the engine's own packer: a trunkless group of reads, or a trunk and its branches.
pub fn segments(a: std.mem.Allocator, shared: bool, rows: usize, most: usize) !struct { seg: []i32, tile: []i32 } {
    var lens: std.ArrayList(usize) = .empty;
    const trunk: usize = if (shared and rows > 1) @min(rows - 1, @max(1, most - @max(1, most / 4))) else 0;
    const room = if (trunk > 0) @max(1, most -| trunk) else most;
    const cycle = [_]usize{ room, 1, room / 2 + 1, 3, room };
    var at = trunk;
    var i: usize = 0;
    while (at < rows) : (i += 1) {
        const len = @min(rows - at, @max(1, @min(room, cycle[i % cycle.len])));
        try lens.append(a, len);
        at += len;
    }
    const toks = try a.alloc(u32, rows);
    @memset(toks, 0);
    const branches = try a.alloc([]const u32, lens.items.len);
    var off = trunk;
    for (lens.items, branches) |n, *b| {
        b.* = toks[off..][0..n];
        off += n;
    }
    const counts = try a.alloc(usize, branches.len);
    @memset(counts, 1);
    const labels = try a.alloc(u32, branches.len);
    @memset(labels, 0);
    const host = try a.alloc(i32, 11 * rows + 32);
    const groups = [_]fam.model.Group{.{ .trunk = toks[0..trunk], .branches = branches }};
    const p = try fam.model.pack(&groups, counts, labels, 1, rows, host);
    const segs = branches.len + @intFromBool(trunk > 0);
    return .{ .seg = host[p.at[2]..][0 .. 4 * segs], .tile = host[p.at[3]..][0 .. 2 * p.tiles] };
}

/// Restore an in-place destination from a guarded, immutable input before each repeat.
pub fn copy(rig: *Rig, dst: u64, src: u64, bytes: usize) !void {
    const buffer: cuda.DeviceBuffer = .{ .d = rig.gpu.d, .ptr = dst, .len = bytes, .borrowed = true };
    try buffer.copyFrom(0, src, bytes, rig.s.handle);
}

pub fn val(b: u16) f32 {
    return c.fromBf16(b);
}

pub fn rbf(x: f32) f32 {
    return gm.rbf(x);
}

/// A block of 256 threads' fp32 values as tf_common::block_sum_serial sums them: butterflies, then 0 plus each warp.
pub fn blockSum(v: *[threads]f32) f32 {
    var o: usize = 16;
    while (o > 0) : (o >>= 1) {
        var w: usize = 0;
        while (w < threads) : (w += 32) {
            var next: [32]f32 = undefined;
            for (0..32) |l| next[l] = v[w + l] + v[w + (l ^ o)];
            @memcpy(v[w..][0..32], &next);
        }
    }
    var s: f32 = 0;
    var w: usize = 0;
    while (w < threads) : (w += 32) s += v[w];
    return s;
}

/// tf_common::rms_scale: 1 / sqrt(ss / width + eps), each step rounded.
pub fn rmsScale(ss: f32, width: usize, e: f32) f32 {
    return 1.0 / @sqrt(ss / @as(f32, @floatFromInt(width)) + e);
}

/// Compare a run's bytes with the emulation's, NaN payloads aside, and name the first difference.
pub fn same(got: []const u8, want: []const u8, elem: c.Elem, msg: []u8) !?[]const u8 {
    if (got.len != want.len) return "output size differs";
    const w = c.size(elem);
    var i: usize = 0;
    while (i < got.len) : (i += w) {
        if (std.mem.eql(u8, got[i..][0..w], want[i..][0..w])) continue;
        if (elem != .raw) {
            const x = c.read(elem, got, i / w);
            const y = c.read(elem, want, i / w);
            if (std.math.isNan(x) and std.math.isNan(y)) continue;
            return try std.fmt.bufPrint(msg, "element {d} is {e} where the kernel's steps give {e}", .{ i / w, x, y });
        }
        return try std.fmt.bufPrint(msg, "byte {d} is 0x{x:0>2} where the kernel's steps give 0x{x:0>2}", .{ i, got[i], want[i] });
    }
    return null;
}
