//! GLM-5.4's looped-layer MLA kernels on CUDA: their own image, its entries and launches checked by shape.
const std = @import("std");
const cuda = @import("cuda");
const mla = @import("cuda_loop_mla.zig");

const available = @import("kernel_options").with_kernels;

fn Blob(comptime name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(name).*;
    };
}

/// The embedded glm_loop_mla fatbin, outside the pinned cuda/kernels.zig; empty in host-only builds.
pub const image: []const u8 = if (available) &Blob("fatbin_glm_loop_mla").bytes else &.{};

/// The served attend and its two planted controls (keys visited backwards; each weight rounded through bf16).
pub const Attend = enum(u2) { serve, control_order, control_pbf16 };

const attend_names = [_][:0]const u8{ "tf_glm_loop_mla_attend", "tf_glm_loop_mla_attend_ctl_order", "tf_glm_loop_mla_attend_ctl_pbf16" };

/// Device addresses of one launch's buffers, laid out as cuda_loop_mla.Inputs describes them.
pub const Buffers = struct { q_lat: u64, q_rope: u64, rows: u64, keys: u64, nkeys: u64, full: u64, ring: u64, partial: u64, out: u64 };

pub const Kernels = struct {
    mod: cuda.Module,
    attend: [attend_names.len]cuda.Function,
    merge: cuda.Function,
    ring_put: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (image.len == 0) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        var k: Kernels = .{ .mod = mod, .attend = undefined, .merge = try mod.function("tf_glm_loop_mla_merge"), .ring_put = try mod.function("tf_glm_loop_ring_put") };
        for (&k.attend, attend_names) |*f, name| f.* = try mod.function(name);
        return k;
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }

    /// One layer run's attention for `sh.rows` rows: every split, then the merge into `b.out` (f32 latents).
    pub fn attendMerge(k: *const Kernels, s: cuda.Stream, sh: mla.Shape, b: Buffers, which: Attend) !void {
        try sh.check();
        var a: cuda.Args = .{};
        for ([_]u64{ b.q_lat, b.q_rope, b.rows, b.keys, b.nkeys, b.full, b.ring, b.partial }) |v| a.add(v);
        for ([_]u32{ sh.heads, sh.max_ctx, sh.ring_cap, sh.window, sh.topk }) |v| a.add(v);
        a.add(sh.scale);
        const g = sh.attendGrid();
        try cuda.launch.launch(k.attend[@backingInt(which)], .{ .grid = .{ .x = g.x, .y = g.y, .z = g.z }, .block = .{ .x = mla.attend_threads } }, s, &a);
        var m: cuda.Args = .{};
        m.add(b.partial);
        m.add(b.out);
        m.add(sh.heads);
        m.add(@as(i32, @intFromBool(sh.dual)));
        const mg = sh.mergeGrid();
        try cuda.launch.launch(k.merge, .{ .grid = .{ .x = mg.x, .y = mg.y, .z = 1 }, .block = .{ .x = mla.merge_threads } }, s, &m);
    }

    /// A later pass's `rows` new bf16 key rows (`src`) into their ring entries; `ring_cap` from the plan.
    pub fn ringPut(k: *const Kernels, s: cuda.Stream, src: u64, rows_meta: u64, ring: u64, rows: u32, window: u32, ring_cap: u32) !void {
        if (rows == 0 or ring_cap < window or ring_cap - window < rows) return error.RingLapsChunk;
        var a: cuda.Args = .{};
        for ([_]u64{ src, rows_meta, ring }) |v| a.add(v);
        a.add(ring_cap);
        try cuda.launch.launch(k.ring_put, .{ .grid = .{ .x = rows }, .block = .{ .x = mla.ring_threads } }, s, &a);
    }
};

test "GLM-5.4 CUDA loop kernels: host-only builds hold no image and refuse to load" {
    if (available) return;
    try std.testing.expectEqual(@as(usize, 0), image.len);
    std.testing.refAllDecls(Kernels);
}
