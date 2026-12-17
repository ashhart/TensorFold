//! Inkling 2's routed experts on the Intel GPU, decode path (experts.cl): the launch plan over a device (see Experts).
const std = @import("std");
pub const pack = @import("xpu_experts_pack.zig");

/// Most token rows a grouped launch takes: one mask bit and one DPAS row each (the kernels' TOK).
pub const max_rows = 8;
/// Most picks (rows x top-k) ink2_grp_rows lists: one work-group of 64, an item a pick.
pub const max_picks = 64;
/// Most picks of one row ink2_grp lists: one work-group of 16, an item a pick.
pub const max_topk = 16;
/// The words of the group list (experts.cl GRP_N, GRP_MAP)
pub const group_words = 129 + max_picks;
/// The softcaps of the activation (experts_common.h): the kernels carry them as literals.
pub const gate_cap: f32 = 4;
pub const up_cap: f32 = 25;

pub const Ptr = ?*anyopaque;

/// The geometry the kernels take as arguments: from config.json, never compiled in.
pub const Geometry = struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,

    /// A matrix's input width is a multiple of 128 (4 tiles a step, two steps in flight
    pub fn check(g: Geometry) error{Inkling2Geometry}!void {
        if (g.hidden == 0 or g.inter == 0 or g.hidden % 128 != 0 or g.inter % 128 != 0) return error.Inkling2Geometry;
        if (g.topk == 0 or g.topk > g.experts or g.topk > max_topk) return error.Inkling2Geometry;
    }

    /// Stored rows of w13 an expert (gate and up interleaved) and of w2.
    pub fn gateUpRows(g: Geometry) u32 {
        return 2 * g.inter;
    }

    /// Token rows a grouped launch takes: all the picks fit the list.
    pub fn maxRows(g: Geometry) u32 {
        return @min(max_rows, max_picks / g.topk);
    }
};

/// One weight matrix's device tensors: codes, scales and the expert factors (NVFP4; MXFP8 reads none).
pub const Matrix = struct { w: Ptr, s: Ptr, f: Ptr };

/// A layer's experts: the stored format and its two matrices.
pub const Layer = struct { nvfp4: bool, gate_up: Matrix, down: Matrix };

/// The call's working memory: the group list, the activations [group][row][inter] bf16 and the grouped down outputs.
pub const Scratch = struct { grp: Ptr, act: Ptr, down: Ptr };

/// `p` moved `bytes` on.
pub fn at(p: Ptr, bytes: usize) Ptr {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

/// Most groups of `rows` rows: a distinct expert each, never more than the picks.
fn groups(g: Geometry, rows: u32) usize {
    return @min(g.experts, rows * g.topk);
}

/// Bytes of the activations [group][row][inter] and of the grouped down outputs [group][row][hidden] of `rows` rows.
pub fn actBytes(g: Geometry, rows: u32) usize {
    return groups(g, rows) * rows * g.inter * 2;
}

pub fn downBytes(g: Geometry, rows: u32) usize {
    return groups(g, rows) * rows * g.hidden * 2;
}

/// The count word of a launch that takes its group count from the list (ink2_grp_rows writes it).
pub const own_count: u32 = 1 << 31;

/// Dev: Context, Module, Kernel, Stream; load, unload, kernel, deinit, dispatch(kernel, stream, grid, args tuple).
pub fn Experts(comptime Dev: type) type {
    return struct {
        pub const Kernels = struct {
            geometry: Geometry,
            mod: Dev.Module,
            grp: Dev.Kernel,
            grp_rows: Dev.Kernel,
            eo_scatter: Dev.Kernel,
            combine: Dev.Kernel,
            rows: Dev.Kernel,
            nv_gu: Dev.Kernel,
            nv_dn: Dev.Kernel,
            mx_gu: Dev.Kernel,
            mx_dn: Dev.Kernel,

            pub fn load(ctx: *const Dev.Context, image: []const u8, geometry: Geometry) !Kernels {
                try geometry.check();
                if (image.len == 0) return error.BuiltWithoutKernels;
                var mod = try Dev.load(ctx, image);
                errdefer Dev.unload(&mod);
                var k: Kernels = undefined;
                k.geometry = geometry;
                k.mod = mod;
                var made: usize = 0;
                errdefer inline for (names, 0..) |name, i| if (i < made) Dev.deinit(&@field(k, name[0]));
                inline for (names) |name| {
                    @field(k, name[0]) = try Dev.kernel(mod, name[1], .{ name[2], 1, 1 });
                    made += 1;
                }
                return k;
            }

            pub fn unload(k: *Kernels) void {
                inline for (names) |name| Dev.deinit(&@field(k, name[0]));
                Dev.unload(&k.mod);
                k.* = undefined;
            }
        };

        const names = .{
            .{ "grp", "ink2_grp", 16 },
            .{ "grp_rows", "ink2_grp_rows", 64 },
            .{ "eo_scatter", "ink2_eo_scatter", 64 },
            .{ "combine", "ink2_exp_combine", 64 },
            .{ "rows", "ink2_exp_rows", 64 },
            .{ "nv_gu", "ink2_nvfp4_gate_up", 64 },
            .{ "nv_dn", "ink2_nvfp4_down", 64 },
            .{ "mx_gu", "ink2_mxfp8_gate_up", 64 },
            .{ "mx_dn", "ink2_mxfp8_down", 64 },
        };

        /// The gate_up launch: SwiGLU (epi 1) or the raw sums (epi 0) of `rows` token rows over the `count` groups of
        pub fn gateUp(k: *const Kernels, s: Dev.Stream, l: Layer, grp: Ptr, x: Ptr, out: Ptr, epi: u32, rows: u32, count: u32) !void {
            const g = k.geometry;
            const kern = if (l.nvfp4) k.nv_gu else k.mx_gu;
            try Dev.dispatch(kern, s, .{ pack.decode_groups, 1, 1 }, .{
                l.gate_up.w, l.gate_up.s, l.gate_up.f, grp, x, out, epi, rows, count, g.hidden, g.gateUpRows(),
            });
        }

        /// The down launch: bf16 (epi 1) or fp32 (epi 0) outputs, [group][row][hidden], from the activations.
        pub fn down(k: *const Kernels, s: Dev.Stream, l: Layer, grp: Ptr, act: Ptr, out: Ptr, epi: u32, rows: u32, count: u32) !void {
            const g = k.geometry;
            const kern = if (l.nvfp4) k.nv_dn else k.mx_dn;
            try Dev.dispatch(kern, s, .{ pack.decode_groups, 1, 1 }, .{
                l.down.w, l.down.s, l.down.f, grp, act, out, epi, rows, count, g.inter, g.hidden,
            });
        }

        /// The routed experts of `rows` rows (at most `maxRows`) as bf16 [row][k][hidden] into `eo`
        pub fn decode(k: *const Kernels, s: Dev.Stream, l: Layer, sc: Scratch, pick: Ptr, x: Ptr, eo: Ptr, rows: u32) !void {
            const g = k.geometry;
            if (rows == 0 or rows > g.maxRows()) return error.Inkling2Rows;
            if (rows == 1) {
                try Dev.dispatch(k.grp, s, .{ 1, 1, 1 }, .{ pick, sc.grp, @as(i32, @intCast(g.topk)) });
                try gateUp(k, s, l, sc.grp, x, sc.act, 1, 1, g.topk);
                return down(k, s, l, sc.grp, sc.act, eo, 1, 1, g.topk);
            }
            const picks = rows * g.topk;
            try Dev.dispatch(k.grp_rows, s, .{ 1, 1, 1 }, .{ pick, sc.grp, @as(i32, @intCast(picks)), @as(i32, @intCast(g.topk)) });
            try gateUp(k, s, l, sc.grp, x, sc.act, 1, rows, own_count);
            try down(k, s, l, sc.grp, sc.act, sc.down, 1, rows, own_count);
            try Dev.dispatch(k.eo_scatter, s, .{ (g.hidden + 63) / 64, picks, 1 }, .{
                sc.down, eo, sc.grp, @as(i32, @intCast(rows)), @as(i32, @intCast(g.hidden)), @as(i32, @intCast(g.topk)),
            });
        }

        /// A window's rows regathered: `dst` row g is `src` row `idx[g]`, `count` rows of `c` bf16 (a multiple of 8).
        pub fn gather(k: *const Kernels, s: Dev.Stream, src: Ptr, idx: Ptr, dst: Ptr, count: u32, c: u32) !void {
            try Dev.dispatch(k.rows, s, .{ (c / 8 + 63) / 64, count, 1 }, .{ src, idx, dst, @as(i32, @intCast(c / 8)) });
        }

        /// The rows' expert sums, bf16 [row][hidden]
        pub fn combine(k: *const Kernels, s: Dev.Stream, eo: Ptr, ew: Ptr, out: Ptr, rows: u32) !void {
            const g = k.geometry;
            try Dev.dispatch(k.combine, s, .{ (g.hidden + 63) / 64, rows, 1 }, .{ eo, ew, out, @as(i32, @intCast(g.topk)), @as(i32, @intCast(g.hidden)) });
        }
    };
}

pub const prompt = @import("xpu_experts_prompt.zig");

test {
    _ = pack;
    _ = prompt;
}
