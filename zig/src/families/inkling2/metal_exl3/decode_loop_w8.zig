//! High-grid decode multi-row loop controllers (rows <= 64, <= 10.88 KB TG, 0-ULP).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const loop = @import("loop.zig");

pub const max_rows: u32 = 64;
pub const hidden: u32 = 2304;
pub const rank: u32 = 64;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const LoopArgs = extern struct {
    rows: u32,
    stride: u32,
    roles: u32,
    scratch_stride: u32,
};

pub const NormArgs = extern struct {
    rows: u32,
    roles: u32,
    scratch_stride: u32 = 0,
    pad1: u32 = 0,
};

pub const RoleItem = struct {
    h: Ref,
    m: Ref,
    down: Ref,
    forget: Ref,
    gain: Ref,
    gated: Ref,
    norm_w: Ref,
    out: Ref,
};

comptime {
    if (@sizeOf(LoopArgs) != 16 or @sizeOf(NormArgs) != 16) @compileError("LoopW8 loop/norm ABI drift");
}

pub const Pipelines = struct {
    loop_lib: mtl.Library,
    gates_w8: mtl.Pipeline,
    zeta_w8: mtl.Pipeline,
    blend_ss_w8: mtl.Pipeline,
    norm_roles_w8: mtl.Pipeline,

    pub fn loadIf(device: mtl.Device, on: bool) !?Pipelines {
        if (!on) return null;
        const p = try load(device);
        std.log.info("inkling2: high-grid decode loop controllers enabled (rows<=64)", .{});
        return p;
    }

    pub fn load(device: mtl.Device) !Pipelines {
        var loop_lib = try mtl.Library.fromSource(device, src.decode_loop_w8, mtl.CompileOptions.mlx());
        errdefer loop_lib.deinit();
        const gates_w8 = try mtl.Pipeline.init(device, loop_lib, "tf_ink2_loop_gates_w8", false);
        errdefer gates_w8.deinit();
        const zeta_w8 = try mtl.Pipeline.init(device, loop_lib, "tf_ink2_loop_zeta_w8", false);
        errdefer zeta_w8.deinit();
        const blend_ss_w8 = try mtl.Pipeline.init(device, loop_lib, "tf_ink2_loop_blend_ss_w8", false);
        errdefer blend_ss_w8.deinit();
        const norm_roles_w8 = try mtl.Pipeline.init(device, loop_lib, "tf_ink2_norm_roles_w8", false);
        errdefer norm_roles_w8.deinit();
        if (gates_w8.maxThreads() < 256 or zeta_w8.maxThreads() < 32 or
            blend_ss_w8.maxThreads() < 288 or norm_roles_w8.maxThreads() < 32)
            return error.LoopThreads;
        return .{
            .loop_lib = loop_lib,
            .gates_w8 = gates_w8,
            .zeta_w8 = zeta_w8,
            .blend_ss_w8 = blend_ss_w8,
            .norm_roles_w8 = norm_roles_w8,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.norm_roles_w8.deinit();
        p.blend_ss_w8.deinit();
        p.zeta_w8.deinit();
        p.gates_w8.deinit();
        p.loop_lib.deinit();
        p.* = undefined;
    }

    fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
        for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
    }

    /// High-grid gates -> zeta -> blend_ss (64 TGs/role, 10.88KB TG) for rows <= 64; caller runs norm.
    pub fn encodeLoopGates(
        p: *const Pipelines,
        lp: *const loop.Pipelines,
        e: mtl.ComputeEncoder,
        items: []const RoleItem,
        rows: u32,
        m_stride: u32,
    ) void {
        std.debug.assert(rows > 0 and rows <= max_rows and items.len > 0 and items.len <= 3);
        const roles: u32 = @intCast(items.len);
        const s0 = items[0];
        const s1 = if (items.len > 1) items[1] else s0;
        const s2 = if (items.len > 2) items[2] else s0;
        const norm_l = loop.normalizedRef(lp);
        const zeta_l = loop.zetaRef(lp);
        const norm_ref = Ref{ .buf = norm_l.buf, .off = norm_l.off };
        const zeta_ref = Ref{ .buf = zeta_l.buf, .off = zeta_l.off };
        const args = LoopArgs{ .rows = rows, .stride = m_stride, .roles = roles, .scratch_stride = loop.scratchStride(lp) };
        const row_tiles: u32 = (rows + 7) / 8;

        e.setPipeline(p.gates_w8);
        bind(e, &.{ s0.h, s1.h, s2.h, s0.m, s1.m, s2.m, norm_ref });
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(rows, 1, roles), mtl.Size.of(256, 1, 1));
        e.barrier();

        e.setPipeline(p.zeta_w8);
        bind(e, &.{ norm_ref, s0.down, s1.down, s2.down, zeta_ref });
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(rank, row_tiles, roles), mtl.Size.of(32, 1, 1));
        e.barrier();

        e.setPipeline(p.blend_ss_w8);
        bind(e, &.{ s0.h, s1.h, s2.h, s0.m, s1.m, s2.m, zeta_ref, s0.forget, s1.forget, s2.forget, s0.gain, s1.gain, s2.gain, s0.gated, s1.gated, s2.gated, norm_ref });
        e.setValue(args, 17);
        e.dispatchGroups(mtl.Size.of(64, row_tiles, roles), mtl.Size.of(288, 1, 1));
    }

    /// High-grid zeta -> blend_ss -> norm across 1..3 roles after normalized is populated (rows <= 64).
    pub fn encodeLoopAfterGates(
        p: *const Pipelines,
        lp: *const loop.Pipelines,
        e: mtl.ComputeEncoder,
        items: []const RoleItem,
        rows: u32,
        m_stride: u32,
    ) void {
        std.debug.assert(rows > 0 and rows <= max_rows and items.len > 0 and items.len <= 3);
        const roles: u32 = @intCast(items.len);
        const s0 = items[0];
        const s1 = if (items.len > 1) items[1] else s0;
        const s2 = if (items.len > 2) items[2] else s0;
        const norm_l = loop.normalizedRef(lp);
        const zeta_l = loop.zetaRef(lp);
        const norm_ref = Ref{ .buf = norm_l.buf, .off = norm_l.off };
        const zeta_ref = Ref{ .buf = zeta_l.buf, .off = zeta_l.off };
        const s_stride = loop.scratchStride(lp);
        const args = LoopArgs{ .rows = rows, .stride = m_stride, .roles = roles, .scratch_stride = s_stride };
        const row_tiles: u32 = (rows + 7) / 8;
        e.setPipeline(p.zeta_w8);
        bind(e, &.{ norm_ref, s0.down, s1.down, s2.down, zeta_ref });
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(rank, row_tiles, roles), mtl.Size.of(32, 1, 1));
        e.barrier();
        e.setPipeline(p.blend_ss_w8);
        bind(e, &.{ s0.h, s1.h, s2.h, s0.m, s1.m, s2.m, zeta_ref, s0.forget, s1.forget, s2.forget, s0.gain, s1.gain, s2.gain, s0.gated, s1.gated, s2.gated, norm_ref });
        e.setValue(args, 17);
        e.dispatchGroups(mtl.Size.of(64, row_tiles, roles), mtl.Size.of(288, 1, 1));
        e.barrier();
        e.setPipeline(p.norm_roles_w8);
        bind(e, &.{ s0.gated, s1.gated, s2.gated, s0.norm_w, s1.norm_w, s2.norm_w, s0.out, s1.out, s2.out, norm_ref });
        e.setValue(NormArgs{ .rows = rows, .roles = roles, .scratch_stride = s_stride }, 10);
        e.dispatchGroups(mtl.Size.of(18, rows, roles), mtl.Size.of(32, 1, 1));
    }

    /// High-grid gates -> zeta -> blend_ss -> norm across 1..3 roles for rows <= 64.
    pub fn encodeLoopRoles(
        p: *const Pipelines,
        lp: *const loop.Pipelines,
        e: mtl.ComputeEncoder,
        items: []const RoleItem,
        rows: u32,
        m_stride: u32,
    ) void {
        p.encodeLoopGates(lp, e, items, rows, m_stride);
        e.barrier();
        const roles: u32 = @intCast(items.len);
        const s0 = items[0];
        const s1 = if (items.len > 1) items[1] else s0;
        const s2 = if (items.len > 2) items[2] else s0;
        const norm_l = loop.normalizedRef(lp);
        const norm_ref = Ref{ .buf = norm_l.buf, .off = norm_l.off };
        e.setPipeline(p.norm_roles_w8);
        bind(e, &.{ s0.gated, s1.gated, s2.gated, s0.norm_w, s1.norm_w, s2.norm_w, s0.out, s1.out, s2.out, norm_ref });
        e.setValue(NormArgs{ .rows = rows, .roles = roles, .scratch_stride = loop.scratchStride(lp) }, 10);
        e.dispatchGroups(mtl.Size.of(18, rows, roles), mtl.Size.of(32, 1, 1));
    }
};
