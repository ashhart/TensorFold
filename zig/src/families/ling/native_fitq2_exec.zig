//! FITQ 2.0 Metal 3.2 and Metal 4 NAX pipeline compilation, scratch layout, and fail-closed dispatch.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");
const types = @import("native_kernels_types.zig");
const fitq2 = @import("native_fitq2.zig");

const Ref = types.Ref;

pub const RotArgs = extern struct { rows: u32, K: u32, rot_in: u32, x_stride: u32 };
pub const PackArgs = extern struct { rows: u32, topk: u32, experts: u32, max_active: u32 };
pub const MoeArgs = extern struct { num_jobs: u32, hidden: u32, inter: u32, topk: u32, limit: f32 = 0, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
pub const MoeCombArgs = extern struct { rows: u32, hidden: u32, topk: u32, has_shared: u32, num_experts: u32 };

comptime {
    std.debug.assert(@sizeOf(RotArgs) == 16);
    std.debug.assert(@sizeOf(PackArgs) == 16);
    std.debug.assert(@sizeOf(MoeArgs) == 32);
    std.debug.assert(@sizeOf(MoeCombArgs) == 20);
}

pub const Scratch = struct {
    x_rot: Ref,
    act_rot: Ref,
    jobs: Ref,
    pairs: Ref,
    part: Ref,
};

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

/// Fail-closed host bounds and geometry validation before any FITQ 2.0 GPU dispatch.
pub fn validDispatch(rows_n: u32, hidden: u32, inter: u32, num_experts: u32, top_k: u32, rot_in: u16, has_slab0: bool) bool {
    if (!has_slab0) return false;
    if (rows_n == 0 or hidden == 0 or inter == 0 or num_experts == 0 or num_experts > 512 or top_k == 0) return false;
    if ((hidden % 128) != 0 or (inter % 128) != 0) return false;
    if (rot_in != 1 and rot_in != 128 and rot_in != 256 and rot_in != 512) return false;
    if ((hidden % rot_in) != 0) return false;
    const pairs = @as(u64, rows_n) * top_k;
    if (pairs == 0 or pairs > 65535) return false;
    return true;
}

pub fn scratchBytes(rows_pad: usize, hidden: usize, inter: usize, experts: usize, topk: usize) usize {
    const p = rows_pad * topk;
    const jobs_b = align16(@min(p, experts) * @sizeOf(fitq2.MoeJob));
    const part_b = align16(p * @max(inter * 2, hidden) * 4);
    return align16(rows_pad * hidden * 2) + align16(p * inter * 2) + jobs_b + align16(p * 4) + part_b + 256;
}

pub fn scratchSlice(b: mtl.Buffer, rows_n: u32, hidden: u32, inter: u32, experts: u32, topk: u32) Scratch {
    const p: usize = @as(usize, rows_n) * topk;
    const x_rot_b = align16(@as(usize, rows_n) * hidden * 2);
    const act_off = x_rot_b;
    const jobs_off = act_off + align16(p * inter * 2);
    const pairs_off = jobs_off + align16(@min(p, @as(usize, experts)) * @sizeOf(fitq2.MoeJob));
    const part_off = pairs_off + align16(p * 4);
    return .{
        .x_rot = .{ .buf = b, .off = 0 },
        .act_rot = .{ .buf = b, .off = act_off },
        .jobs = .{ .buf = b, .off = jobs_off },
        .pairs = .{ .buf = b, .off = pairs_off },
        .part = .{ .buf = b, .off = part_off },
    };
}

pub const Pipes = struct {
    rot_in: mtl.Pipeline,
    moe_pack: mtl.Pipeline,
    moe_gu_r1_c7: mtl.Pipeline,
    moe_gu_m4_c7: mtl.Pipeline,
    moe_gu_r1_any: mtl.Pipeline,
    moe_gu_m4_any: mtl.Pipeline,
    moe_gu_epilogue: mtl.Pipeline,
    moe_dn_r1_c7: mtl.Pipeline,
    moe_dn_m4_c7: mtl.Pipeline,
    moe_dn_r1_any: mtl.Pipeline,
    moe_dn_m4_any: mtl.Pipeline,
    moe_down_combine: mtl.Pipeline,
    nax_gu_c7: ?mtl.Pipeline = null,
    nax_gu_any: ?mtl.Pipeline = null,
    nax_dn_c7: ?mtl.Pipeline = null,
    nax_dn_any: ?mtl.Pipeline = null,

    pub fn init(device: mtl.Device, metal4_kernels: bool) !Pipes {
        const use_m4 = metal4_kernels and device.tensorUnits();
        const lib = try mtl.Library.fromSource(device, sources.moe_fitq2, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const rot_in = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_rot_in_bf16", false);
        errdefer rot_in.deinit();
        const moe_pack = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_pack", false);
        errdefer moe_pack.deinit();
        const moe_gu_r1_c7 = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_gu_r1_c7", false);
        errdefer moe_gu_r1_c7.deinit();
        const moe_gu_m4_c7 = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_gu_m4_c7", false);
        errdefer moe_gu_m4_c7.deinit();
        const moe_gu_r1_any = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_gu_r1_any", false);
        errdefer moe_gu_r1_any.deinit();
        const moe_gu_m4_any = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_gu_m4_any", false);
        errdefer moe_gu_m4_any.deinit();
        const moe_gu_epilogue = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_gu_epilogue", false);
        errdefer moe_gu_epilogue.deinit();
        const moe_dn_r1_c7 = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_dn_r1_c7", false);
        errdefer moe_dn_r1_c7.deinit();
        const moe_dn_m4_c7 = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_dn_m4_c7", false);
        errdefer moe_dn_m4_c7.deinit();
        const moe_dn_r1_any = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_dn_r1_any", false);
        errdefer moe_dn_r1_any.deinit();
        const moe_dn_m4_any = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_dn_m4_any", false);
        errdefer moe_dn_m4_any.deinit();
        const moe_down_combine = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_moe_down_combine", false);
        errdefer moe_down_combine.deinit();

        return .{
            .rot_in = rot_in,
            .moe_pack = moe_pack,
            .moe_gu_r1_c7 = moe_gu_r1_c7,
            .moe_gu_m4_c7 = moe_gu_m4_c7,
            .moe_gu_r1_any = moe_gu_r1_any,
            .moe_gu_m4_any = moe_gu_m4_any,
            .moe_gu_epilogue = moe_gu_epilogue,
            .moe_dn_r1_c7 = moe_dn_r1_c7,
            .moe_dn_m4_c7 = moe_dn_m4_c7,
            .moe_dn_r1_any = moe_dn_r1_any,
            .moe_dn_m4_any = moe_dn_m4_any,
            .moe_down_combine = moe_down_combine,
            .nax_gu_c7 = if (use_m4) mtl.Pipeline.initOptional(device, lib, "tf_ling_nax_fitq2_moe_gu_part_c7", false) catch null else null,
            .nax_gu_any = if (use_m4) mtl.Pipeline.initOptional(device, lib, "tf_ling_nax_fitq2_moe_gu_part_any", false) catch null else null,
            .nax_dn_c7 = if (use_m4) mtl.Pipeline.initOptional(device, lib, "tf_ling_nax_fitq2_moe_dn_part_c7", false) catch null else null,
            .nax_dn_any = if (use_m4) mtl.Pipeline.initOptional(device, lib, "tf_ling_nax_fitq2_moe_dn_part_any", false) catch null else null,
        };
    }

    pub fn deinit(p: *Pipes) void {
        if (p.nax_dn_any) |*x| x.deinit();
        if (p.nax_dn_c7) |*x| x.deinit();
        if (p.nax_gu_any) |*x| x.deinit();
        if (p.nax_gu_c7) |*x| x.deinit();
        inline for (.{
            "moe_down_combine", "moe_dn_m4_any",   "moe_dn_r1_any", "moe_dn_m4_c7",
            "moe_dn_r1_c7",     "moe_gu_epilogue", "moe_gu_m4_any", "moe_gu_r1_any",
            "moe_gu_m4_c7",     "moe_gu_r1_c7",    "moe_pack",      "rot_in",
        }) |f| @field(p, f).deinit();
    }

    pub fn encode(
        p: *const Pipes,
        e: anytype,
        x: Ref,
        fq: fitq2.LayerExperts,
        picks: Ref,
        weights: Ref,
        shared: Ref,
        out: Ref,
        sc: Scratch,
        rows_n: u32,
        hidden: u32,
        inter: u32,
        num_experts: u32,
        top_k: u32,
        has_shared: bool,
        limit: f32,
    ) void {
        if (!validDispatch(rows_n, hidden, inter, num_experts, top_k, fq.rot_in, fq.bufs[0] != null)) return;
        const fb = fq.bufs[0].?;
        const pairs_u64 = @as(u64, rows_n) * top_k;
        const max_act: u32 = @min(num_experts, @as(u32, @intCast(pairs_u64)));
        const gu_si = fq.gu_sign_in orelse sc.x_rot;
        const dn_si = fq.down_sign_in orelse sc.act_rot;
        const pinned_jobs = Ref{ .buf = fq.jobs_buf };

        e.setPipeline(p.rot_in);
        bind(e, .{ x, gu_si, sc.x_rot });
        e.setValue(RotArgs{ .rows = rows_n, .K = hidden, .rot_in = fq.rot_in, .x_stride = hidden }, 3);
        e.dispatchGroups(mtl.Size.of(hidden / fq.rot_in, rows_n, 1), mtl.Size.of(128, 1, 1));

        e.setPipeline(p.moe_pack);
        bind(e, .{ picks, pinned_jobs, sc.jobs, sc.pairs });
        e.setValue(PackArgs{ .rows = rows_n, .topk = top_k, .experts = num_experts, .max_active = max_act }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        const args = MoeArgs{ .num_jobs = max_act, .hidden = hidden, .inter = inter, .topk = top_k, .limit = limit };
        const use_nax = rows_n > 16 and pairs_u64 >= @as(u64, max_act) * 2 and
            p.nax_gu_c7 != null and p.nax_gu_any != null and p.nax_dn_c7 != null and p.nax_dn_any != null;

        const gu_pipe = if (use_nax)
            (if (fq.guPureC7()) p.nax_gu_c7.? else p.nax_gu_any.?)
        else if (rows_n == 1)
            (if (fq.guPureC7()) p.moe_gu_r1_c7 else p.moe_gu_r1_any)
        else
            (if (fq.guPureC7()) p.moe_gu_m4_c7 else p.moe_gu_m4_any);
        e.setPipeline(gu_pipe);
        bind(e, .{ sc.x_rot, sc.jobs, sc.pairs, sc.part });
        e.setValue(args, 4);
        for (0..fitq2.max_slabs) |i| e.setBuffer(fq.bufs[i] orelse fb, 0, 8 + i);
        e.dispatchGroups(mtl.Size.of(if (use_nax) inter / 64 else inter / 32, max_act, 2), mtl.Size.of(if (use_nax) 128 else 256, 1, 1));
        e.barrier();

        e.setPipeline(p.moe_gu_epilogue);
        bind(e, .{ sc.part, sc.jobs, sc.pairs, sc.act_rot, dn_si });
        e.setValue(args, 5);
        for (0..fitq2.max_slabs) |i| e.setBuffer(fq.bufs[i] orelse fb, 0, 8 + i);
        e.dispatchGroups(mtl.Size.of(inter / 128, max_act, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        const dn_pipe = if (use_nax)
            (if (fq.dnPureC7()) p.nax_dn_c7.? else p.nax_dn_any.?)
        else if (rows_n == 1)
            (if (fq.dnPureC7()) p.moe_dn_r1_c7 else p.moe_dn_r1_any)
        else
            (if (fq.dnPureC7()) p.moe_dn_m4_c7 else p.moe_dn_m4_any);
        e.setPipeline(dn_pipe);
        bind(e, .{ sc.act_rot, sc.jobs, sc.pairs, sc.part });
        e.setValue(args, 4);
        for (0..fitq2.max_slabs) |i| e.setBuffer(fq.bufs[i] orelse fb, 0, 8 + i);
        e.dispatchGroups(mtl.Size.of(if (use_nax) hidden / 64 else hidden / 32, max_act, 1), mtl.Size.of(if (use_nax) 128 else 256, 1, 1));
        e.barrier();

        e.setPipeline(p.moe_down_combine);
        bind(e, .{ sc.part, picks, weights, pinned_jobs, shared, out });
        e.setValue(MoeCombArgs{ .rows = rows_n, .hidden = hidden, .topk = top_k, .has_shared = @intFromBool(has_shared), .num_experts = num_experts }, 6);
        for (0..fitq2.max_slabs) |i| e.setBuffer(fq.bufs[i] orelse fb, 0, 8 + i);
        e.dispatchGroups(mtl.Size.of(hidden / 128, rows_n, 1), mtl.Size.of(128, 1, 1));
    }
};

fn bind(e: anytype, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

test "FITQ2 host dispatch validation refuses malformed shapes and dispatches zero kernels" {
    const t = std.testing;
    try t.expect(validDispatch(1, 4096, 1280, 512, 8, 128, true));
    try t.expect(validDispatch(64, 4096, 1280, 512, 8, 256, true));
    try t.expect(!validDispatch(1, 4096, 1280, 512, 8, 128, false));
    try t.expect(!validDispatch(0, 4096, 1280, 512, 8, 128, true));
    try t.expect(!validDispatch(1, 4090, 1280, 512, 8, 128, true));
    try t.expect(!validDispatch(1, 4096, 1200, 512, 8, 128, true));
    try t.expect(!validDispatch(1, 4096, 1280, 0, 8, 128, true));
    try t.expect(!validDispatch(1, 4096, 1280, 513, 8, 128, true));
    try t.expect(!validDispatch(1, 4096, 1280, 512, 0, 128, true));
    try t.expect(!validDispatch(1, 4096, 1280, 512, 8, 0, true));
    try t.expect(!validDispatch(1, 4096, 1280, 512, 8, 64, true));
    try t.expect(!validDispatch(8192, 4096, 1280, 512, 8, 128, true));

    const MockEnc = struct {
        dispatches: usize = 0,
        pub fn setPipeline(_: *@This(), _: mtl.Pipeline) void {}
        pub fn setBuffer(_: *@This(), _: mtl.Buffer, _: usize, _: usize) void {}
        pub fn setValue(_: *@This(), _: anytype, _: usize) void {}
        pub fn barrier(_: *@This()) void {}
        pub fn dispatchGroups(self: *@This(), _: mtl.Size, _: mtl.Size) void {
            self.dispatches += 1;
        }
    };
    const dummy_pipes: Pipes = undefined;
    const dummy_buf: mtl.Buffer = undefined;
    const dummy_ref = Ref{ .buf = dummy_buf, .off = 0 };
    const dummy_sc = Scratch{ .x_rot = dummy_ref, .act_rot = dummy_ref, .jobs = dummy_ref, .pairs = dummy_ref, .part = dummy_ref };
    const empty_fq = fitq2.LayerExperts{ .jobs_buf = dummy_buf, .rot_in = 128 };
    var enc = MockEnc{};
    dummy_pipes.encode(&enc, dummy_ref, empty_fq, dummy_ref, dummy_ref, dummy_ref, dummy_ref, dummy_sc, 1, 4096, 1280, 512, 8, true, 10.0);
    try t.expectEqual(@as(usize, 0), enc.dispatches);
}
