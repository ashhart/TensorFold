//! Hy4-flash FITQ 2.0 routed experts on Metal: bounds checks, SIMD decode/verify, and NAX prefill.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const store = @import("metal_fitq2_store.zig");

pub const max_slabs = store.max_slabs;
pub const max_experts = store.max_experts;
pub const Ref = store.Ref;
pub const MoeJob = store.MoeJob;
pub const Weights = store.Weights;
pub const Store = store.Store;

const RotArgs = extern struct { rows: u32, k: u32, rot_in: u32, x_stride: u32 };
const PackArgs = extern struct { rows: u32, topk: u32, experts: u32, max_active: u32 };
const MoeArgs = extern struct {
    num_jobs: u32,
    width: u32,
    inner: u32,
    topk: u32,
    limit: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const Scratch = struct {
    x_rot: mtl.Buffer,
    jobs: mtl.Buffer,
    pairs: mtl.Buffer,
    part_gu: mtl.Buffer,
    act_rot: mtl.Buffer,
    part_dn: mtl.Buffer,
    max_rows: u32,
    picks: u32,
    width: u32,
    inner: u32,

    pub fn init(owner: anytype, rows: u32, picks: u32, width: u32, inner: u32) !Scratch {
        if (rows == 0 or picks == 0 or picks > 32 or width == 0 or inner == 0 or width % 128 != 0 or inner % 128 != 0)
            return error.BadHy4Fitq2Shape;
        const total = try std.math.mul(usize, rows, picks);
        if (total > 65535) return error.BadHy4Fitq2Shape;
        return .{
            .x_rot = try owner.alloc(try std.math.mul(usize, try std.math.mul(usize, rows, width), 2)),
            .jobs = try owner.alloc(@as(usize, @min(total, max_experts)) * @sizeOf(MoeJob)),
            .pairs = try owner.alloc(try std.math.mul(usize, total, 4)),
            .part_gu = try owner.alloc(try std.math.mul(usize, try std.math.mul(usize, 2 * total, inner), 4)),
            .act_rot = try owner.alloc(try std.math.mul(usize, try std.math.mul(usize, total, inner), 2)),
            .part_dn = try owner.alloc(try std.math.mul(usize, try std.math.mul(usize, total, width), 4)),
            .max_rows = rows,
            .picks = picks,
            .width = width,
            .inner = inner,
        };
    }
};

pub const Call = struct { rows: u32, picks: u32, width: u32, inner: u32, limit: f32, prompt: bool = false };

const Nax = struct {
    gu_c8: mtl.Pipeline,
    gu_c7: mtl.Pipeline,
    gu_any: mtl.Pipeline,
    dn_c8: mtl.Pipeline,
    dn_c7: mtl.Pipeline,
    dn_any: mtl.Pipeline,

    fn load(device: mtl.Device, lib: mtl.Library) ?Nax {
        if (!device.tensorUnits()) return null;
        const gu_c8 = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_gu_part_c8", false) catch return null;
        errdefer gu_c8.deinit();
        const gu_c7 = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_gu_part_c7", false) catch return null;
        errdefer gu_c7.deinit();
        const gu_any = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_gu_part_any", false) catch return null;
        errdefer gu_any.deinit();
        const dn_c8 = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_dn_part_c8", false) catch return null;
        errdefer dn_c8.deinit();
        const dn_c7 = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_dn_part_c7", false) catch return null;
        errdefer dn_c7.deinit();
        const dn_any = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_dn_part_any", false) catch return null;
        return .{ .gu_c8 = gu_c8, .gu_c7 = gu_c7, .gu_any = gu_any, .dn_c8 = dn_c8, .dn_c7 = dn_c7, .dn_any = dn_any };
    }

    fn deinit(self: Nax) void {
        self.dn_any.deinit();
        self.dn_c7.deinit();
        self.dn_c8.deinit();
        self.gu_any.deinit();
        self.gu_c7.deinit();
        self.gu_c8.deinit();
    }
};

pub const Kernels = struct {
    rot_in: mtl.Pipeline,
    pack: mtl.Pipeline,
    gu_r1_c8: mtl.Pipeline,
    gu_m4_c8: mtl.Pipeline,
    gu_r1_c7: mtl.Pipeline,
    gu_m4_c7: mtl.Pipeline,
    gu_r1_any: mtl.Pipeline,
    gu_m4_any: mtl.Pipeline,
    gu_epi: mtl.Pipeline,
    dn_r1_c8: mtl.Pipeline,
    dn_m4_c8: mtl.Pipeline,
    dn_r1_c7: mtl.Pipeline,
    dn_m4_c7: mtl.Pipeline,
    dn_r1_any: mtl.Pipeline,
    dn_m4_any: mtl.Pipeline,
    dn_epi: mtl.Pipeline,
    nax: ?Nax = null,

    pub fn load(device: mtl.Device) !Kernels {
        const lib = try mtl.Library.fromSource(device, sources.hy4_flash_fitq2, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const names = [_][:0]const u8{
            "tf_hy4_fitq2_rot_in_bf16",
            "tf_hy4_fitq2_moe_pack",
            "tf_hy4_fitq2_moe_gu_r1_c8",
            "tf_hy4_fitq2_moe_gu_m4_c8",
            "tf_hy4_fitq2_moe_gu_r1_c7",
            "tf_hy4_fitq2_moe_gu_m4_c7",
            "tf_hy4_fitq2_moe_gu_r1_any",
            "tf_hy4_fitq2_moe_gu_m4_any",
            "tf_hy4_fitq2_moe_gu_epilogue",
            "tf_hy4_fitq2_moe_dn_r1_c8",
            "tf_hy4_fitq2_moe_dn_m4_c8",
            "tf_hy4_fitq2_moe_dn_r1_c7",
            "tf_hy4_fitq2_moe_dn_m4_c7",
            "tf_hy4_fitq2_moe_dn_r1_any",
            "tf_hy4_fitq2_moe_dn_m4_any",
            "tf_hy4_fitq2_moe_dn_epilogue",
        };
        var p: [names.len]mtl.Pipeline = undefined;
        try mtl.Pipeline.loadAll(device, lib, names, &p, false);
        return .{
            .rot_in = p[0],
            .pack = p[1],
            .gu_r1_c8 = p[2],
            .gu_m4_c8 = p[3],
            .gu_r1_c7 = p[4],
            .gu_m4_c7 = p[5],
            .gu_r1_any = p[6],
            .gu_m4_any = p[7],
            .gu_epi = p[8],
            .dn_r1_c8 = p[9],
            .dn_m4_c8 = p[10],
            .dn_r1_c7 = p[11],
            .dn_m4_c7 = p[12],
            .dn_r1_any = p[13],
            .dn_m4_any = p[14],
            .dn_epi = p[15],
            .nax = Nax.load(device, lib),
        };
    }

    pub fn deinit(self: *Kernels) void {
        if (self.nax) |n| n.deinit();
        inline for (.{
            "dn_epi",    "dn_m4_any", "dn_r1_any", "dn_m4_c7", "dn_r1_c7", "dn_m4_c8", "dn_r1_c8", "gu_epi",
            "gu_m4_any", "gu_r1_any", "gu_m4_c7",  "gu_r1_c7", "gu_m4_c8", "gu_r1_c8", "pack",     "rot_in",
        }) |f| @field(self.*, f).deinit();
        self.* = undefined;
    }

    fn bindSlabs(e: mtl.ComputeEncoder, w: Weights) void {
        const fallback = w.bufs[0] orelse w.jobs_buf;
        for (0..max_slabs) |i| {
            const b = w.bufs[i] orelse fallback;
            e.setBuffer(b, 0, 8 + i);
        }
    }

    /// Runs routed experts from `x` bf16 [rows, width] and `picks` u32 [rows, picks] into `out` fp32 [pairs, width].
    pub fn run(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, x: Ref, picks: Ref, out: Ref, c: Call) !void {
        try validateCall(w, s, x, picks, out, c);
        const total: u32 = c.rows * c.picks;
        const max_active: u32 = @min(total, w.experts);
        const sign_fallback: Ref = .{ .buffer = w.jobs_buf, .offset = 0 };
        const gu_si = w.gu_sign_in orelse sign_fallback;
        const dn_si = w.down_sign_in orelse sign_fallback;

        // 1. Rotate input x [rows, width] bf16 -> s.x_rot [rows, width] fp16.
        e.setPipeline(self.rot_in);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(gu_si.buffer, gu_si.offset, 1);
        e.setBuffer(s.x_rot, 0, 2);
        e.setValue(RotArgs{ .rows = c.rows, .k = c.width, .rot_in = w.rot_in_gu, .x_stride = c.width }, 3);
        const rot_gx: u32 = if (w.rot_in_gu > 1) c.width / w.rot_in_gu else (c.width + 127) / 128;
        e.dispatchGroups(mtl.Size.of(rot_gx, c.rows, 1), mtl.Size.of(128, 1, 1));

        // 2. Pack active experts -> s.jobs, s.pairs (runs concurrently with rot_in).
        e.setPipeline(self.pack);
        e.setBuffer(picks.buffer, picks.offset, 0);
        e.setBuffer(w.jobs_buf, 0, 1);
        e.setBuffer(s.jobs, 0, 2);
        e.setBuffer(s.pairs, 0, 3);
        e.setValue(PackArgs{ .rows = c.rows, .topk = c.picks, .experts = w.experts, .max_active = max_active }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        const args: MoeArgs = .{
            .num_jobs = max_active,
            .width = c.width,
            .inner = c.inner,
            .topk = c.picks,
            .limit = c.limit,
        };
        const use_nax = c.prompt and self.nax != null and c.inner % 64 == 0 and c.width % 64 == 0;
        const gu_c8 = w.guPureCode(8);
        const gu_c7 = w.guPureCode(7);
        const dn_c8 = w.dnPureCode(8);
        const dn_c7 = w.dnPureCode(7);

        // 3A. Gate and Up Stage 1 -> fp32 s.part_gu.
        if (use_nax) {
            const nax = self.nax.?;
            e.setPipeline(if (gu_c8) nax.gu_c8 else if (gu_c7) nax.gu_c7 else nax.gu_any);
            e.setBuffer(s.x_rot, 0, 0);
            e.setBuffer(s.jobs, 0, 1);
            e.setBuffer(s.pairs, 0, 2);
            e.setBuffer(s.part_gu, 0, 3);
            e.setValue(args, 4);
            bindSlabs(e, w);
            e.dispatchGroups(mtl.Size.of(c.inner / 64, max_active, 2), mtl.Size.of(128, 1, 1));
        } else {
            const pipe = if (c.rows == 1)
                (if (gu_c8) self.gu_r1_c8 else if (gu_c7) self.gu_r1_c7 else self.gu_r1_any)
            else
                (if (gu_c8) self.gu_m4_c8 else if (gu_c7) self.gu_m4_c7 else self.gu_m4_any);
            e.setPipeline(pipe);
            e.setBuffer(s.x_rot, 0, 0);
            e.setBuffer(s.jobs, 0, 1);
            e.setBuffer(s.pairs, 0, 2);
            e.setBuffer(s.part_gu, 0, 3);
            e.setValue(args, 4);
            bindSlabs(e, w);
            e.dispatchGroups(mtl.Size.of(c.inner / 32, max_active, 2), mtl.Size.of(256, 1, 1));
        }
        e.barrier();

        // 3B. Gate and Up epilogue: scale + FWHT-128 + Hy4 pre-SiLU clamped SwiGLU + down rot_in -> fp16 s.act_rot.
        e.setPipeline(self.gu_epi);
        e.setBuffer(s.part_gu, 0, 0);
        e.setBuffer(s.jobs, 0, 1);
        e.setBuffer(s.pairs, 0, 2);
        e.setBuffer(s.act_rot, 0, 3);
        e.setBuffer(dn_si.buffer, dn_si.offset, 4);
        e.setValue(args, 5);
        bindSlabs(e, w);
        e.dispatchGroups(mtl.Size.of(c.inner / 128, max_active, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        // 4A. Down Stage 1 -> fp32 s.part_dn.
        if (use_nax) {
            const nax = self.nax.?;
            e.setPipeline(if (dn_c8) nax.dn_c8 else if (dn_c7) nax.dn_c7 else nax.dn_any);
            e.setBuffer(s.act_rot, 0, 0);
            e.setBuffer(s.jobs, 0, 1);
            e.setBuffer(s.pairs, 0, 2);
            e.setBuffer(s.part_dn, 0, 3);
            e.setValue(args, 4);
            bindSlabs(e, w);
            e.dispatchGroups(mtl.Size.of(c.width / 64, max_active, 1), mtl.Size.of(128, 1, 1));
        } else {
            const pipe = if (c.rows == 1)
                (if (dn_c8) self.dn_r1_c8 else if (dn_c7) self.dn_r1_c7 else self.dn_r1_any)
            else
                (if (dn_c8) self.dn_m4_c8 else if (dn_c7) self.dn_m4_c7 else self.dn_m4_any);
            e.setPipeline(pipe);
            e.setBuffer(s.act_rot, 0, 0);
            e.setBuffer(s.jobs, 0, 1);
            e.setBuffer(s.pairs, 0, 2);
            e.setBuffer(s.part_dn, 0, 3);
            e.setValue(args, 4);
            bindSlabs(e, w);
            e.dispatchGroups(mtl.Size.of(c.width / 32, max_active, 1), mtl.Size.of(256, 1, 1));
        }
        e.barrier();

        // 4B. Down epilogue: scale + FWHT-128 + out_signs -> fp32 pair_outputs [pairs, width].
        e.setPipeline(self.dn_epi);
        e.setBuffer(s.part_dn, 0, 0);
        e.setBuffer(s.jobs, 0, 1);
        e.setBuffer(s.pairs, 0, 2);
        e.setBuffer(out.buffer, out.offset, 3);
        e.setValue(args, 4);
        bindSlabs(e, w);
        e.dispatchGroups(mtl.Size.of(c.width / 128, max_active, 1), mtl.Size.of(128, 1, 1));
    }
};

fn checkRange(r: Ref, bytes: usize, align_bytes: usize) !void {
    if (r.offset % align_bytes != 0 or r.offset > r.buffer.length() or bytes > r.buffer.length() - r.offset)
        return error.BadHy4Fitq2Buffer;
}

/// Fail-closed validation before any GPU dispatch: returns error with zero dispatches on malformed inputs.
pub fn validateCall(w: Weights, s: Scratch, x: Ref, picks: Ref, out: Ref, c: Call) !void {
    if (c.rows == 0 or c.picks == 0 or c.picks > 32 or w.experts == 0 or w.experts > max_experts or w.slab_count == 0 or w.slab_count > max_slabs)
        return error.BadHy4Fitq2Shape;
    if (c.width == 0 or c.inner == 0 or c.width != w.width or c.inner != w.inner or c.width % 128 != 0 or c.inner % 128 != 0)
        return error.BadHy4Fitq2Shape;
    if (!std.math.isFinite(c.limit) or c.limit < 0) return error.BadHy4Fitq2Shape;
    if (c.rows > s.max_rows or c.picks != s.picks or c.width != s.width or c.inner != s.inner)
        return error.BadHy4Fitq2Shape;
    if (w.rot_in_gu == 0 or c.width % w.rot_in_gu != 0 or (w.rot_in_gu > 1 and w.gu_sign_in == null))
        return error.BadHy4Fitq2Shape;
    if ((w.rot_in_dn != 1 and w.rot_in_dn != 128) or (w.rot_in_dn > 1 and w.down_sign_in == null))
        return error.BadHy4Fitq2Shape;
    if (w.rot_out != 1 and w.rot_out != 128) return error.BadHy4Fitq2Shape;
    const total = try std.math.mul(usize, c.rows, c.picks);
    if (total > 65535) return error.BadHy4Fitq2Shape;
    const max_active: usize = @min(total, w.experts);

    if (w.jobs_buf.length() < try std.math.mul(usize, w.experts, @sizeOf(MoeJob))) return error.BadHy4Fitq2Buffer;
    for (0..w.slab_count) |i| if (w.bufs[i] == null) return error.BadHy4Fitq2Buffer;
    if (w.gu_sign_in) |si| try checkRange(si, ((@as(usize, c.width) + 31) / 32) * 4, 4);
    if (w.down_sign_in) |si| try checkRange(si, ((@as(usize, c.inner) + 31) / 32) * 4, 4);

    try checkRange(x, try std.math.mul(usize, try std.math.mul(usize, c.rows, c.width), 2), 2);
    try checkRange(picks, try std.math.mul(usize, total, 4), 4);
    try checkRange(out, try std.math.mul(usize, try std.math.mul(usize, total, c.width), 4), 4);

    if (s.x_rot.length() < try std.math.mul(usize, try std.math.mul(usize, c.rows, c.width), 2)) return error.BadHy4Fitq2Buffer;
    if (s.jobs.length() < try std.math.mul(usize, max_active, @sizeOf(MoeJob))) return error.BadHy4Fitq2Buffer;
    if (s.pairs.length() < try std.math.mul(usize, total, 4)) return error.BadHy4Fitq2Buffer;
    if (s.part_gu.length() < try std.math.mul(usize, try std.math.mul(usize, 2 * total, c.inner), 4)) return error.BadHy4Fitq2Buffer;
    if (s.act_rot.length() < try std.math.mul(usize, try std.math.mul(usize, total, c.inner), 2)) return error.BadHy4Fitq2Buffer;
    if (s.part_dn.length() < try std.math.mul(usize, try std.math.mul(usize, total, c.width), 4)) return error.BadHy4Fitq2Buffer;
}
