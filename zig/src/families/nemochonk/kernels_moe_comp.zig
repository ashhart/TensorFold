//! Pipelines and ABI structs for experimental c4x2 exact-zero compacted MXFP4 routed experts.
const std = @import("std");
const mtl = @import("metal");

pub const CompMeta = extern struct {
    live_I: u32,
    n_ch4: u32,
    w2_row_bytes: u32,
    g_lut_off: u32,
    w1p_off: u64,
    w1s_off: u64,
    w2p_off: u64,
    w2s_off: u64,
};

pub const CompScanArgs = extern struct {
    E: u32,
    I: u32,
    L: u32,
    _pad: u32 = 0,
    w2p_stride: u64,
};

pub const CompPackArgs = extern struct {
    E: u32,
    I: u32,
    L: u32,
    max_live_I: u32,
    w1p_stride: u64,
    w1s_stride: u64,
    w2p_stride: u64,
    w2s_stride: u64,
};

comptime {
    if (@sizeOf(CompMeta) != 48 or @offsetOf(CompMeta, "w1p_off") != 16)
        @compileError("CompMeta ABI mismatch with experts_common.h");
    if (@sizeOf(CompScanArgs) != 24 or @offsetOf(CompScanArgs, "w2p_stride") != 16)
        @compileError("CompScanArgs ABI mismatch with experts_comp.metal");
    if (@sizeOf(CompPackArgs) != 48 or @offsetOf(CompPackArgs, "w1p_stride") != 16)
        @compileError("CompPackArgs ABI mismatch with experts_comp.metal");
}

pub const Pipelines = struct {
    scan_w2_live: mtl.Pipeline,
    compact_w1: mtl.Pipeline,
    compact_w2: mtl.Pipeline,
    w1_r1: mtl.Pipeline,
    w2_r1: mtl.Pipeline,
    w1_rp5: mtl.Pipeline,
    w2_rp5: mtl.Pipeline,
    w1_gemv4: mtl.Pipeline,
    w2_gemv2: mtl.Pipeline,
    w1_nax: [7]?mtl.Pipeline = .{ null, null, null, null, null, null, null },
    w2_nax: [7]?mtl.Pipeline = .{ null, null, null, null, null, null, null },

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        var p: Pipelines = undefined;
        p.scan_w2_live = try mtl.Pipeline.init(device, lib, "nc_xp_scan_w2_live", false);
        errdefer p.scan_w2_live.deinit();
        p.compact_w1 = try mtl.Pipeline.init(device, lib, "nc_xp_compact_w1", false);
        errdefer p.compact_w1.deinit();
        p.compact_w2 = try mtl.Pipeline.init(device, lib, "nc_xp_compact_w2", false);
        errdefer p.compact_w2.deinit();
        p.w1_r1 = try mtl.Pipeline.init(device, lib, "nc_xp_w1_r1_comp", false);
        errdefer p.w1_r1.deinit();
        p.w2_r1 = try mtl.Pipeline.init(device, lib, "nc_xp_w2_r1_comp", false);
        errdefer p.w2_r1.deinit();
        p.w1_rp5 = try mtl.Pipeline.init(device, lib, "nc_xp_w1_rp5_comp", false);
        errdefer p.w1_rp5.deinit();
        p.w2_rp5 = try mtl.Pipeline.init(device, lib, "nc_xp_w2_rp5_comp", false);
        errdefer p.w2_rp5.deinit();
        p.w1_gemv4 = try mtl.Pipeline.init(device, lib, "nc_xp_w1_gemv4_comp", false);
        errdefer p.w1_gemv4.deinit();
        p.w2_gemv2 = try mtl.Pipeline.init(device, lib, "nc_xp_w2_gemv2_comp", false);
        errdefer p.w2_gemv2.deinit();
        const tms = [_]u32{ 8, 16, 32, 48, 64, 96, 128 };
        p.w1_nax = @splat(null);
        p.w2_nax = @splat(null);
        if (device.tensorUnits()) for (tms, 0..) |tm, i| {
            var b: [64]u8 = undefined;
            p.w1_nax[i] = mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_xp_w1_nax{d}_comp", .{tm}), false) catch null;
            p.w2_nax[i] = mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_xp_w2_nax{d}_comp", .{tm}), false) catch null;
        };
        return p;
    }

    pub fn hasPrefill(p: *const Pipelines) bool {
        return completePrefill(p.w1_nax, p.w2_nax);
    }

    pub fn deinit(p: *Pipelines) void {
        p.scan_w2_live.deinit();
        p.compact_w1.deinit();
        p.compact_w2.deinit();
        p.w1_r1.deinit();
        p.w2_r1.deinit();
        p.w1_rp5.deinit();
        p.w2_rp5.deinit();
        p.w1_gemv4.deinit();
        p.w2_gemv2.deinit();
        for (p.w1_nax) |opt| if (opt) |pl| pl.deinit();
        for (p.w2_nax) |opt| if (opt) |pl| pl.deinit();
    }
};

fn completePrefill(w1: anytype, w2: anytype) bool {
    for (w1, w2) |up, down| if (up == null or down == null) return false;
    return true;
}

test "c4x2 prefill requires every bucket pipeline" {
    const t = std.testing;
    var up: [7]?u8 = @splat(1);
    var down = up;
    try t.expect(completePrefill(up, down));
    for (0..up.len) |i| {
        up[i] = null;
        try t.expect(!completePrefill(up, down));
        up[i] = 1;
        down[i] = null;
        try t.expect(!completePrefill(up, down));
        down[i] = 1;
    }
}
