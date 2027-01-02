//! Muse-Glimmer-1.5-30B CUDA Vision kernel module loader and launchers (`muse_glimmer_vision` fatbin).
const std = @import("std");
const cuda = @import("cuda");
const kern = @import("cuda_kernels.zig");

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Whether the current CUDA context's device supports programmatic dependent launches (sm_90+).
fn dependentLaunches(d: *const cuda.Driver) bool {
    var dev: cuda.abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != cuda.abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == cuda.abi.success and major >= 9;
}

pub const VisionOps = struct {
    mod: cuda.Module,
    pdl: bool = false,
    patch_embed: cuda.Function,
    layer_norm: cuda.Function,
    rms_norm_weightless: cuda.Function,
    add_bias: cuda.Function,
    bias_gelu: cuda.Function,
    gelu: cuda.Function,
    bias_res_add: cuda.Function,
    permute: cuda.Function,
    rope2d: cuda.Function,
    attn: cuda.Function,
    video_pool: cuda.Function,
    pixel_shuffle: cuda.Function,
    embed_override_f32: cuda.Function,

    pub fn load(d: *const cuda.Driver) !VisionOps {
        if (!kern.available) return error.BuiltWithoutKernels;
        return loadImage(d, kern.images.vision);
    }

    pub fn loadImage(d: *const cuda.Driver, img: []const u8) !VisionOps {
        var mod = try cuda.Module.load(d, img);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .pdl = dependentLaunches(d),
            .patch_embed = try mod.function("tf_mg_vis_patch_embed"),
            .layer_norm = try mod.function("tf_mg_vis_layer_norm"),
            .rms_norm_weightless = try mod.function("tf_mg_vis_rms_norm_weightless"),
            .add_bias = try mod.function("tf_mg_vis_add_bias"),
            .bias_gelu = try mod.function("tf_mg_vis_bias_gelu"),
            .gelu = try mod.function("tf_mg_vis_gelu"),
            .bias_res_add = try mod.function("tf_mg_vis_bias_res_add"),
            .permute = try mod.function("tf_mg_vis_permute"),
            .rope2d = try mod.function("tf_mg_vis_rope2d"),
            .attn = try mod.function("tf_mg_vis_attn"),
            .video_pool = try mod.function("tf_mg_vis_video_pool"),
            .pixel_shuffle = try mod.function("tf_mg_vis_pixel_shuffle"),
            .embed_override_f32 = try mod.function("tf_mg_embed_override_f32"),
        };
    }

    pub fn unload(o: *VisionOps) void {
        o.mod.unload();
    }

    pub fn launchPatchEmbed(
        o: *const VisionOps,
        s: cuda.Stream,
        pixels: u64,
        w: u64,
        pos_emb: u64,
        out: u64,
        n: u32,
        k: u32,
        d: u32,
        gh: u32,
        gw: u32,
        pos_h: u32,
        pos_w: u32,
        use_ij: bool,
    ) !void {
        if (n == 0 or d == 0) return;
        var a: cuda.Args = .{};
        a.add(pixels);
        a.add(w);
        a.add(pos_emb);
        a.add(out);
        a.add(n);
        a.add(k);
        a.add(d);
        a.add(gh);
        a.add(gw);
        a.add(pos_h);
        a.add(pos_w);
        a.add(@as(u32, if (use_ij) 1 else 0));
        try cuda.launch.launch(o.patch_embed, .{
            .grid = .{ .x = ceilDiv(d, 4), .y = n },
            .block = .{ .x = 128 },
            .pdl = o.pdl,
        }, s, &a);
    }

    pub fn launchLayerNorm(o: *const VisionOps, s: cuda.Stream, x: u64, w: u64, b: u64, y: u64, rows: u32, d: u32, eps: f32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w);
        a.add(b);
        a.add(y);
        a.add(rows);
        a.add(d);
        a.add(eps);
        try cuda.launch.launch(o.layer_norm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = o.pdl }, s, &a);
    }

    pub fn launchRmsNormWeightless(o: *const VisionOps, s: cuda.Stream, x: u64, y: u64, rows: u32, d: u32, eps: f32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(y);
        a.add(rows);
        a.add(d);
        a.add(eps);
        try cuda.launch.launch(o.rms_norm_weightless, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = o.pdl }, s, &a);
    }

    fn launch2d(f: cuda.Function, s: cuda.Stream, pdl: bool, x: u32, y: u32, a: *cuda.Args) !void {
        if (x == 0 or y == 0) return;
        try cuda.launch.launch(f, .{
            .grid = .{ .x = ceilDiv(x, 32), .y = ceilDiv(y, 8) },
            .block = .{ .x = 32, .y = 8 },
            .pdl = pdl,
        }, s, a);
    }

    pub fn launchAddBias(o: *const VisionOps, s: cuda.Stream, y: u64, b: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(rows);
        a.add(d);
        try launch2d(o.add_bias, s, o.pdl, d, rows, &a);
    }

    pub fn launchBiasGelu(o: *const VisionOps, s: cuda.Stream, y: u64, b: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(rows);
        a.add(d);
        try launch2d(o.bias_gelu, s, o.pdl, d, rows, &a);
    }

    pub fn launchGelu(o: *const VisionOps, s: cuda.Stream, y: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(rows);
        a.add(d);
        try launch2d(o.gelu, s, o.pdl, d, rows, &a);
    }

    pub fn launchBiasResAdd(o: *const VisionOps, s: cuda.Stream, res: u64, upd: u64, b: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(res);
        a.add(upd);
        a.add(b);
        a.add(rows);
        a.add(d);
        try launch2d(o.bias_res_add, s, o.pdl, d, rows, &a);
    }

    pub fn launchPermute(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, perm: u64, rows: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(perm);
        a.add(rows);
        a.add(d);
        try launch2d(o.permute, s, o.pdl, d / 4, rows, &a);
    }

    pub fn launchRope2d(
        o: *const VisionOps,
        s: cuda.Stream,
        q: u64,
        k: u64,
        cos_tbl: u64,
        sin_tbl: u64,
        rows: u32,
        n_heads: u32,
        head_dim: u32,
        half_dim: u32,
    ) !void {
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k);
        a.add(cos_tbl);
        a.add(sin_tbl);
        a.add(rows);
        a.add(n_heads);
        a.add(head_dim);
        a.add(half_dim);
        try launch2d(o.rope2d, s, o.pdl, n_heads * half_dim, rows, &a);
    }

    pub fn launchAttn(
        o: *const VisionOps,
        s: cuda.Stream,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        seg_bounds: u64,
        rows: u32,
        n_heads: u32,
        head_dim: u32,
        full_attn: bool,
        sm_scale: f32,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k);
        a.add(v);
        a.add(out);
        a.add(seg_bounds);
        a.add(rows);
        a.add(n_heads);
        a.add(head_dim);
        a.add(@as(u32, if (full_attn) 1 else 0));
        a.add(sm_scale);
        try cuda.launch.launch(o.attn, .{
            .grid = .{ .x = n_heads, .y = ceilDiv(rows, 4) },
            .block = .{ .x = 128 },
            .pdl = o.pdl,
        }, s, &a);
    }

    pub fn launchVideoPool(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, gh: u32, gw: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(gh);
        a.add(gw);
        a.add(d);
        try launch2d(o.video_pool, s, o.pdl, d, (gh / 2) * (gw / 2), &a);
    }

    pub fn launchPixelShuffle(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, gh: u32, gw: u32, d: u32) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(gh);
        a.add(gw);
        a.add(d);
        try launch2d(o.pixel_shuffle, s, o.pdl, d, (gh / 2) * (gw / 2), &a);
    }

    pub fn launchEmbedOverrideF32(
        o: *const VisionOps,
        s: cuda.Stream,
        src: u64,
        dst: u64,
        count: u32,
        d: u32,
        src_row: u32,
        dst_row: u32,
    ) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(count);
        a.add(d);
        a.add(src_row);
        a.add(dst_row);
        try launch2d(o.embed_override_f32, s, o.pdl, d, count, &a);
    }
};

test "VisionOps gates programmatic dependent launches on sm_90+ across all 13 vision launchers" {
    const t = std.testing;
    const Mock = struct {
        var major: c_int = 8;
        var ctx_rc: cuda.abi.Result = cuda.abi.success;
        var attr_rc: cuda.abi.Result = cuda.abi.success;
        var next_fn: usize = 0x100;
        var plain_calls: usize = 0;
        var pdl_calls: usize = 0;
        var bad_pdl: usize = 0;

        fn reset(maj: c_int, c_rc: cuda.abi.Result, a_rc: cuda.abi.Result) void {
            major = maj;
            ctx_rc = c_rc;
            attr_rc = a_rc;
            next_fn = 0x100;
            plain_calls = 0;
            pdl_calls = 0;
            bad_pdl = 0;
        }
        fn loadData(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
            out.* = @ptrFromInt(0x80);
            return cuda.abi.success;
        }
        fn unloadMod(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
        fn getFn(out: *cuda.abi.Function, _: cuda.abi.Module, _: [*:0]const u8) callconv(.c) cuda.abi.Result {
            next_fn += 8;
            out.* = @ptrFromInt(next_fn);
            return cuda.abi.success;
        }
        fn ctxDev(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return ctx_rc;
        }
        fn devAttr(out: *c_int, key: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = if (key == .compute_capability_major) major else 0;
            return attr_rc;
        }
        fn plain(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            plain_calls += 1;
            return cuda.abi.success;
        }
        fn extended(cfg: *const cuda.abi.LaunchConfig, _: cuda.abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            const attrs = cfg.attrs orelse {
                bad_pdl += 1;
                return 1;
            };
            if (cfg.num_attrs != 1 or attrs[0].id != .programmatic_stream_serialization or attrs[0].value.int != 1) {
                bad_pdl += 1;
                return 1;
            }
            pdl_calls += 1;
            return cuda.abi.success;
        }
        fn runAll(ops: *const VisionOps, s: cuda.Stream) !void {
            try ops.launchPatchEmbed(s, 0x10, 0x20, 0x30, 0x40, 4, 16, 16, 2, 2, 2, 2, true);
            try ops.launchLayerNorm(s, 0x10, 0x20, 0x30, 0x40, 4, 16, 1e-5);
            try ops.launchRmsNormWeightless(s, 0x10, 0x40, 4, 16, 1e-5);
            try ops.launchAddBias(s, 0x10, 0x20, 4, 16);
            try ops.launchBiasGelu(s, 0x10, 0x20, 4, 16);
            try ops.launchGelu(s, 0x10, 4, 16);
            try ops.launchBiasResAdd(s, 0x10, 0x20, 0x30, 4, 16);
            try ops.launchPermute(s, 0x10, 0x20, 0x30, 4, 16);
            try ops.launchRope2d(s, 0x10, 0x20, 0x30, 0x40, 4, 2, 96, 48);
            try ops.launchAttn(s, 0x10, 0x20, 0x30, 0x40, 0x50, 4, 2, 96, true, 0.125);
            try ops.launchVideoPool(s, 0x10, 0x20, 2, 2, 16);
            try ops.launchPixelShuffle(s, 0x10, 0x20, 2, 2, 16);
            try ops.launchEmbedOverrideF32(s, 0x10, 0x20, 4, 16, 0, 0);
        }
    };

    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuModuleLoadData = Mock.loadData;
    d.api.cuModuleUnload = Mock.unloadMod;
    d.api.cuModuleGetFunction = Mock.getFn;
    d.api.cuCtxGetDevice = Mock.ctxDev;
    d.api.cuDeviceGetAttribute = Mock.devAttr;
    d.api.cuLaunchKernel = Mock.plain;
    d.api.cuLaunchKernelEx = Mock.extended;
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x40) };
    const fake_img: [8]u8 align(8) = @splat(1);

    // sm_89: PDL off, all 13 launchers take plain cuLaunchKernel.
    Mock.reset(8, cuda.abi.success, cuda.abi.success);
    var ops89 = try VisionOps.loadImage(&d, &fake_img);
    defer ops89.unload();
    try t.expect(!ops89.pdl);
    try Mock.runAll(&ops89, s);
    try t.expectEqual(@as(usize, 13), Mock.plain_calls);
    try t.expectEqual(@as(usize, 0), Mock.pdl_calls);

    // sm_90 and Blackwell sm_120/sm_121: PDL on, all 13 launchers pass PDL stream serialization.
    for ([_]c_int{ 9, 12 }) |maj| {
        Mock.reset(maj, cuda.abi.success, cuda.abi.success);
        var ops = try VisionOps.loadImage(&d, &fake_img);
        defer ops.unload();
        try t.expect(ops.pdl);
        try Mock.runAll(&ops, s);
        try t.expectEqual(@as(usize, 0), Mock.plain_calls);
        try t.expectEqual(@as(usize, 13), Mock.pdl_calls);
        try t.expectEqual(@as(usize, 0), Mock.bad_pdl);
    }

    // Driver capability query failure degrades cleanly to plain launches without failing load.
    Mock.reset(12, 201, cuda.abi.success);
    var ops_ctx_err = try VisionOps.loadImage(&d, &fake_img);
    defer ops_ctx_err.unload();
    try t.expect(!ops_ctx_err.pdl);

    Mock.reset(12, cuda.abi.success, 1);
    var ops_attr_err = try VisionOps.loadImage(&d, &fake_img);
    defer ops_attr_err.unload();
    try t.expect(!ops_attr_err.pdl);
}
