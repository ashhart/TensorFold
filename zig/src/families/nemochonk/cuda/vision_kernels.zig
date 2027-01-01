// CUDA SM12.1 Pixtral 30-layer ViT vision kernel handles, launch arg structs, and launch helpers.
const std = @import("std");
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

const Module = cuda.Module;
const Function = cuda.Function;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Ref = kt.Ref;

pub const max_norm_dim: u32 = 8192;
pub const max_inter_dim: u32 = 8192;
pub const max_decoder_hidden: u32 = 8192;
pub const max_grid_side: u32 = 110;
pub const max_patches: u32 = max_grid_side * max_grid_side;
pub const head_dim: u32 = 128;

pub const VisScatterArgs = extern struct {
    count: u32,
    D: u32,
    dst_off: u32,
    src_off: u32,
};

pub const VisNormArgs = extern struct {
    rows: u32,
    D: u32,
    eps: f32,
};

pub const VisAddArgs = extern struct {
    rows: u32,
    D: u32,
};

pub const VisRopeArgs = extern struct {
    N: u32,
    H: u32,
    gw: u32,
    half_mode: u32,
    theta: f32,
};

pub const VisAttnArgs = extern struct {
    N: u32,
    H: u32,
    scale: f32,
};

pub const VisSwigluArgs = extern struct {
    N: u32,
    I: u32,
};

pub const VisMergeArgs = extern struct {
    gh: u32,
    gw: u32,
    D: u32,
};

pub const VisGeluArgs = extern struct {
    total4: u32,
};

pub const VisSpan = extern struct {
    at: u32,
    tokens: u32,
    src_off: u32,
};

pub const ScatterOpts = struct {
    emb: ?DeviceBuffer = null,
    spans: []const VisSpan = &.{},
    chunk_start: u32 = 0,
};

pub fn supportsPdl(sm: u32) bool {
    return sm >= 90;
}

pub const Funcs = struct {
    scatter_vis_wide: Function,
    rmsnorm: Function,
    add_rmsnorm: Function,
    add_inplace: Function,
    rope2d_pack: Function,
    fn_attn: Function,
    fn_swiglu: Function,
    patch_merge: Function,
    gelu_tanh: Function,
    pdl: bool = false,

    pub fn load(m_vis: Module) !Funcs {
        return .{
            .scatter_vis_wide = try m_vis.function("nc_scatter_vis_wide"),
            .rmsnorm = try m_vis.function("nc_vis_rmsnorm"),
            .add_rmsnorm = try m_vis.function("nc_vis_add_rmsnorm"),
            .add_inplace = try m_vis.function("nc_vis_add_inplace"),
            .rope2d_pack = try m_vis.function("nc_vis_rope2d_pack"),
            .fn_attn = try m_vis.function("nc_vis_attn"),
            .fn_swiglu = try m_vis.function("nc_vis_swiglu"),
            .patch_merge = try m_vis.function("nc_vis_patch_merge"),
            .gelu_tanh = try m_vis.function("nc_vis_gelu_tanh"),
            .pdl = supportsPdl(m_vis.d.currentCapability() catch 0),
        };
    }

    pub fn scatterSpans(
        f: *const Funcs,
        s: Stream,
        vemb: DeviceBuffer,
        streams: Ref,
        spans: []const VisSpan,
        chunk_start: u32,
        rows: u32,
        D: u32,
    ) !bool {
        if (rows == 0 or D == 0 or (D % 8) != 0 or D > max_decoder_hidden) return error.InvalidVisionLaunch;
        const chunk_end = std.math.add(u32, chunk_start, rows) catch return error.InvalidVisionLaunch;
        const row_bytes = std.math.mul(usize, D, 2) catch return error.InvalidVisionLaunch;
        var any = false;
        for (spans) |sp| {
            const sp_end = std.math.add(u32, sp.at, sp.tokens) catch return error.InvalidVisionLaunch;
            const s_beg = @max(chunk_start, sp.at);
            const s_end = @min(chunk_end, sp_end);
            if (s_end <= s_beg) continue;
            if (vemb.ptr == 0 or streams.ptr == 0) return error.InvalidVisionLaunch;
            const count = s_end - s_beg;
            const src_off = std.math.add(u32, sp.src_off, s_beg - sp.at) catch return error.InvalidVisionLaunch;
            const src_end = std.math.add(u32, src_off, count) catch return error.InvalidVisionLaunch;
            const need_bytes = std.math.mul(usize, src_end, row_bytes) catch return error.InvalidVisionLaunch;
            if (need_bytes > vemb.len) return error.InvalidVisionLaunch;
            any = true;
        }
        if (!any) return false;
        for (spans) |sp| {
            const sp_end = sp.at + sp.tokens;
            const s_beg = @max(chunk_start, sp.at);
            const s_end = @min(chunk_end, sp_end);
            if (s_end <= s_beg) continue;
            const count = s_end - s_beg;
            var args = Args{};
            args.add(vemb.ptr);
            args.add(streams.ptr);
            args.add(VisScatterArgs{
                .count = count,
                .D = D,
                .dst_off = s_beg - chunk_start,
                .src_off = sp.src_off + (s_beg - sp.at),
            });
            try launch(f.scatter_vis_wide, .{ .grid = .{ .x = ((D >> 3) + 255) / 256, .y = count }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
        }
        return true;
    }

    pub fn rmsNorm(f: *const Funcs, s: Stream, x: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) !void {
        if (rows == 0 or rows > max_patches or D == 0 or (D % 4) != 0 or D > max_norm_dim) return error.InvalidVisionLaunch;
        if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidVisionLaunch;
        if (x.ptr == 0 or w.ptr == 0 or y.ptr == 0) return error.InvalidVisionLaunch;
        var args = Args{};
        args.add(x.ptr);
        args.add(w.ptr);
        args.add(y.ptr);
        args.add(VisNormArgs{ .rows = rows, .D = D, .eps = eps });
        try launch(f.rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    pub fn addRmsNorm(f: *const Funcs, s: Stream, x: Ref, upd: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) !void {
        if (rows == 0 or rows > max_patches or D == 0 or (D % 4) != 0 or D > max_norm_dim) return error.InvalidVisionLaunch;
        if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidVisionLaunch;
        if (x.ptr == 0 or upd.ptr == 0 or w.ptr == 0 or y.ptr == 0) return error.InvalidVisionLaunch;
        var args = Args{};
        args.add(x.ptr);
        args.add(upd.ptr);
        args.add(w.ptr);
        args.add(y.ptr);
        args.add(VisNormArgs{ .rows = rows, .D = D, .eps = eps });
        try launch(f.add_rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    pub fn addInplace(f: *const Funcs, s: Stream, x: Ref, upd: Ref, rows: u32, D: u32) !void {
        if (rows == 0 or rows > max_patches or D == 0 or (D % 4) != 0 or D > max_norm_dim) return error.InvalidVisionLaunch;
        if (x.ptr == 0 or upd.ptr == 0) return error.InvalidVisionLaunch;
        var args = Args{};
        args.add(x.ptr);
        args.add(upd.ptr);
        args.add(VisAddArgs{ .rows = rows, .D = D });
        try launch(f.add_inplace, .{ .grid = .{ .x = ((D >> 2) + 255) / 256, .y = rows }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    pub fn rope2dPack(f: *const Funcs, s: Stream, qkv: Ref, qh: Ref, kh: Ref, vh: Ref, N: u32, H: u32, gw: u32, theta: f32) !void {
        if (N == 0 or N > max_patches or H == 0 or gw == 0 or gw > max_grid_side) return error.InvalidVisionLaunch;
        const hd = std.math.mul(u32, H, head_dim) catch return error.InvalidVisionLaunch;
        if (hd > max_norm_dim) return error.InvalidVisionLaunch;
        _ = std.math.mul(u32, hd, 3) catch return error.InvalidVisionLaunch;
        if (!std.math.isFinite(theta) or theta <= 0.0) return error.InvalidVisionLaunch;
        if (qkv.ptr == 0 or qh.ptr == 0 or kh.ptr == 0 or vh.ptr == 0) return error.InvalidVisionLaunch;
        var args = Args{};
        args.add(qkv.ptr);
        args.add(qh.ptr);
        args.add(kh.ptr);
        args.add(vh.ptr);
        args.add(VisRopeArgs{ .N = N, .H = H, .gw = gw, .half_mode = 0, .theta = theta });
        try launch(f.rope2d_pack, .{ .grid = .{ .x = N, .y = H }, .block = .{ .x = 64 }, .pdl = f.pdl }, s, &args);
    }

    pub fn attn(f: *const Funcs, s: Stream, qh: Ref, kh: Ref, vh: Ref, out: Ref, N: u32, H: u32, scale: f32) !void {
        if (N == 0 or N > max_patches or H == 0) return error.InvalidVisionLaunch;
        const hd = std.math.mul(u32, H, head_dim) catch return error.InvalidVisionLaunch;
        if (hd > max_norm_dim) return error.InvalidVisionLaunch;
        if (!std.math.isFinite(scale) or scale <= 0.0) return error.InvalidVisionLaunch;
        if (qh.ptr == 0 or kh.ptr == 0 or vh.ptr == 0 or out.ptr == 0) return error.InvalidVisionLaunch;
        var args = Args{};
        args.add(qh.ptr);
        args.add(kh.ptr);
        args.add(vh.ptr);
        args.add(out.ptr);
        args.add(VisAttnArgs{ .N = N, .H = H, .scale = scale });
        try launch(f.fn_attn, .{ .grid = .{ .x = (H + 3) / 4, .y = N }, .block = .{ .x = 128 }, .pdl = f.pdl }, s, &args);
    }

    pub fn swiglu(f: *const Funcs, s: Stream, gate_up: Ref, out: Ref, N: u32, I: u32) !void {
        if (N == 0 or N > max_patches or I == 0 or (I % 4) != 0 or I > max_inter_dim) return error.InvalidVisionLaunch;
        if (gate_up.ptr == 0 or out.ptr == 0) return error.InvalidVisionLaunch;
        var args = Args{};
        args.add(gate_up.ptr);
        args.add(out.ptr);
        args.add(VisSwigluArgs{ .N = N, .I = I });
        try launch(f.fn_swiglu, .{ .grid = .{ .x = ((I >> 2) + 255) / 256, .y = N }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    pub fn patchMerge(f: *const Funcs, s: Stream, x: Ref, out: Ref, gh: u32, gw: u32, D: u32) !void {
        if (gh < 2 or gw < 2 or (gh & 1) != 0 or (gw & 1) != 0 or gh > max_grid_side or gw > max_grid_side) {
            return error.InvalidVisionLaunch;
        }
        if (D == 0 or D > max_norm_dim) return error.InvalidVisionLaunch;
        const per = std.math.mul(u32, D, 4) catch return error.InvalidVisionLaunch;
        const tokens = std.math.mul(u32, gh / 2, gw / 2) catch return error.InvalidVisionLaunch;
        if (x.ptr == 0 or out.ptr == 0) return error.InvalidVisionLaunch;
        var args = Args{};
        args.add(x.ptr);
        args.add(out.ptr);
        args.add(VisMergeArgs{ .gh = gh, .gw = gw, .D = D });
        try launch(f.patch_merge, .{ .grid = .{ .x = (per + 255) / 256, .y = tokens }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    pub fn geluTanh(f: *const Funcs, s: Stream, x: Ref, total4: u32) !void {
        if (total4 == 0 or x.ptr == 0) return error.InvalidVisionLaunch;
        var args = Args{};
        args.add(x.ptr);
        args.add(VisGeluArgs{ .total4 = total4 });
        try launch(f.gelu_tanh, .{ .grid = .{ .x = (total4 + 255) / 256 }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }
};

test "vision kernel wrappers refuse malformed args with zero GPU dispatches" {
    const t = std.testing;
    const Fake = struct {
        var calls: usize = 0;
        fn launchFn(
            _: cuda.abi.Function,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: cuda.abi.Stream,
            _: ?[*]?*anyopaque,
            _: ?[*]?*anyopaque,
        ) callconv(.c) cuda.abi.Result {
            calls += 1;
            return cuda.abi.success;
        }
    };
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Fake.launchFn;
    const fn_h: Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const funcs: Funcs = .{
        .scatter_vis_wide = fn_h,
        .rmsnorm = fn_h,
        .add_rmsnorm = fn_h,
        .add_inplace = fn_h,
        .rope2d_pack = fn_h,
        .fn_attn = fn_h,
        .fn_swiglu = fn_h,
        .patch_merge = fn_h,
        .gelu_tanh = fn_h,
    };
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(2) };
    const r = Ref{ .ptr = 0x1000 };
    const vemb = DeviceBuffer{ .d = &d, .ptr = 0x2000, .len = 4 * 3072 * 2, .borrowed = true };

    Fake.calls = 0;
    // scatterSpans: misaligned D, oversized D, zero rows, span overrun beyond vemb.len, second span overrun.
    try t.expectError(error.InvalidVisionLaunch, funcs.scatterSpans(s, vemb, r, &.{.{ .at = 0, .tokens = 2, .src_off = 0 }}, 0, 4, 3076));
    try t.expectError(error.InvalidVisionLaunch, funcs.scatterSpans(s, vemb, r, &.{.{ .at = 0, .tokens = 2, .src_off = 0 }}, 0, 4, max_decoder_hidden + 8));
    try t.expectError(error.InvalidVisionLaunch, funcs.scatterSpans(s, vemb, r, &.{.{ .at = 0, .tokens = 2, .src_off = 0 }}, 0, 0, 3072));
    try t.expectError(error.InvalidVisionLaunch, funcs.scatterSpans(s, vemb, r, &.{.{ .at = 0, .tokens = 5, .src_off = 0 }}, 0, 8, 3072));
    try t.expectError(error.InvalidVisionLaunch, funcs.scatterSpans(s, vemb, r, &.{
        .{ .at = 0, .tokens = 2, .src_off = 0 },
        .{ .at = 2, .tokens = 4, .src_off = 2 },
    }, 0, 8, 3072));
    // rmsNorm & addRmsNorm: D > 8192 (buf[8] overflow), rows > 12100, D % 4 != 0, eps <= 0 / NaN, zero rows.
    try t.expectError(error.InvalidVisionLaunch, funcs.rmsNorm(s, r, r, r, 4, 8196, 1e-5));
    try t.expectError(error.InvalidVisionLaunch, funcs.rmsNorm(s, r, r, r, max_patches + 1, 2048, 1e-5));
    try t.expectError(error.InvalidVisionLaunch, funcs.rmsNorm(s, r, r, r, 4, 2050, 1e-5));
    try t.expectError(error.InvalidVisionLaunch, funcs.rmsNorm(s, r, r, r, 4, 2048, 0.0));
    try t.expectError(error.InvalidVisionLaunch, funcs.addRmsNorm(s, r, r, r, r, 4, 8320, 1e-5));
    try t.expectError(error.InvalidVisionLaunch, funcs.addRmsNorm(s, r, r, r, r, 0, 2048, 1e-5));
    // addInplace, rope2dPack, attn, swiglu, patchMerge, geluTanh refusals.
    try t.expectError(error.InvalidVisionLaunch, funcs.addInplace(s, r, r, 4, 2050));
    try t.expectError(error.InvalidVisionLaunch, funcs.addInplace(s, r, r, max_patches + 1, 2048));
    try t.expectError(error.InvalidVisionLaunch, funcs.rope2dPack(s, r, r, r, r, 16, 16, 0, 10000.0));
    try t.expectError(error.InvalidVisionLaunch, funcs.rope2dPack(s, r, r, r, r, 16, 0, 4, 10000.0));
    try t.expectError(error.InvalidVisionLaunch, funcs.rope2dPack(s, r, r, r, r, 16, 65, 4, 10000.0));
    try t.expectError(error.InvalidVisionLaunch, funcs.rope2dPack(s, r, r, r, r, 16, 16, max_grid_side + 2, 10000.0));
    try t.expectError(error.InvalidVisionLaunch, funcs.rope2dPack(s, r, r, r, r, 16, 16, 4, std.math.nan(f32)));
    try t.expectError(error.InvalidVisionLaunch, funcs.attn(s, r, r, r, r, 16, 0, 0.088));
    try t.expectError(error.InvalidVisionLaunch, funcs.attn(s, r, r, r, r, max_patches + 1, 16, 0.088));
    try t.expectError(error.InvalidVisionLaunch, funcs.attn(s, r, r, r, r, 16, 65, 0.088));
    try t.expectError(error.InvalidVisionLaunch, funcs.attn(s, r, r, r, r, 16, 16, 0.0));
    try t.expectError(error.InvalidVisionLaunch, funcs.swiglu(s, r, r, 16, 6142));
    try t.expectError(error.InvalidVisionLaunch, funcs.swiglu(s, r, r, 16, max_inter_dim + 4));
    try t.expectError(error.InvalidVisionLaunch, funcs.patchMerge(s, r, r, 3, 4, 2048));
    try t.expectError(error.InvalidVisionLaunch, funcs.patchMerge(s, r, r, max_grid_side + 2, 4, 2048));
    try t.expectError(error.InvalidVisionLaunch, funcs.patchMerge(s, r, r, 4, 4, 0));
    try t.expectError(error.InvalidVisionLaunch, funcs.geluTanh(s, r, 0));
    try t.expectEqual(@as(usize, 0), Fake.calls);

    // Valid calls across all 9 wrappers dispatch cleanly.
    try t.expect(try funcs.scatterSpans(s, vemb, r, &.{.{ .at = 0, .tokens = 4, .src_off = 0 }}, 0, 4, 3072));
    try funcs.rmsNorm(s, r, r, r, 4, 8192, 1e-5);
    try funcs.addRmsNorm(s, r, r, r, r, 4, 2048, 1e-5);
    try funcs.addInplace(s, r, r, 4, 2048);
    try funcs.rope2dPack(s, r, r, r, r, 16, 16, 4, 10000.0);
    try funcs.attn(s, r, r, r, r, 16, 16, 1.0 / @sqrt(@as(f32, 128.0)));
    try funcs.swiglu(s, r, r, 16, 6144);
    try funcs.patchMerge(s, r, r, 4, 4, 2048);
    try funcs.geluTanh(s, r, 3072);
    try t.expectEqual(@as(usize, 9), Fake.calls);
}

test "vision kernel wrappers emit PDL launch attribute when enabled on sm_90+" {
    const t = std.testing;
    const FakeEx = struct {
        var ex_calls: usize = 0;
        var pdl_seen: usize = 0;
        fn launchEx(
            cfg: *const cuda.abi.LaunchConfig,
            _: cuda.abi.Function,
            _: ?[*]?*anyopaque,
            _: ?[*]?*anyopaque,
        ) callconv(.c) cuda.abi.Result {
            ex_calls += 1;
            if (cfg.attrs) |attrs| {
                for (0..cfg.num_attrs) |i| {
                    if (attrs[i].id == .programmatic_stream_serialization and attrs[i].value.int == 1) pdl_seen += 1;
                }
            }
            return cuda.abi.success;
        }
    };
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernelEx = FakeEx.launchEx;
    const fn_h: Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const funcs: Funcs = .{
        .scatter_vis_wide = fn_h,
        .rmsnorm = fn_h,
        .add_rmsnorm = fn_h,
        .add_inplace = fn_h,
        .rope2d_pack = fn_h,
        .fn_attn = fn_h,
        .fn_swiglu = fn_h,
        .patch_merge = fn_h,
        .gelu_tanh = fn_h,
        .pdl = true,
    };
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(2) };
    const r = Ref{ .ptr = 0x1000 };
    FakeEx.ex_calls = 0;
    FakeEx.pdl_seen = 0;
    try funcs.rmsNorm(s, r, r, r, 4, 2048, 1e-5);
    try funcs.attn(s, r, r, r, r, 16, 16, 0.088);
    try funcs.geluTanh(s, r, 3072);
    try t.expectEqual(@as(usize, 3), FakeEx.ex_calls);
    try t.expectEqual(@as(usize, 3), FakeEx.pdl_seen);
    try t.expect(!supportsPdl(89));
    try t.expect(supportsPdl(90));
    try t.expect(supportsPdl(120));
    try t.expect(supportsPdl(121));
}
