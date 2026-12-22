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
        const chunk_end = chunk_start + rows;
        var any = false;
        for (spans) |sp| {
            const s_beg = @max(chunk_start, sp.at);
            const s_end = @min(chunk_end, sp.at + sp.tokens);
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
            try launch(f.scatter_vis_wide, .{ .grid = .{ .x = ((D >> 3) + 255) / 256, .y = count }, .block = .{ .x = 256 } }, s, &args);
            any = true;
        }
        return any;
    }

    pub fn rmsNorm(f: *const Funcs, s: Stream, x: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(w.ptr);
        args.add(y.ptr);
        args.add(VisNormArgs{ .rows = rows, .D = D, .eps = eps });
        try launch(f.rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn addRmsNorm(f: *const Funcs, s: Stream, x: Ref, upd: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(upd.ptr);
        args.add(w.ptr);
        args.add(y.ptr);
        args.add(VisNormArgs{ .rows = rows, .D = D, .eps = eps });
        try launch(f.add_rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn addInplace(f: *const Funcs, s: Stream, x: Ref, upd: Ref, rows: u32, D: u32) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(upd.ptr);
        args.add(VisAddArgs{ .rows = rows, .D = D });
        try launch(f.add_inplace, .{ .grid = .{ .x = ((D >> 2) + 255) / 256, .y = rows }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn rope2dPack(f: *const Funcs, s: Stream, qkv: Ref, qh: Ref, kh: Ref, vh: Ref, N: u32, H: u32, gw: u32, theta: f32) !void {
        var args = Args{};
        args.add(qkv.ptr);
        args.add(qh.ptr);
        args.add(kh.ptr);
        args.add(vh.ptr);
        args.add(VisRopeArgs{ .N = N, .H = H, .gw = gw, .half_mode = 0, .theta = theta });
        try launch(f.rope2d_pack, .{ .grid = .{ .x = N, .y = H }, .block = .{ .x = 64 } }, s, &args);
    }

    pub fn attn(f: *const Funcs, s: Stream, qh: Ref, kh: Ref, vh: Ref, out: Ref, N: u32, H: u32, scale: f32) !void {
        var args = Args{};
        args.add(qh.ptr);
        args.add(kh.ptr);
        args.add(vh.ptr);
        args.add(out.ptr);
        args.add(VisAttnArgs{ .N = N, .H = H, .scale = scale });
        try launch(f.fn_attn, .{ .grid = .{ .x = (H + 3) / 4, .y = N }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn swiglu(f: *const Funcs, s: Stream, gate_up: Ref, out: Ref, N: u32, I: u32) !void {
        var args = Args{};
        args.add(gate_up.ptr);
        args.add(out.ptr);
        args.add(VisSwigluArgs{ .N = N, .I = I });
        try launch(f.fn_swiglu, .{ .grid = .{ .x = ((I >> 2) + 255) / 256, .y = N }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn patchMerge(f: *const Funcs, s: Stream, x: Ref, out: Ref, gh: u32, gw: u32, D: u32) !void {
        const tokens = (gh / 2) * (gw / 2);
        var args = Args{};
        args.add(x.ptr);
        args.add(out.ptr);
        args.add(VisMergeArgs{ .gh = gh, .gw = gw, .D = D });
        try launch(f.patch_merge, .{ .grid = .{ .x = (D * 4 + 255) / 256, .y = tokens }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn geluTanh(f: *const Funcs, s: Stream, x: Ref, total4: u32) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(VisGeluArgs{ .total4 = total4 });
        try launch(f.gelu_tanh, .{ .grid = .{ .x = (total4 + 255) / 256 }, .block = .{ .x = 256 } }, s, &args);
    }
};
