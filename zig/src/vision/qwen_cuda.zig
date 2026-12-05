//! The Qwen-VL tower on CUDA (transformers' Qwen3_5VisionModel, bf16) that Qwen3.5/3.8 and Flash Next both run.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");

const vl = core.qwen_vl;
const lt = cuda.cublaslt;
const DeviceBuffer = cuda.DeviceBuffer;
const weights = @import("qwen_cuda_weights.zig");
const nvjpeg_mod = @import("qwen_cuda_nvjpeg.zig");

/// What every Qwen3.5/3.8 tower shares (vision_config); its width, heads, depth and MLP are the checkpoint's.
pub const patch = weights.patch;
pub const temporal = weights.temporal;
pub const merge = 2;
pub const channels = weights.channels;
pub const patch_width = weights.patch_width; // 1536
pub const grid_side = weights.grid_side; // sqrt(num_position_embeddings 2304)
pub const eps: f32 = 1e-6;
/// Blocks a tower has at most; its heads are 64 or 72 wide (qwen_vision.cu's attention instances).
pub const max_depth = 32;
/// One tower call's patches at most: a 4,096-token image's.
pub const max_patches = 16384;
const workspace_bytes = 32 << 20;

/// The tower's shape and its placeholders' ids, from core/qwen_vl's settings of the checkpoint.
pub const Config = struct {
    hidden: usize,
    heads: usize,
    depth: usize,
    intermediate: usize,
    out_hidden: usize,
    image_token: u32,
    vision_start: u32,
    vision_end: u32,
    video_token: ?u32 = null, // a prompt holding it is refused where video is not served
    rescale: f64 = 1.0 / 255.0,
    mean: [3]f32 = .{ 0.5, 0.5, 0.5 },
    std: [3]f32 = .{ 0.5, 0.5, 0.5 },

    pub fn headDim(c: Config) usize {
        return c.hidden / c.heads;
    }

    /// The merger's width: four merge-ordered rows read as one.
    pub fn merged(c: Config) usize {
        return c.hidden * merge * merge;
    }

    /// `vc` as this tower runs it; config.json's text M-RoPE must be qwen35.cu's (interleaved 11, 11, 10).
    pub fn of(gpa: std.mem.Allocator, vc: vl.Config, config_json: []const u8) !Config {
        const geometry = vc.patch == patch and vc.temporal == temporal and vc.merge == merge;
        if (!geometry or vc.positions != grid_side * grid_side) return error.UnsupportedQwenVision;
        if (vc.depth > max_depth or (vc.headDim() != 64 and vc.headDim() != 72)) return error.UnsupportedQwenVision;
        return .{
            .hidden = vc.hidden,
            .heads = vc.heads,
            .depth = vc.depth,
            .intermediate = vc.intermediate,
            .out_hidden = vc.out_hidden,
            .image_token = vc.image_token,
            .vision_start = vc.vision_start,
            .vision_end = vc.vision_end,
            .video_token = try textRope(gpa, config_json),
            .rescale = vc.rescale,
            .mean = vc.mean,
            .std = vc.std,
        };
    }
};

/// qwen35.cu's rotate takes interleaved M-RoPE over sections 11, 11 and 10 only; the video token's id if given.
fn textRope(gpa: std.mem.Allocator, config_json: []const u8) !?u32 {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch
        return error.UnsupportedQwenVision;
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedQwenVision;
    const root = parsed.value.object;
    var video: ?u32 = null;
    if (root.get("video_token_id")) |v| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.UnsupportedQwenVision;
        const id: u32 = @intCast(v.integer);
        video = id;
    }
    const tc = root.get("text_config");
    const text = if (tc != null and tc.? == .object) tc.?.object else root;
    const rope = text.get("rope_parameters") orelse return error.UnsupportedQwenVision;
    if (rope != .object) return error.UnsupportedQwenVision;
    const inter = rope.object.get("mrope_interleaved") orelse return error.UnsupportedQwenVision;
    const sec = rope.object.get("mrope_section") orelse return error.UnsupportedQwenVision;
    if (inter != .bool or !inter.bool or sec != .array or sec.array.items.len != 3) return error.UnsupportedQwenVision;
    for (sec.array.items, [_]i64{ 11, 11, 10 }) |x, want|
        if (x != .integer or x.integer != want) return error.UnsupportedQwenVision;
    return video;
}

/// --vision's limits (native/cuda.zig's): image tokens a request holds in all, and images.
pub const Limits = struct { image_tokens: u32, max_images: u32 };

/// A checkpoint's tower and its image processor (core/qwen_vl), read before any CUDA work.
pub const Settings = struct {
    tower: Config,
    processor: vl.Config,

    /// config.json with its processor files in `dir`; null without config.json or a vision_config.
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?Settings {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const config = try readFile(a, io, dir, "config.json") orelse return null;
        const pre = try readFile(a, io, dir, "preprocessor_config.json");
        const proc = try readFile(a, io, dir, "processor_config.json");
        const parsed = vl.Config.parse(a, config, pre, proc) catch |e|
            return if (e == error.OutOfMemory) e else error.UnsupportedQwenVision;
        const processor = parsed orelse return null;
        return .{ .tower = try Config.of(gpa, processor, config), .processor = processor };
    }

    /// An image's bytes to the tower's patches, at most `max_tokens` and one tower call's tokens.
    pub fn prepare(s: *const Settings, io: std.Io, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !vl.geometry.Prepared {
        return vl.geometry.prepare(io, a, bytes, s.processor, @min(max_tokens, max_patches / (merge * merge)));
    }
};

/// What the server's image requests reach: the checkpoint's processor (core/qwen_vl) and this tower.
pub const Vision = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    shared: vl.Config,
    tower: *Tower,
    limits: Limits,
    markers: [3]u32, // vision_start, image_pad, vision_end: text that spells one stays text

    /// The checkpoint's settings and tower for a model `width` wide; error.NoQwenVision without a vision_config.
    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        s: cuda.Stream,
        dir: []const u8,
        width: usize,
        limits: Limits,
    ) !*Vision {
        const settings = try Settings.read(gpa, io, dir) orelse return error.NoQwenVision;
        const c = settings.tower;
        if (c.out_hidden != width) return error.UnsupportedQwenVision;
        const v = try gpa.create(Vision);
        errdefer gpa.destroy(v);
        const tower = try Tower.load(gpa, io, d, s, dir, c);
        const markers = [3]u32{ c.vision_start, c.image_token, c.vision_end };
        v.* = .{ .gpa = gpa, .io = io, .shared = settings.processor, .tower = tower, .limits = limits, .markers = markers };
        return v;
    }

    pub fn deinit(v: *Vision) void {
        v.tower.deinit();
        v.gpa.destroy(v);
    }

    pub fn ids(v: *const Vision) vl.rope.Ids {
        return .{ .start = v.shared.vision_start, .image = v.shared.image_token, .end = v.shared.vision_end };
    }

    /// An image's bytes to the tower's patches (core/qwen_vl), at most `max_tokens` and one tower call's tokens.
    pub fn prepare(v: *const Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !vl.geometry.Prepared {
        return vl.geometry.prepare(v.io, a, bytes, v.shared, @min(max_tokens, max_patches / (merge * merge)));
    }

    /// The words for a prepare error the server cannot word (a JPEG library this machine lacks).
    pub const explain = vl.geometry.problem;
};

/// `name` in `dir`, or null when it is not there.
fn readFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]const u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch |e| switch (e) {
        error.FileNotFound => null,
        else => e,
    };
}

/// One image's patch grid (rows and columns of 16x16 patches, both even).
pub const Grid = struct { h: u32, w: u32 };

const Block = struct { norm1_w: u64, norm1_b: u64, qkv_w: u64, qkv_b: u64, proj_w: u64, proj_b: u64, norm2_w: u64, norm2_b: u64, fc1_w: u64, fc1_b: u64, fc2_w: u64, fc2_b: u64 };

const MxWeight = struct { q: u64 = 0, sf: u64 = 0 };
const MxBlock = struct { qkv: MxWeight = .{}, proj: MxWeight = .{}, fc1: MxWeight = .{}, fc2: MxWeight = .{} };

const Fns = struct {
    embed: cuda.Function,
    layernorm: cuda.Function,
    qkv_rope: cuda.Function,
    attention: cuda.Function,
    bias_gelu: cuda.Function,
    bias_residual: cuda.Function,
    bias_cast: cuda.Function,
};

const FastFns = struct {
    embed_bf16: ?cuda.Function = null,
    qkv_rope_bf16: ?cuda.Function = null,
    gelu_bf16: ?cuda.Function = null,
    residual_bf16: ?cuda.Function = null,
    f32_to_bf16: ?cuda.Function = null,
    quant_mxfp8: ?cuda.Function = null,
    res_ln: ?cuda.Function = null,
    ln_mx8: ?cuda.Function = null,
    res_ln_mx8: ?cuda.Function = null,
    resize_h_u8: ?cuda.Function = null,
    resize_v_patchify_bf16: ?cuda.Function = null,
    tc_attn: ?cuda.Function = null,
    tc_smem: u32 = 0,
};

const LtPlanKey = struct { m: u64, n: u64, k: u64, mx8: bool, gelu: bool };
const LtPlan = struct {
    desc: lt.MatmulDesc,
    a: lt.Layout,
    b: lt.Layout,
    c: lt.Layout,
    algo: lt.Algo,
    ws_need: usize,
    has_bias: bool,

    fn deinit(p: *LtPlan, api: lt.Api) void {
        _ = api.cublasLtMatrixLayoutDestroy(p.c);
        _ = api.cublasLtMatrixLayoutDestroy(p.b);
        _ = api.cublasLtMatrixLayoutDestroy(p.a);
        _ = api.cublasLtMatmulDescDestroy(p.desc);
    }
};

/// Persistent cuBLASLt handle + plan cache on Tower (eliminates per-image handle creation & heuristic search).
const LtCache = struct {
    gpa: std.mem.Allocator,
    lib: *const lt.Library,
    handle: lt.Handle = null,
    plans: std.AutoHashMapUnmanaged(LtPlanKey, LtPlan) = .empty,

    fn init(gpa: std.mem.Allocator, lib: *const lt.Library) !LtCache {
        return .{ .gpa = gpa, .lib = lib, .handle = try lt.createHandle(lib) };
    }

    fn deinit(c: *LtCache) void {
        var it = c.plans.valueIterator();
        while (it.next()) |p| p.deinit(c.lib.api);
        c.plans.deinit(c.gpa);
        if (c.handle != null) _ = c.lib.api.cublasLtDestroy(c.handle);
        c.* = undefined;
    }

    fn getPlan(c: *LtCache, m: usize, n: usize, k: usize, mx8: bool, gelu: bool, ws_limit: usize, sample_bias: u64, sample_sa: u64, sample_sb: u64) !*LtPlan {
        const key: LtPlanKey = .{ .m = m, .n = n, .k = k, .mx8 = mx8, .gelu = gelu };
        if (c.plans.getPtr(key)) |p| return p;
        const api = c.lib.api;
        var desc: lt.MatmulDesc = null;
        try c.lib.check(api.cublasLtMatmulDescCreate(&desc, lt.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(desc);
        const ta: c_int = @backingInt(lt.Op.t);
        const tb: c_int = @backingInt(lt.Op.n);
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_transb, &tb, @sizeOf(c_int)), "set transb");
        if (mx8) {
            const sm: c_int = lt.scale_vec32_ue8m0;
            try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_a_scale_mode, &sm, @sizeOf(c_int)), "set a_scale_mode");
            try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_b_scale_mode, &sm, @sizeOf(c_int)), "set b_scale_mode");
            try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_a_scale_pointer, &sample_sa, @sizeOf(u64)), "set a_scale_ptr");
            try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_b_scale_pointer, &sample_sb, @sizeOf(u64)), "set b_scale_ptr");
        }
        const ep: u32 = @backingInt(if (gelu) lt.Epilogue.gelu_bias else lt.Epilogue.bias);
        const bt: c_int = @intFromEnum(lt.DataType.bf16);
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_epilogue, &ep, @sizeOf(u32)), "set epilogue");
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_bias_pointer, &sample_bias, @sizeOf(u64)), "set bias_ptr");
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(desc, lt.desc_bias_data_type, &bt, @sizeOf(c_int)), "set bias_dtype");
        const in_dt: lt.DataType = if (mx8) .e4m3 else .bf16;
        var la: lt.Layout = null;
        var lb: lt.Layout = null;
        var lc: lt.Layout = null;
        try c.lib.check(api.cublasLtMatrixLayoutCreate(&la, in_dt, k, n, @intCast(k)), "layout W");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(la);
        try c.lib.check(api.cublasLtMatrixLayoutCreate(&lb, in_dt, k, m, @intCast(k)), "layout X");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(lb);
        try c.lib.check(api.cublasLtMatrixLayoutCreate(&lc, .bf16, n, m, @intCast(n)), "layout D");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(lc);
        var pref: lt.Preference = null;
        try c.lib.check(api.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const lim: u64 = ws_limit;
        try c.lib.check(api.cublasLtMatmulPreferenceSetAttribute(pref, lt.pref_max_workspace_bytes, &lim, @sizeOf(u64)), "set ws");
        var found: [1]lt.Heuristic = undefined;
        var count: c_int = 0;
        try c.lib.check(api.cublasLtMatmulAlgoGetHeuristic(c.handle, desc, la, lb, lc, lc, pref, 1, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        try c.plans.put(c.gpa, key, .{ .desc = desc, .a = la, .b = lb, .c = lc, .algo = found[0].algo, .ws_need = found[0].workspace_size, .has_bias = true });
        return c.plans.getPtr(key).?;
    }

    fn runBf16Bias(c: *LtCache, m: usize, n: usize, k: usize, x: u64, w: u64, bias: u64, out: u64, ws: u64, ws_len: usize, s: cuda.Stream) !void {
        const p = try c.getPlan(m, n, k, false, false, ws_len, bias, 0, 0);
        if (ws_len < p.ws_need) return error.Invalid;
        const api = c.lib.api;
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt.desc_bias_pointer, &bias, @sizeOf(u64)), "set bias");
        const one: f32 = 1;
        const zero: f32 = 0;
        try c.lib.check(api.cublasLtMatmul(c.handle, p.desc, &one, w, p.a, x, p.b, &zero, out, p.c, out, p.c, &p.algo, ws, ws_len, s.handle), "cublasLtMatmul");
    }

    fn runMx8Bias(c: *LtCache, m: usize, n: usize, k: usize, x_q: u64, x_sf: u64, w_q: u64, w_sf: u64, bias: u64, out: u64, ws: u64, ws_len: usize, s: cuda.Stream, gelu: bool) !void {
        const p = try c.getPlan(m, n, k, true, gelu, ws_len, bias, w_sf, x_sf);
        if (ws_len < p.ws_need) return error.Invalid;
        const api = c.lib.api;
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set a_scale");
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set b_scale");
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt.desc_bias_pointer, &bias, @sizeOf(u64)), "set bias");
        const one: f32 = 1;
        const zero: f32 = 0;
        try c.lib.check(api.cublasLtMatmul(c.handle, p.desc, &one, w_q, p.a, x_q, p.b, &zero, out, p.c, out, p.c, &p.algo, ws, ws_len, s.handle), "cublasLtMatmul");
    }
};

fn envOff(name: [*:0]const u8) bool {
    const v = std.c.getenv(name) orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "0");
}

fn envOn(name: [*:0]const u8) bool {
    const v = std.c.getenv(name) orelse return false;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

fn mx8Eligible(n: usize, k: usize) bool {
    return n >= 16 and k >= 128 and (n % 16 == 0) and (k % 128 == 0);
}

fn mx8Size(rows: usize, cols: usize) struct { q: usize, sf: usize } {
    const rp = (rows + 127) & ~@as(usize, 127);
    const cp = ((cols / 32) + 3) & ~@as(usize, 3);
    return .{ .q = aligned(rows * cols), .sf = aligned(rp * cp) };
}

/// The tower's weights and one call's scratch in one allocation, its kernels; `encode` turns patches into model rows.
pub const Tower = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s: cuda.Stream,
    c: Config,
    mod: cuda.Module,
    f: Fns,
    fast: FastFns = .{},
    lib: lt.Library,
    lt_cache: ?LtCache = null,
    nvjpeg: ?nvjpeg_mod.NvJpeg = null,
    gpu_prep_enabled: bool = false,
    arena: DeviceBuffer,
    mx8_buf: ?DeviceBuffer = null,
    mx8_on: bool = false,
    mx8_patch: MxWeight = .{},
    mx8_blocks: [max_depth]MxBlock = @splat(.{}),
    mx8_fc1: MxWeight = .{},
    mx8_fc2: MxWeight = .{},
    at: usize = 0,
    scratch: u64 = 0,
    patch_w: u64 = 0,
    patch_b: u64 = 0,
    pos: u64 = 0,
    blocks: [max_depth]Block = undefined,
    merger_norm_w: u64 = 0,
    merger_norm_b: u64 = 0,
    fc1_w: u64 = 0,
    fc1_b: u64 = 0,
    fc2_w: u64 = 0,
    fc2_b: u64 = 0,
    inv: u64 = 0,
    norm_lut: u64 = 0,

    pub fn gpuPrepOn(t: *const Tower) bool {
        return t.gpu_prep_enabled;
    }

    pub fn nvjpegOn(t: *const Tower) bool {
        return t.nvjpeg != null;
    }

    /// The checkpoint's vision tensors (bf16) on stream `s`; the patch convolution's weight as [C, T, y, x] rows.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8, c: Config) !*Tower {
        const t = try gpa.create(Tower);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .io = io, .d = d, .s = s, .c = c, .mod = undefined, .f = undefined, .lib = undefined, .arena = undefined };
        t.lib = try lt.Library.open();
        errdefer t.lib.close();
        t.mod = try cuda.Module.load(d, cuda.kernels.qwen_vision);
        errdefer t.mod.unload();
        inline for (@typeInfo(Fns).@"struct".field_names) |name| @field(t.f, name) = try t.mod.function(if (comptime std.mem.eql(u8, name, "attention")) "tf_qv_attention72" else "tf_qv_" ++ name);
        if (c.headDim() == 64) t.f.attention = try t.mod.function("tf_qv_attention64");
        t.fast.embed_bf16 = t.mod.function("tf_qv_embed_bf16") catch null;
        t.fast.qkv_rope_bf16 = t.mod.function("tf_qv_qkv_rope_bf16") catch null;
        t.fast.gelu_bf16 = t.mod.function("tf_qv_gelu_bf16") catch null;
        t.fast.residual_bf16 = t.mod.function("tf_qv_residual_bf16") catch null;
        t.fast.f32_to_bf16 = t.mod.function("tf_qv_f32_to_bf16") catch null;
        t.fast.quant_mxfp8 = t.mod.function("tf_qv_quant_mxfp8") catch null;
        t.fast.res_ln = t.mod.function("tf_qv_res_ln") catch null;
        t.fast.ln_mx8 = t.mod.function("tf_qv_ln_mx8") catch null;
        t.fast.res_ln_mx8 = t.mod.function("tf_qv_res_ln_mx8") catch null;
        t.fast.resize_h_u8 = t.mod.function("tf_qv_resize_h_u8") catch null;
        t.fast.resize_v_patchify_bf16 = t.mod.function("tf_qv_resize_v_patchify_bf16") catch null;
        const cap = d.capability(0) catch 0;
        if (cap == 110 and !envOff("TF_THOR_VISION_TC")) {
            const tc_name = if (c.headDim() == 64) "tf_qv_attention64_tc" else "tf_qv_attention72_tc";
            const smem: u32 = if (c.headDim() == 64) (2 * 16384 + 2 * 16384 + 2 * 32768 + 256) else (2 * 32768 + 2 * 32768 + 2 * 32768 + 256);
            if (t.mod.function(tc_name)) |fn_tc| {
                if (fn_tc.allowDynamicShared(smem)) {
                    t.fast.tc_attn = fn_tc;
                    t.fast.tc_smem = smem;
                } else |_| {}
            } else |_| {}
        }
        t.arena = try DeviceBuffer.alloc(d, weightBytes(c) + scratchBytes(c, max_patches));
        errdefer t.arena.free();
        try t.arena.fill8(0, null); // touched once now: the driver commits memory on first touch, slowly
        try weights.load(gpa, io, dir, c, t);
        var inv: [72 / 4]f32 = undefined;
        invFreq(inv[0 .. c.headDim() / 4], c.headDim());
        t.inv = try t.put(std.mem.sliceAsBytes(inv[0 .. c.headDim() / 4]));
        const norm_f32 = core.picture.normalize.table(.fused, c.rescale, c.mean, c.std);
        var norm_bf16: [3 * 256]u16 = undefined;
        for (0..3) |ch| for (0..256) |v| {
            norm_bf16[ch * 256 + v] = bf16(norm_f32[ch][v]);
        };
        t.norm_lut = try t.put(std.mem.sliceAsBytes(&norm_bf16));
        t.scratch = try t.take(scratchBytes(c, max_patches));
        t.lt_cache = try LtCache.init(gpa, &t.lib);
        errdefer if (t.lt_cache) |*lc| lc.deinit();
        // Opt-in MXFP8 ViT linears when --mxfp8 (TF_THOR_DENSE_MXFP8=1); strictly OFF on --exact.
        if (cap == 110 and envOn("TF_THOR_DENSE_MXFP8") and !envOff("TF_THOR_VISION_MXFP8") and t.fast.quant_mxfp8 != null) {
            t.initMx8Weights() catch |e| {
                std.log.warn("qwen vision: MXFP8 weight quant skipped ({s}); staying BF16", .{@errorName(e)});
            };
        }
        t.gpu_prep_enabled = (cap == 110 and !envOff("TF_THOR_GPU_PREP") and t.fast.resize_h_u8 != null and t.fast.resize_v_patchify_bf16 != null);
        // Hardware nvJPEG active in --mxfp8 mode (or explicit TF_THOR_NVJPEG=1); --exact stays bit-exact libturbojpeg + bit-exact GPU resize.
        if (t.gpu_prep_enabled and (t.mx8_on or envOn("TF_THOR_NVJPEG")) and !envOff("TF_THOR_NVJPEG")) {
            t.nvjpeg = nvjpeg_mod.NvJpeg.open();
        }
        if (t.fast.tc_attn != null) {
            std.log.info("qwen vision: sm_110a tcgen05 attention (BT=128) + persistent cuBLASLt (MXFP8={}, gpu_prep={}, nvjpeg={})", .{ t.mx8_on, t.gpu_prep_enabled, t.nvjpeg != null });
        }
        return t;
    }

    fn initMx8Weights(t: *Tower) !void {
        const c = t.c;
        const hidden = c.hidden;
        const inter = c.intermediate;
        const merged = c.merged();
        var total: usize = 0;
        const addSz = struct {
            fn f(tot: *usize, n: usize, k: usize) void {
                if (!mx8Eligible(n, k)) return;
                const s = mx8Size(n, k);
                tot.* += s.q + s.sf;
            }
        }.f;
        addSz(&total, hidden, patch_width);
        for (0..c.depth) |_| {
            addSz(&total, 3 * hidden, hidden);
            addSz(&total, hidden, hidden);
            addSz(&total, inter, hidden);
            addSz(&total, hidden, inter);
        }
        addSz(&total, merged, merged);
        addSz(&total, c.out_hidden, merged);
        if (total == 0) return;
        var buf = try DeviceBuffer.alloc(t.d, total);
        errdefer buf.free();
        var cur: u64 = buf.ptr;
        const qfn = t.fast.quant_mxfp8.?;
        const quantOne = struct {
            fn f(tw: *Tower, qf: cuda.Function, cursor: *u64, src: u64, n: usize, k: usize) !MxWeight {
                if (!mx8Eligible(n, k)) return .{};
                const sz = mx8Size(n, k);
                const wq = cursor.*;
                cursor.* += sz.q;
                const wsf = cursor.*;
                cursor.* += sz.sf;
                try tw.launchQuantMx8(qf, src, wq, wsf, n, k);
                return .{ .q = wq, .sf = wsf };
            }
        }.f;
        t.mx8_patch = try quantOne(t, qfn, &cur, t.patch_w, hidden, patch_width);
        for (t.blocks[0..c.depth], 0..) |b, i| {
            t.mx8_blocks[i].qkv = try quantOne(t, qfn, &cur, b.qkv_w, 3 * hidden, hidden);
            t.mx8_blocks[i].proj = try quantOne(t, qfn, &cur, b.proj_w, hidden, hidden);
            t.mx8_blocks[i].fc1 = try quantOne(t, qfn, &cur, b.fc1_w, inter, hidden);
            t.mx8_blocks[i].fc2 = try quantOne(t, qfn, &cur, b.fc2_w, hidden, inter);
        }
        t.mx8_fc1 = try quantOne(t, qfn, &cur, t.fc1_w, merged, merged);
        t.mx8_fc2 = try quantOne(t, qfn, &cur, t.fc2_w, c.out_hidden, merged);
        try t.s.synchronize();
        t.mx8_buf = buf;
        t.mx8_on = true;
    }

    fn launchQuantMx8(t: *Tower, qfn: cuda.Function, src: u64, out_q: u64, out_sf: u64, m: usize, k: usize) !void {
        const rp = (m + 127) & ~@as(usize, 127);
        const total_threads = rp * (k / 32) * 4;
        const blocks = @min(@as(usize, 4096), (total_threads + 255) / 256);
        try t.go(qfn, blocks, 1, 256, .{ src, out_q, out_sf, int(m), int(k) });
    }

    pub fn deinit(t: *Tower) void {
        if (t.nvjpeg) |*nj| nj.deinit();
        if (t.lt_cache) |*lc| lc.deinit();
        if (t.mx8_buf) |*mb| mb.free();
        t.arena.free();
        t.mod.unload();
        t.lib.close();
        t.gpa.destroy(t);
    }

    /// The weights' bytes in the arena (each allocation 256-byte aligned).
    pub fn weightBytes(c: Config) usize {
        const a = aligned;
        const hidden = c.hidden;
        const intermediate = c.intermediate;
        const merged = c.merged();
        const out_hidden = c.out_hidden;
        var n: usize = a(hidden * patch_width * 2) + a(hidden * 2) + a(grid_side * grid_side * hidden * 2);
        n += c.depth * (4 * a(hidden * 2) + a(3 * hidden * hidden * 2) + a(3 * hidden * 2) + a(hidden * hidden * 2) + a(hidden * 2) + a(intermediate * hidden * 2) + a(intermediate * 2) + a(hidden * intermediate * 2) + a(hidden * 2));
        n += 2 * a(hidden * 2) + a(merged * merged * 2) + a(merged * 2) + a(out_hidden * merged * 2) + a(out_hidden * 2);
        return n + a(c.headDim() / 4 * 4) + a(3 * 256 * 2);
    }

    /// The scratch one tower call of `n` patches needs, in bytes (the patches' bf16 copy included).
    pub fn scratchBytes(c: Config, n: usize) usize {
        const hidden = c.hidden;
        const intermediate = c.intermediate;
        return n * patch_width * 2 + // patches
            2 * n * hidden * 2 + // x, h
            n * @max(3 * hidden, intermediate) * 4 + // fp32 Linear out / bf16 + mx8 x_q/x_sf scratch
            3 * n * hidden * 2 + // q, k, v
            n * hidden * 2 + // attention out
            n * @max(intermediate, hidden) * 2 + // gelu rows
            n * (2 + 4) * 4 + n * 4 * 4 + // hw, idx, weights
            4096 + // tcgen05 varlen attention tile table (up to 256 int4 tiles)
            16 * 256 + workspace_bytes;
    }

    fn take(t: *Tower, len: usize) !u64 {
        const at = aligned(t.at);
        if (at + len > t.arena.len) return error.ArenaExhausted;
        t.at = at + len;
        return t.arena.ptr + at;
    }

    /// `bytes` into the arena; a failed wait drains before load's frees of the host rows or the mapped checkpoint.
    pub fn put(t: *Tower, bytes: []const u8) !u64 {
        const p = try t.take(bytes.len);
        try @import("qwen_completion.zig").upload(t.arena, p - t.arena.ptr, bytes);
        return p;
    }

    fn upload(t: *Tower, dst: u64, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        // Chunk uploads to <= 16 MB so copy_source always reuses its 64 MB pinned staging pool (zero cuMemHostAlloc syscalls).
        const max_chunk: usize = 16 << 20;
        var off: usize = 0;
        while (off < bytes.len) {
            const chunk = @min(max_chunk, bytes.len - off);
            try cuda.copy_source.enqueue(t.d, dst + off, bytes[off..][0..chunk], t.s);
            off += chunk;
        }
    }

    const Tile4 = extern struct { s0: i32, len: i32, qoff: i32, pad: i32 };

    const GpuTaps = struct {
        src_w: u32 = 0,
        src_h: u32 = 0,
        dst_w: u32 = 0,
        dst_h: u32 = 0,
        h_first: u64 = 0,
        h_count: u64 = 0,
        h_weights: u64 = 0,
        h_size: i32 = 0,
        h_bits: i32 = 0,
        v_first: u64 = 0,
        v_count: u64 = 0,
        v_weights: u64 = 0,
        v_size: i32 = 0,
        v_bits: i32 = 0,
    };

    fn uploadTaps(t: *Tower, tap_base: u64, tap_cap: usize, src_w: u32, src_h: u32, dst_w: u32, dst_h: u32, cache: *GpuTaps) !void {
        if (cache.src_w == src_w and cache.src_h == src_h and cache.dst_w == dst_w and cache.dst_h == dst_h) return;
        var cur: u64 = tap_base;
        const lim: u64 = tap_base + tap_cap;
        const allocDev = struct {
            fn f(p: *u64, end_addr: u64, len: usize) !u64 {
                const r = p.*;
                const next = r + aligned(len);
                if (next > end_addr) return error.ArenaExhausted;
                p.* = next;
                return r;
            }
        }.f;
        var next_cache: GpuTaps = .{ .src_w = src_w, .src_h = src_h, .dst_w = dst_w, .dst_h = dst_h };
        if (dst_w != src_w) {
            var ht = try core.picture.resample.Taps.init(t.gpa, .torch, .bicubic, src_w, dst_w);
            defer ht.deinit(t.gpa);
            const tmp = try t.gpa.alloc(i32, dst_w);
            defer t.gpa.free(tmp);
            next_cache.h_first = try allocDev(&cur, lim, @as(usize, dst_w) * 4);
            for (tmp, ht.first) |*o, v| o.* = @intCast(v);
            try t.upload(next_cache.h_first, std.mem.sliceAsBytes(tmp));
            next_cache.h_count = try allocDev(&cur, lim, @as(usize, dst_w) * 4);
            for (tmp, ht.count) |*o, v| o.* = @intCast(v);
            try t.upload(next_cache.h_count, std.mem.sliceAsBytes(tmp));
            next_cache.h_weights = try allocDev(&cur, lim, ht.weights.len * 4);
            try t.upload(next_cache.h_weights, std.mem.sliceAsBytes(ht.weights));
            next_cache.h_size = @intCast(ht.size);
            next_cache.h_bits = @intCast(ht.bits);
        }
        if (dst_h != src_h) {
            var vt = try core.picture.resample.Taps.init(t.gpa, .torch, .bicubic, src_h, dst_h);
            defer vt.deinit(t.gpa);
            const tmp = try t.gpa.alloc(i32, dst_h);
            defer t.gpa.free(tmp);
            next_cache.v_first = try allocDev(&cur, lim, @as(usize, dst_h) * 4);
            for (tmp, vt.first) |*o, v| o.* = @intCast(v);
            try t.upload(next_cache.v_first, std.mem.sliceAsBytes(tmp));
            next_cache.v_count = try allocDev(&cur, lim, @as(usize, dst_h) * 4);
            for (tmp, vt.count) |*o, v| o.* = @intCast(v);
            try t.upload(next_cache.v_count, std.mem.sliceAsBytes(tmp));
            next_cache.v_weights = try allocDev(&cur, lim, vt.weights.len * 4);
            try t.upload(next_cache.v_weights, std.mem.sliceAsBytes(vt.weights));
            next_cache.v_size = @intCast(vt.size);
            next_cache.v_bits = @intCast(vt.bits);
        }
        cache.* = next_cache;
    }

    fn gpuResizePatchify(
        t: *Tower,
        d_src0: u64,
        d_src1: u64,
        src_stride: usize,
        src_w: u32,
        src_h: u32,
        gh: u32,
        gw: u32,
        d_px_out: u64,
        d_mid_base: u64,
        mid_cap: usize,
        tap_base: u64,
        tap_cap: usize,
        tap_cache: *GpuTaps,
    ) !void {
        const dst_w: u32 = gw * patch;
        const dst_h: u32 = gh * patch;
        try t.uploadTaps(tap_base, tap_cap, src_w, src_h, dst_w, dst_h, tap_cache);
        var mid0 = d_src0;
        var mid1 = d_src1;
        var mid_stride: usize = src_stride;
        if (dst_w != src_w) {
            const one_mid = aligned(@as(usize, dst_w) * src_h * 3);
            const need_mid = if (d_src1 == d_src0) one_mid else 2 * one_mid;
            if (need_mid > mid_cap) return error.ArenaExhausted;
            mid0 = d_mid_base;
            mid_stride = @as(usize, dst_w) * 3;
            const gx: u32 = (dst_w + 31) / 32;
            const gy: u32 = (src_h + 7) / 8;
            const hfn = t.fast.resize_h_u8.?;
            {
                var a: cuda.Args = .{};
                inline for (.{ d_src0, int(src_stride), int(src_h), mid0, int(dst_w), tap_cache.h_first, tap_cache.h_count, tap_cache.h_weights, tap_cache.h_size, tap_cache.h_bits }) |arg| a.add(arg);
                try cuda.launch.launch(hfn, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 32, .y = 8 } }, t.s, &a);
            }
            if (d_src1 != d_src0) {
                mid1 = d_mid_base + one_mid;
                var a: cuda.Args = .{};
                inline for (.{ d_src1, int(src_stride), int(src_h), mid1, int(dst_w), tap_cache.h_first, tap_cache.h_count, tap_cache.h_weights, tap_cache.h_size, tap_cache.h_bits }) |arg| a.add(arg);
                try cuda.launch.launch(hfn, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 32, .y = 8 } }, t.s, &a);
            } else {
                mid1 = mid0;
            }
        }
        const vfn = t.fast.resize_v_patchify_bf16.?;
        const n_patches: usize = @as(usize, gh) * gw;
        try t.go(vfn, n_patches, 1, 256, .{ mid0, int(mid_stride), mid1, int(mid_stride), d_px_out, int(gh), int(gw), tap_cache.v_first, tap_cache.v_count, tap_cache.v_weights, tap_cache.v_size, tap_cache.v_bits, t.norm_lut });
    }

    /// Images' patches (fp32, merge order) to merged bf16 [sum(h * w) / 4, out_hidden] at `out`, each image on its own.
    pub fn encode(t: *Tower, pixels: []const f32, grids: []const Grid, out: u64) !void {
        if (t.lt_cache != null and t.fast.embed_bf16 != null and t.fast.qkv_rope_bf16 != null and t.fast.gelu_bf16 != null and t.fast.residual_bf16 != null and t.fast.f32_to_bf16 != null) {
            return t.encodeBatch(&.{pixels}, grids, out);
        }
        return t.encodeWith(pixels, grids, out, Gemms);
    }

    /// Fast sm_110a / hardware nvJPEG / GPU preprocess batched encode over `lanes.stream.Image` items.
    pub fn encodeBatchImages(t: *Tower, images: []const lanes.stream.Image, out: u64) !void {
        if (images.len == 0) return error.BadImagePatches;
        // If no item carries raw payloads, delegate directly to encodeBatch.
        var any_raw = false;
        for (images) |im| if (im.raw != null) {
            any_raw = true;
            break;
        };
        if (!any_raw) {
            const chunks = try t.gpa.alloc([]const f32, images.len);
            defer t.gpa.free(chunks);
            const grids = try t.gpa.alloc(Grid, images.len);
            defer t.gpa.free(grids);
            for (images, 0..) |im, i| {
                chunks[i] = im.pixels;
                grids[i] = .{ .h = im.gh, .w = im.gw };
            }
            return t.encodeBatch(chunks, grids, out);
        }
        if (t.lt_cache == null or t.fast.embed_bf16 == null or t.fast.qkv_rope_bf16 == null or t.fast.gelu_bf16 == null or t.fast.residual_bf16 == null or t.fast.f32_to_bf16 == null or !t.gpu_prep_enabled) {
            return error.UnsupportedQwenVision;
        }
        const gpa = t.gpa;
        const c = t.c;
        var n: usize = 0;
        const grids = try gpa.alloc(Grid, images.len);
        defer gpa.free(grids);
        for (images, 0..) |im, i| {
            if (im.gh == 0 or im.gw == 0 or im.gh % merge != 0 or im.gw % merge != 0) return error.BadImageGrid;
            grids[i] = .{ .h = im.gh, .w = im.gw };
            n += @as(usize, im.gh) * im.gw;
        }
        if (n == 0 or n > max_patches) return error.BadImagePatches;

        const d_px = t.scratch;
        const d_px_bytes = aligned(n * patch_width * 2);
        const scratch_end = t.scratch + scratchBytes(c, max_patches);
        const tap_cap: usize = 4 << 20;
        const tap_base = scratch_end - tap_cap;
        const prep_base = d_px + d_px_bytes;
        const prep_cap = @as(usize, @intCast(tap_base - prep_base));

        errdefer @import("qwen_completion.zig").drain(t.d, t.s);

        // If 2+ items are raw JPEGs and hardware nvJPEG is active, batch-decode all JPEGs directly into GPU VRAM!
        const jpg_dev = try gpa.alloc(u64, images.len);
        defer gpa.free(jpg_dev);
        @memset(jpg_dev, 0);
        var work_base = prep_base;
        if (t.nvjpeg) |*nj| {
            var j_idx: std.ArrayList(usize) = .empty;
            defer j_idx.deinit(gpa);
            var j_bytes: std.ArrayList([]const u8) = .empty;
            defer j_bytes.deinit(gpa);
            var j_devs: std.ArrayList(u64) = .empty;
            defer j_devs.deinit(gpa);
            var j_pitches: std.ArrayList(usize) = .empty;
            defer j_pitches.deinit(gpa);
            var j_cur = prep_base;
            const j_lim = prep_base + prep_cap / 2;
            var fit_all = true;
            for (images, 0..) |im, i| {
                if (im.raw) |raw| switch (raw) {
                    .jpeg => |jb| {
                        const need = aligned(@as(usize, jb.width) * jb.height * 3);
                        if (j_cur + need > j_lim) {
                            fit_all = false;
                            break;
                        }
                        try j_idx.append(gpa, i);
                        try j_bytes.append(gpa, jb.bytes);
                        try j_devs.append(gpa, j_cur);
                        try j_pitches.append(gpa, @as(usize, jb.width) * 3);
                        j_cur += need;
                    },
                    .rgb => {},
                };
            }
            if (fit_all and j_idx.items.len >= 2) {
                if (nj.decodeBatch(gpa, j_bytes.items, j_devs.items, j_pitches.items, t.s)) {
                    for (j_idx.items, j_devs.items) |idx_i, dev_p| jpg_dev[idx_i] = dev_p;
                    work_base = j_cur;
                }
            }
        }

        const work_cap = @as(usize, @intCast(tap_base - work_base));
        var tap_cache: GpuTaps = .{};
        var patch_off: usize = 0;
        for (images, 0..) |im, i| {
            const im_patches: usize = @as(usize, im.gh) * im.gw;
            const d_px_dst = d_px + patch_off * patch_width * 2;
            if (im.raw) |raw| {
                switch (raw) {
                    .jpeg => |jb| {
                        const rgb_bytes = aligned(@as(usize, jb.width) * jb.height * 3);
                        var d_src: u64 = jpg_dev[i];
                        var mid_base = work_base;
                        var mid_cap = work_cap;
                        if (d_src == 0) {
                            if (rgb_bytes >= work_cap) return error.ArenaExhausted;
                            d_src = work_base;
                            mid_base = work_base + rgb_bytes;
                            mid_cap = work_cap - rgb_bytes;
                            const ok = if (t.nvjpeg) |*nj| nj.decodeOne(jb.bytes, d_src, @as(usize, jb.width) * 3, t.s) else false;
                            if (!ok) {
                                // Fallback to pinned libturbojpeg on CPU for unsupported subsampling/progressive JPEGs.
                                var dec = try core.picture.decode(t.io, gpa, jb.bytes);
                                defer dec.deinit(gpa);
                                try t.upload(d_src, dec.pixels);
                            }
                        }
                        try t.gpuResizePatchify(d_src, d_src, @as(usize, jb.width) * 3, jb.width, jb.height, im.gh, im.gw, d_px_dst, mid_base, mid_cap, tap_base, tap_cap, &tap_cache);
                    },
                    .rgb => |rb| {
                        const f0_bytes = aligned(rb.frame0.len);
                        const f1_bytes = if (rb.frame1) |f1| aligned(f1.len) else 0;
                        if (f0_bytes + f1_bytes >= work_cap) return error.ArenaExhausted;
                        const d_src0 = work_base;
                        try t.upload(d_src0, rb.frame0);
                        const d_src1 = if (rb.frame1) |f1| blk: {
                            const p1 = work_base + f0_bytes;
                            try t.upload(p1, f1);
                            break :blk p1;
                        } else d_src0;
                        const mid_base = work_base + f0_bytes + f1_bytes;
                        const mid_cap = work_cap - (f0_bytes + f1_bytes);
                        try t.gpuResizePatchify(d_src0, d_src1, rb.stride, rb.width, rb.height, im.gh, im.gw, d_px_dst, mid_base, mid_cap, tap_base, tap_cap, &tap_cache);
                    },
                }
            } else {
                const px_bytes = std.mem.sliceAsBytes(im.pixels);
                if (px_bytes.len > work_cap) return error.ArenaExhausted;
                try t.upload(work_base, px_bytes);
                const elems: i64 = @intCast(im_patches * patch_width);
                const cvt_blocks = @min(@as(usize, 4096), ((im_patches * patch_width + 3) / 4 + 255) / 256);
                try t.go(t.fast.f32_to_bf16.?, cvt_blocks, 1, 256, .{ work_base, d_px_dst, elems });
            }
            patch_off += im_patches;
        }
        try t.runTower(n, grids, out);
    }

    /// Fast sm_110a / persistent-cuBLASLt batched encode over one or more pixel chunks (up to max_patches total).
    pub fn encodeBatch(t: *Tower, chunks: []const []const f32, grids: []const Grid, out: u64) !void {
        if (t.lt_cache == null or t.fast.embed_bf16 == null or t.fast.qkv_rope_bf16 == null or t.fast.gelu_bf16 == null or t.fast.residual_bf16 == null or t.fast.f32_to_bf16 == null) {
            if (chunks.len == 1) return t.encodeWith(chunks[0], grids, out, Gemms);
            // Concatenate for legacy fallback
            var total_f: usize = 0;
            for (chunks) |ch| total_f += ch.len;
            const joined = try t.gpa.alloc(f32, total_f);
            defer t.gpa.free(joined);
            var off: usize = 0;
            for (chunks) |ch| {
                @memcpy(joined[off..][0..ch.len], ch);
                off += ch.len;
            }
            return t.encodeWith(joined, grids, out, Gemms);
        }
        var n: usize = 0;
        for (grids) |g| {
            if (g.h == 0 or g.w == 0 or g.h % merge != 0 or g.w % merge != 0) return error.BadImageGrid;
            n += @as(usize, g.h) * g.w;
        }
        var total_px: usize = 0;
        for (chunks) |ch| total_px += ch.len;
        if (n == 0 or n > max_patches or total_px != n * patch_width) return error.BadImagePatches;

        const d_px = t.scratch;
        const stage = d_px + aligned(n * patch_width * 2);
        errdefer @import("qwen_completion.zig").drain(t.d, t.s);
        // Upload fp32 pixel chunks into staging region and convert to bf16 on GPU.
        var px_byte_off: usize = 0;
        for (chunks) |ch| {
            const b = std.mem.sliceAsBytes(ch);
            try t.upload(stage + px_byte_off, b);
            px_byte_off += b.len;
        }
        const total_px_elems: i64 = @intCast(n * patch_width);
        const cvt_blocks = @min(@as(usize, 4096), ((n * patch_width + 3) / 4 + 255) / 256);
        try t.go(t.fast.f32_to_bf16.?, cvt_blocks, 1, 256, .{ stage, d_px, total_px_elems });
        try t.runTower(n, grids, out);
    }

    /// Execute the ViT encoder + merger given BF16 patches already populated at `t.scratch` (`d_px`).
    fn runTower(t: *Tower, n: usize, grids: []const Grid, out: u64) !void {
        const gpa = t.gpa;
        const c = t.c;
        const out_hidden = c.out_hidden;
        const hidden = c.hidden;
        const heads = c.heads;
        const head_dim = c.headDim();
        const intermediate = c.intermediate;
        const merged = c.merged();
        const hw = try gpa.alloc(i32, n * 2);
        defer gpa.free(hw);
        const idx = try gpa.alloc(i32, n * 4);
        defer gpa.free(idx);
        const wts = try gpa.alloc(f32, n * 4);
        defer gpa.free(wts);
        var tiles_list: std.ArrayList(Tile4) = .empty;
        defer tiles_list.deinit(gpa);
        var at: usize = 0;
        for (grids) |g| {
            const len = @as(usize, g.h) * g.w;
            positions(g, hw[at * 2 ..][0 .. len * 2], idx[at * 4 ..][0 .. len * 4], wts[at * 4 ..][0 .. len * 4]);
            var qoff: usize = 0;
            while (qoff < len) : (qoff += 128) {
                try tiles_list.append(gpa, .{ .s0 = @intCast(at), .len = @intCast(len), .qoff = @intCast(qoff), .pad = 0 });
            }
            at += len;
        }

        var cur: u64 = t.scratch;
        const end = t.scratch + scratchBytes(c, max_patches);
        const take_ = struct {
            fn f(p: *u64, len: usize) u64 {
                const r = p.*;
                p.* += std.mem.alignForward(usize, len, 256);
                return r;
            }
        }.f;
        const acc_len = n * @max(3 * hidden, intermediate) * 4;
        const d_px = take_(&cur, n * patch_width * 2);
        const x = take_(&cur, n * hidden * 2);
        const h = take_(&cur, n * hidden * 2);
        const acc = take_(&cur, acc_len);
        const q = take_(&cur, n * hidden * 2);
        const k = take_(&cur, n * hidden * 2);
        const v = take_(&cur, n * hidden * 2);
        const att = take_(&cur, n * hidden * 2);
        const mid = take_(&cur, n * @max(intermediate, hidden) * 2);
        const d_hw = take_(&cur, n * 2 * 4);
        const d_idx = take_(&cur, n * 4 * 4);
        const d_wts = take_(&cur, n * 4 * 4);
        const d_tiles = take_(&cur, tiles_list.items.len * @sizeOf(Tile4));
        const ws = cur;
        const ws_len = end - cur;
        // Second half of acc serves as dynamic MXFP8 activation scratch (x_q + x_sf) while first half holds BF16 GEMM output.
        const acc_half = aligned(acc_len / 2);
        const mx_scratch = acc + acc_half;
        const mx_scratch_len = acc_len - acc_half;

        errdefer @import("qwen_completion.zig").drain(t.d, t.s);
        try t.upload(d_hw, std.mem.sliceAsBytes(hw));
        try t.upload(d_idx, std.mem.sliceAsBytes(idx));
        try t.upload(d_wts, std.mem.sliceAsBytes(wts));
        if (t.fast.tc_attn != null) try t.upload(d_tiles, std.mem.sliceAsBytes(tiles_list.items));

        const lc = &t.lt_cache.?;
        const runLin = struct {
            fn f(tw: *Tower, cache: *LtCache, m_rows: usize, out_n: usize, in_k: usize, x_in: u64, w_bf: u64, w_mx: MxWeight, bias: u64, dst: u64, mx_base: u64, mx_cap: usize, wsp: u64, wsl: usize) !void {
                if (tw.mx8_on and m_rows >= 128 and w_mx.q != 0) {
                    const xsz = mx8Size(m_rows, in_k);
                    if (xsz.q + xsz.sf <= mx_cap) {
                        try tw.launchQuantMx8(tw.fast.quant_mxfp8.?, x_in, mx_base, mx_base + xsz.q, m_rows, in_k);
                        return cache.runMx8Bias(m_rows, out_n, in_k, mx_base, mx_base + xsz.q, w_mx.q, w_mx.sf, bias, dst, wsp, wsl, tw.s, false);
                    }
                }
                return cache.runBf16Bias(m_rows, out_n, in_k, x_in, w_bf, bias, dst, wsp, wsl, tw.s);
            }
        }.f;

        const m4 = n / (merge * merge);
        try runLin(t, lc, n, hidden, patch_width, d_px, t.patch_w, t.mx8_patch, t.patch_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
        try t.go(t.fast.embed_bf16.?, n, 1, 256, .{ acc, t.pos, d_idx, d_wts, x, int(hidden) });

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const n_hid_total: i64 = @intCast(n * hidden);
        const n_int_total: i64 = @intCast(n * intermediate);
        const hid_blocks = @min(@as(usize, 4096), ((n * hidden + 7) / 8 + 255) / 256);
        const int_blocks = @min(@as(usize, 4096), ((n * intermediate + 7) / 8 + 255) / 256);
        const rope_gx = (n + 3) / 4;

        const rp = (n + 127) & ~@as(usize, 127);
        const hid_mx = mx8Size(n, hidden);
        const use_mx8_blk = t.mx8_on and n >= 128 and hidden <= 2048 and (hidden % 128 == 0) and
            hid_mx.q + hid_mx.sf <= mx_scratch_len and
            t.fast.ln_mx8 != null and t.fast.res_ln_mx8 != null and
            c.depth > 0 and t.mx8_blocks[0].qkv.q != 0 and t.mx8_blocks[0].fc1.q != 0;

        if (c.depth > 0) {
            if (use_mx8_blk) {
                try t.go(t.fast.ln_mx8.?, rp, 1, 256, .{ x, t.blocks[0].norm1_w, t.blocks[0].norm1_b, mx_scratch, mx_scratch + hid_mx.q, int(n), int(hidden), eps });
            } else {
                try t.go(t.f.layernorm, n, 1, 256, .{ x, t.blocks[0].norm1_w, t.blocks[0].norm1_b, h, int(hidden), eps });
            }
        } else {
            try t.go(t.f.layernorm, n, 1, 256, .{ x, t.merger_norm_w, t.merger_norm_b, h, int(hidden), eps });
        }

        for (t.blocks[0..c.depth], 0..) |b, bi| {
            const mxb = t.mx8_blocks[bi];
            if (use_mx8_blk) {
                try lc.runMx8Bias(n, 3 * hidden, hidden, mx_scratch, mx_scratch + hid_mx.q, mxb.qkv.q, mxb.qkv.sf, b.qkv_b, acc, ws, ws_len, t.s, false);
            } else {
                try runLin(t, lc, n, 3 * hidden, hidden, h, b.qkv_w, mxb.qkv, b.qkv_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
            }
            try t.go(t.fast.qkv_rope_bf16.?, rope_gx, heads, 128, .{ acc, d_hw, t.inv, q, k, v, int(n), int(heads), int(head_dim) });
            if (t.fast.tc_attn) |f_tc| {
                var a: cuda.Args = .{};
                inline for (.{ q, k, v, att, d_tiles, int(n), int(heads), scale }) |arg| a.add(arg);
                try cuda.launch.launch(f_tc, .{ .grid = .{ .x = @intCast(tiles_list.items.len), .y = @intCast(heads) }, .block = .{ .x = 288 }, .shared = t.fast.tc_smem }, t.s, &a);
            } else {
                var s0: usize = 0;
                for (grids) |g| {
                    const len = @as(usize, g.h) * g.w;
                    try t.go(t.f.attention, (len + 63) / 64, heads, 64, .{ q, k, v, att, int(n), int(heads), int(s0), int(len), scale });
                    s0 += len;
                }
            }
            try runLin(t, lc, n, hidden, hidden, att, b.proj_w, mxb.proj, b.proj_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
            // Fused proj residual + norm2 (+ inline MXFP8 quant when active)
            if (use_mx8_blk) {
                try t.go(t.fast.res_ln_mx8.?, rp, 1, 256, .{ acc, x, b.norm2_w, b.norm2_b, mx_scratch, mx_scratch + hid_mx.q, int(n), int(hidden), eps });
                // Fused cuBLASLt EPILOGUE_GELU_BIAS writes gelu_tanh(h @ fc1_w^T + fc1_b) directly into `mid`!
                try lc.runMx8Bias(n, intermediate, hidden, mx_scratch, mx_scratch + hid_mx.q, mxb.fc1.q, mxb.fc1.sf, b.fc1_b, mid, ws, ws_len, t.s, true);
            } else {
                if (t.fast.res_ln) |f_rln| {
                    try t.go(f_rln, n, 1, 256, .{ acc, x, b.norm2_w, b.norm2_b, h, int(hidden), eps });
                } else {
                    try t.go(t.fast.residual_bf16.?, hid_blocks, 1, 256, .{ acc, x, n_hid_total });
                    try t.go(t.f.layernorm, n, 1, 256, .{ x, b.norm2_w, b.norm2_b, h, int(hidden), eps });
                }
                try runLin(t, lc, n, intermediate, hidden, h, b.fc1_w, mxb.fc1, b.fc1_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                try t.go(t.fast.gelu_bf16.?, int_blocks, 1, 256, .{ acc, mid, n_int_total, int(1) });
            }
            try runLin(t, lc, n, hidden, intermediate, mid, b.fc2_w, mxb.fc2, b.fc2_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
            // Fused fc2 residual + next block's norm1 (or merger_norm on the final block)
            if (bi + 1 < c.depth) {
                const nb = t.blocks[bi + 1];
                if (use_mx8_blk) {
                    try t.go(t.fast.res_ln_mx8.?, rp, 1, 256, .{ acc, x, nb.norm1_w, nb.norm1_b, mx_scratch, mx_scratch + hid_mx.q, int(n), int(hidden), eps });
                } else if (t.fast.res_ln) |f_rln| {
                    try t.go(f_rln, n, 1, 256, .{ acc, x, nb.norm1_w, nb.norm1_b, h, int(hidden), eps });
                } else {
                    try t.go(t.fast.residual_bf16.?, hid_blocks, 1, 256, .{ acc, x, n_hid_total });
                    try t.go(t.f.layernorm, n, 1, 256, .{ x, nb.norm1_w, nb.norm1_b, h, int(hidden), eps });
                }
            } else {
                if (t.fast.res_ln) |f_rln| {
                    try t.go(f_rln, n, 1, 256, .{ acc, x, t.merger_norm_w, t.merger_norm_b, h, int(hidden), eps });
                } else {
                    try t.go(t.fast.residual_bf16.?, hid_blocks, 1, 256, .{ acc, x, n_hid_total });
                    try t.go(t.f.layernorm, n, 1, 256, .{ x, t.merger_norm_w, t.merger_norm_b, h, int(hidden), eps });
                }
            }
        }
        // merger: four merge-ordered rows read as one of 4608 (exact erf GELU)
        try runLin(t, lc, m4, merged, merged, h, t.fc1_w, t.mx8_fc1, t.fc1_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
        const m4_merged_total: i64 = @intCast(m4 * merged);
        const m4_blocks = @min(@as(usize, 4096), ((m4 * merged + 7) / 8 + 255) / 256);
        try t.go(t.fast.gelu_bf16.?, m4_blocks, 1, 256, .{ acc, mid, m4_merged_total, int(0) });
        // Merger fc2 writes bf16+bias straight into `out`, eliminating tf_qv_bias_cast!
        try runLin(t, lc, m4, out_hidden, merged, mid, t.fc2_w, t.mx8_fc2, t.fc2_b, out, mx_scratch, mx_scratch_len, ws, ws_len);
        try t.s.synchronize();
    }

    /// `encode` over `Matmuls`, cuBLASLt's or a test's; a failure drains the stream before an upload's source is freed.
    pub fn encodeWith(t: *Tower, pixels: []const f32, grids: []const Grid, out: u64, comptime Matmuls: type) !void {
        var n: usize = 0;
        for (grids) |g| {
            if (g.h == 0 or g.w == 0 or g.h % merge != 0 or g.w % merge != 0) return error.BadImageGrid;
            n += @as(usize, g.h) * g.w;
        }
        if (n == 0 or n > max_patches or pixels.len != n * patch_width) return error.BadImagePatches;
        const gpa = t.gpa;
        const c = t.c;
        const out_hidden = c.out_hidden;
        const hidden = c.hidden;
        const heads = c.heads;
        const head_dim = c.headDim();
        const intermediate = c.intermediate;
        const merged = c.merged();
        // host side: bf16 patches, each patch's (row, column) and its 4 position-grid taps
        const px16 = try gpa.alloc(u16, n * patch_width);
        defer gpa.free(px16);
        for (px16, pixels) |*o, v| o.* = bf16(v);
        const hw = try gpa.alloc(i32, n * 2);
        defer gpa.free(hw);
        const idx = try gpa.alloc(i32, n * 4);
        defer gpa.free(idx);
        const wts = try gpa.alloc(f32, n * 4);
        defer gpa.free(wts);
        var at: usize = 0;
        for (grids) |g| {
            const len = @as(usize, g.h) * g.w;
            positions(g, hw[at * 2 ..][0 .. len * 2], idx[at * 4 ..][0 .. len * 4], wts[at * 4 ..][0 .. len * 4]);
            at += len;
        }
        var cur: u64 = t.scratch;
        const end = t.scratch + scratchBytes(c, max_patches);
        const take_ = struct {
            fn f(p: *u64, len: usize) u64 {
                const r = p.*;
                p.* += std.mem.alignForward(usize, len, 256);
                return r;
            }
        }.f;
        const d_px = take_(&cur, n * patch_width * 2);
        const x = take_(&cur, n * hidden * 2);
        const h = take_(&cur, n * hidden * 2);
        const acc = take_(&cur, n * @max(3 * hidden, intermediate) * 4);
        const q = take_(&cur, n * hidden * 2);
        const k = take_(&cur, n * hidden * 2);
        const v = take_(&cur, n * hidden * 2);
        const att = take_(&cur, n * hidden * 2);
        const mid = take_(&cur, n * @max(intermediate, hidden) * 2);
        const d_hw = take_(&cur, n * 2 * 4);
        const d_idx = take_(&cur, n * 4 * 4);
        const d_wts = take_(&cur, n * 4 * 4);
        const ws = cur;
        const ws_len = end - cur;
        var mm: Matmuls = .{ .lib = &t.lib };
        defer mm.deinit();
        // runs before the defers above: the GPU may still read px16, hw, idx and wts or run a plan
        errdefer @import("qwen_completion.zig").drain(t.d, t.s);
        try t.upload(d_px, std.mem.sliceAsBytes(px16));
        try t.upload(d_hw, std.mem.sliceAsBytes(hw));
        try t.upload(d_idx, std.mem.sliceAsBytes(idx));
        try t.upload(d_wts, std.mem.sliceAsBytes(wts));

        const m4 = n / (merge * merge);
        try mm.run(n, hidden, patch_width, d_px, t.patch_w, acc, ws, ws_len, t.s);
        try t.go(t.f.embed, n, 1, 256, .{ acc, t.patch_b, t.pos, d_idx, d_wts, x, int(hidden) });
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        for (t.blocks[0..c.depth]) |b| {
            try t.go(t.f.layernorm, n, 1, 256, .{ x, b.norm1_w, b.norm1_b, h, int(hidden), eps });
            try mm.run(n, 3 * hidden, hidden, h, b.qkv_w, acc, ws, ws_len, t.s);
            try t.go(t.f.qkv_rope, n, heads, 128, .{ acc, b.qkv_b, d_hw, t.inv, q, k, v, int(n), int(heads), int(head_dim) });
            var s0: usize = 0;
            for (grids) |g| {
                const len = @as(usize, g.h) * g.w;
                try t.go(t.f.attention, (len + 63) / 64, heads, 64, .{ q, k, v, att, int(n), int(heads), int(s0), int(len), scale });
                s0 += len;
            }
            try mm.run(n, hidden, hidden, att, b.proj_w, acc, ws, ws_len, t.s);
            try t.go(t.f.bias_residual, n, 1, 256, .{ acc, b.proj_b, x, int(hidden) });
            try t.go(t.f.layernorm, n, 1, 256, .{ x, b.norm2_w, b.norm2_b, h, int(hidden), eps });
            try mm.run(n, intermediate, hidden, h, b.fc1_w, acc, ws, ws_len, t.s);
            try t.go(t.f.bias_gelu, n, 1, 256, .{ acc, b.fc1_b, mid, int(intermediate), int(1) });
            try mm.run(n, hidden, intermediate, mid, b.fc2_w, acc, ws, ws_len, t.s);
            try t.go(t.f.bias_residual, n, 1, 256, .{ acc, b.fc2_b, x, int(hidden) });
        }
        // merger: LayerNorm over 1152, four merge-ordered rows read as one of 4608
        try t.go(t.f.layernorm, n, 1, 256, .{ x, t.merger_norm_w, t.merger_norm_b, h, int(hidden), eps });
        try mm.run(m4, merged, merged, h, t.fc1_w, acc, ws, ws_len, t.s);
        try t.go(t.f.bias_gelu, m4, 1, 256, .{ acc, t.fc1_b, mid, int(merged), int(0) });
        try mm.run(m4, out_hidden, merged, mid, t.fc2_w, acc, ws, ws_len, t.s);
        try t.go(t.f.bias_cast, m4, 1, 256, .{ acc, t.fc2_b, out, int(out_hidden) });
        try t.s.synchronize(); // the host's patch rows and tables are freed on return
    }

    fn go(t: *Tower, f: cuda.Function, gx: usize, gy: usize, block: u32, args: anytype) !void {
        var a: cuda.Args = .{};
        inline for (args) |v| a.add(v);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(gx), .y = @intCast(gy) }, .block = .{ .x = block } }, t.s, &a);
    }
};

/// cuBLASLt plans for the shapes one tower call runs, made on first use.
const Gemms = struct {
    lib: *const lt.Library,
    plans: [8]?struct { m: usize, n: usize, k: usize, lin: lt.Linear } = @splat(null),

    fn run(g: *Gemms, m: usize, n: usize, k: usize, x: u64, w: u64, out: u64, ws: u64, ws_len: usize, s: cuda.Stream) !void {
        for (&g.plans) |*p| {
            if (p.*) |*have| {
                if (have.m == m and have.n == n and have.k == k) return have.lin.run(x, w, out, ws, ws_len, s.handle);
                continue;
            }
            p.* = .{ .m = m, .n = n, .k = k, .lin = try lt.Linear.init(g.lib, m, n, k, .f32, ws_len) };
            return p.*.?.lin.run(x, w, out, ws, ws_len, s.handle);
        }
        return error.TooManyShapes;
    }

    fn deinit(g: *Gemms) void {
        for (&g.plans) |*p| if (p.*) |*have| have.lin.deinit();
    }
};

fn aligned(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn int(x: usize) c_int {
    return @intCast(x);
}

/// fp32 to bf16, round to nearest even (torch's .to(bfloat16)).
fn bf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

/// The axial rotary's frequencies: 1 / 10000 ** (i / (head_dim / 2)) for even i, in fp32 as torch computes them.
pub fn invFreq(out: []f32, head_dim: usize) void {
    const dim: f32 = @floatFromInt(head_dim / 2);
    for (out, 0..) |*f, j| {
        const e: f32 = @as(f32, @floatFromInt(2 * j)) / dim;
        f.* = 1.0 / std.math.pow(f32, 10000.0, e);
    }
}

/// One image's patches in merge order: each one's (row, column) for the rotary and 4 bilinear taps into the 48x48 grid.
pub fn positions(g: Grid, hw: []i32, idx: []i32, wts: []f32) void {
    const bw = g.w / merge;
    const n = @as(usize, g.h) * g.w;
    for (0..n) |i| {
        const in_col: u32 = @intCast(i % merge);
        const in_row: u32 = @intCast((i / merge) % merge);
        const block_col: u32 = @intCast((i / (merge * merge)) % bw);
        const block_row: u32 = @intCast(i / (merge * merge * bw));
        const r = block_row * merge + in_row;
        const c = block_col * merge + in_col;
        hw[i * 2] = @intCast(r);
        hw[i * 2 + 1] = @intCast(c);
        const ht = taps(r, g.h);
        const wt = taps(c, g.w);
        for (0..2) |a| for (0..2) |b| {
            idx[i * 4 + a * 2 + b] = ht.i[a] * grid_side + wt.i[b];
            wts[i * 4 + a * 2 + b] = ht.w[a] * wt.w[b];
        };
    }
}

const Taps = struct { i: [2]i32, w: [2]f32 };

fn taps(index: u32, size: u32) Taps {
    const side_m1: f32 = grid_side - 1;
    const denom: f32 = @floatFromInt(@max(size, 2) - 1);
    const src = @as(f32, @floatFromInt(index)) * side_m1 / denom;
    const fl = @floor(src);
    var out: Taps = undefined;
    for (0..2) |o| {
        const raw: i32 = @as(i32, @intFromFloat(fl)) + @as(i32, @intCast(o));
        out.i[o] = std.math.clamp(raw, 0, grid_side - 1);
        const dist = @abs(src - fl - @as(f32, @floatFromInt(o)));
        out.w[o] = @max(1.0 - dist, 0.0);
    }
    return out;
}

test "bilinear taps match align_corners resampling at the ends and middle" {
    const a = taps(0, 10);
    try std.testing.expectEqual(@as(i32, 0), a.i[0]);
    try std.testing.expectEqual(@as(f32, 1), a.w[0]);
    const b = taps(9, 10);
    try std.testing.expectEqual(@as(i32, 47), b.i[0]);
    try std.testing.expectEqual(@as(f32, 1), b.w[0]);
}

test "a vision_config's tower is taken; other patches, depths, head widths and M-RoPE are refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good =
        \\{"vision_config":{"depth":27,"hidden_size":1152,"num_heads":16,"intermediate_size":4304,"patch_size":16,
        \\"temporal_patch_size":2,"spatial_merge_size":2,"in_channels":3,"num_position_embeddings":2304,
        \\"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[],"out_hidden_size":5120},
        \\"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10]}},
        \\"image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054}
    ;
    const parse = struct {
        fn f(al: std.mem.Allocator, text: []const u8) !Config {
            return Config.of(al, (try vl.Config.parse(al, text, null, null)).?, text);
        }
    }.f;
    const c = try parse(a, good);
    try std.testing.expectEqual(@as(usize, 5120), c.out_hidden);
    try std.testing.expectEqual(@as(u32, 248056), c.image_token);
    try std.testing.expectEqual(@as(?u32, 248057), c.video_token);
    try std.testing.expectEqual(@as(usize, 72), c.headDim());
    try std.testing.expectEqual(@as(?vl.Config, null), try vl.Config.parse(a, "{\"hidden_size\":2048}", null, null));
    const refused = [_][2][]const u8{
        .{ "\"depth\":27", "\"depth\":33" },
        .{ "\"num_heads\":16", "\"num_heads\":12" },
        .{ "\"patch_size\":16", "\"patch_size\":14" },
        .{ "\"num_position_embeddings\":2304", "\"num_position_embeddings\":1024" },
        .{ "[11,11,10]", "[16,24,24]" },
        .{ "\"mrope_interleaved\":true", "\"mrope_interleaved\":false" },
    };
    for (refused) |r| {
        const text = try std.mem.replaceOwned(u8, a, good, r[0], r[1]);
        try std.testing.expectError(error.UnsupportedQwenVision, parse(a, text));
    }
    const invalid_video = try std.mem.replaceOwned(u8, a, good, "\"video_token_id\":248057", "\"video_token_id\":-1");
    try std.testing.expectError(error.VisionConfig, parse(a, invalid_video));
    // the 2B's tower: 24 blocks of 1024, heads of 64
    const big = "\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304";
    const two = "\"depth\":24,\"hidden_size\":1024,\"num_heads\":16,\"intermediate_size\":4096";
    const small = try std.mem.replaceOwned(u8, a, good, big, two);
    const c2 = try parse(a, small);
    try std.testing.expectEqual(@as(usize, 64), c2.headDim());
    try std.testing.expectEqual(@as(usize, 24), c2.depth);
}

/// A Qwen-VL prompt's image rows on the device, shared by every CUDA family that runs this tower.
pub const media = @import("qwen_cuda_media.zig");
/// The completion policy the tower's owners follow: drain the stream, then the context, or end the process.
pub const completion = @import("qwen_completion.zig");

test {
    _ = media;
    _ = @import("qwen_cuda_test.zig");
}
