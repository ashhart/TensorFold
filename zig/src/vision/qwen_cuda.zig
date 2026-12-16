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
/// One tower call's patches at most: a 4,096-token image's (default Step-0 cap).
pub const max_patches = 16384;
/// Upper safety ceiling for `TF_THOR_V166_MAX_PATCHES` multi-frame batching.
pub const max_batch_patches_ceiling: usize = 65536;
const workspace_bytes = 32 << 20;

/// Single source of truth for `TF_THOR_V166_MAX_PATCHES` clamping (shared by `Tower`, `Media`, and `thor-vision-yardstick`).
pub fn parseMaxBatchPatches(raw: ?[]const u8) usize {
    const s = raw orelse return max_patches;
    const v = std.fmt.parseInt(usize, s, 10) catch return max_patches;
    if (v <= max_patches) return max_patches;
    return @min(v, max_batch_patches_ceiling);
}

pub fn maxBatchPatchesFromEnv() usize {
    const raw = std.c.getenv("TF_THOR_V166_MAX_PATCHES") orelse return max_patches;
    return parseMaxBatchPatches(std.mem.span(raw));
}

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
const MxBlock = struct { qkv: MxWeight = .{}, proj: MxWeight = .{}, proj_hp: MxWeight = .{}, fc1: MxWeight = .{}, fc2: MxWeight = .{} };

const V166Flags = struct {
    fc2_mx8: bool = false,
    strip_m: usize = 0,
    outer_m: usize = 0,
    attn_v2: bool = false,
    attn_mx8: bool = false,
    ln_fix: bool = false,
    lt_autotune: bool = false,
};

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
    qkv_rope_bf16_v2: ?cuda.Function = null,
    gelu_bf16: ?cuda.Function = null,
    residual_bf16: ?cuda.Function = null,
    f32_to_bf16: ?cuda.Function = null,
    quant_mxfp8: ?cuda.Function = null,
    gelu_quant_mxfp8: ?cuda.Function = null,
    quant_mxfp8_headpad: ?cuda.Function = null,
    res_ln: ?cuda.Function = null,
    ln_mx8: ?cuda.Function = null,
    res_ln_mx8: ?cuda.Function = null,
    layernorm_v2: ?cuda.Function = null,
    res_ln_v2: ?cuda.Function = null,
    ln_mx8_v2: ?cuda.Function = null,
    res_ln_mx8_v2: ?cuda.Function = null,
    resize_h_u8: ?cuda.Function = null,
    resize_v_patchify_bf16: ?cuda.Function = null,
    tc_attn: ?cuda.Function = null,
    tc_smem: u32 = 0,
    tc_attn_v2: ?cuda.Function = null,
    tc_attn_v2_mx8: ?cuda.Function = null,
    tc_v2_smem: u32 = 0,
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
    d: *const cuda.Driver,
    lib: *const lt.Library,
    handle: lt.Handle = null,
    autotune: bool = false,
    plans: std.AutoHashMapUnmanaged(LtPlanKey, LtPlan) = .empty,

    fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, lib: *const lt.Library, autotune: bool) !LtCache {
        return .{ .gpa = gpa, .d = d, .lib = lib, .handle = try lt.createHandle(lib), .autotune = autotune };
    }

    fn deinit(c: *LtCache) void {
        var it = c.plans.valueIterator();
        while (it.next()) |p| p.deinit(c.lib.api);
        c.plans.deinit(c.gpa);
        if (c.handle != null) _ = c.lib.api.cublasLtDestroy(c.handle);
        c.* = undefined;
    }

    fn getPlan(
        c: *LtCache,
        m: usize,
        n: usize,
        k: usize,
        mx8: bool,
        gelu: bool,
        ws_limit: usize,
        sample_bias: u64,
        sample_sa: u64,
        sample_sb: u64,
        sample_a: u64,
        sample_b: u64,
        sample_c: u64,
        sample_ws: u64,
        s: cuda.Stream,
    ) !*LtPlan {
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
        var found: [8]lt.Heuristic = undefined;
        var count: c_int = 0;
        const req: c_int = if (c.autotune) 8 else 1;
        try c.lib.check(api.cublasLtMatmulAlgoGetHeuristic(c.handle, desc, la, lb, lc, lc, pref, req, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
        if (count < 1) return error.NoAlgorithm;
        const n_cand: usize = @intCast(count);
        var best_idx: ?usize = null;
        for (0..n_cand) |ci| {
            if (found[ci].state == 0 and found[ci].workspace_size <= ws_limit) {
                best_idx = ci;
                break;
            }
        }
        var chosen: usize = best_idx orelse return error.NoAlgorithm;
        if (c.autotune and n_cand > 1 and sample_a != 0 and sample_b != 0 and sample_c != 0 and sample_c != sample_a and sample_c != sample_b) {
            if (cuda.Event.init(c.d, true)) |ev0_val| {
                var ev0 = ev0_val;
                defer ev0.deinit();
                if (cuda.Event.init(c.d, true)) |ev1_val| {
                    var ev1 = ev1_val;
                    defer ev1.deinit();
                    const one: f32 = 1;
                    const zero: f32 = 0;
                    var best_ms: f32 = std.math.inf(f32);
                    var ms0: f32 = std.math.inf(f32);
                    for (0..n_cand) |ci| {
                        if (found[ci].state != 0 or found[ci].workspace_size > ws_limit) continue;
                        // 1 warmup + 3 timed runs on stream `s` (safe: out is overwritten immediately after getPlan).
                        if (api.cublasLtMatmul(c.handle, desc, &one, sample_a, la, sample_b, lb, &zero, sample_c, lc, sample_c, lc, &found[ci].algo, sample_ws, ws_limit, s.handle) != 0) continue;
                        ev0.record(s) catch continue;
                        var ok = true;
                        for (0..3) |_| {
                            if (api.cublasLtMatmul(c.handle, desc, &one, sample_a, la, sample_b, lb, &zero, sample_c, lc, sample_c, lc, &found[ci].algo, sample_ws, ws_limit, s.handle) != 0) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) continue;
                        ev1.record(s) catch continue;
                        ev1.synchronize() catch continue;
                        const dt = ev0.elapsedMs(ev1) catch continue;
                        if (ci == chosen and !std.math.isFinite(ms0)) ms0 = dt;
                        if (dt < best_ms) {
                            best_ms = dt;
                            chosen = ci;
                        }
                    }
                    if (chosen != best_idx.? and std.math.isFinite(best_ms) and std.math.isFinite(ms0)) {
                        std.log.info("qwen vision lt autotune ({d}x{d}x{d} mx8={} gelu={}): algo #{d}/{d} ({d:.3} vs #{d} {d:.3} ms)", .{ m, n, k, mx8, gelu, chosen, n_cand, best_ms / 3.0, best_idx.?, ms0 / 3.0 });
                    }
                } else |_| {}
            } else |_| {}
        }
        try c.plans.put(c.gpa, key, .{ .desc = desc, .a = la, .b = lb, .c = lc, .algo = found[chosen].algo, .ws_need = found[chosen].workspace_size, .has_bias = true });
        return c.plans.getPtr(key).?;
    }

    fn runBf16Bias(c: *LtCache, m: usize, n: usize, k: usize, x: u64, w: u64, bias: u64, out: u64, ws: u64, ws_len: usize, s: cuda.Stream) !void {
        const p = try c.getPlan(m, n, k, false, false, ws_len, bias, 0, 0, w, x, out, ws, s);
        if (ws_len < p.ws_need) return error.Invalid;
        const api = c.lib.api;
        try c.lib.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt.desc_bias_pointer, &bias, @sizeOf(u64)), "set bias");
        const one: f32 = 1;
        const zero: f32 = 0;
        try c.lib.check(api.cublasLtMatmul(c.handle, p.desc, &one, w, p.a, x, p.b, &zero, out, p.c, out, p.c, &p.algo, ws, ws_len, s.handle), "cublasLtMatmul");
    }

    fn runMx8Bias(c: *LtCache, m: usize, n: usize, k: usize, x_q: u64, x_sf: u64, w_q: u64, w_sf: u64, bias: u64, out: u64, ws: u64, ws_len: usize, s: cuda.Stream, gelu: bool) !void {
        const p = try c.getPlan(m, n, k, true, gelu, ws_len, bias, w_sf, x_sf, w_q, x_q, out, ws, s);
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

fn envUsize(name: [*:0]const u8) usize {
    const v = std.c.getenv(name) orelse return 0;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
}

fn align128(x: usize) usize {
    return (x + 127) & ~@as(usize, 127);
}

fn mx8Eligible(n: usize, k: usize) bool {
    return n >= 16 and k >= 128 and (n % 16 == 0) and (k % 128 == 0);
}

fn mx8EligiblePadded(n: usize, k: usize) bool {
    return n >= 16 and k >= 8 and (n % 16 == 0) and (k % 8 == 0);
}

fn mx8Size(rows: usize, cols: usize) struct { q: usize, sf: usize } {
    const rp = align128(rows);
    const kp = align128(cols);
    const cp = kp / 32;
    return .{ .q = aligned(rows * kp), .sf = aligned(rp * cp) };
}

fn nextStripM(rem: usize, strip_m: usize) usize {
    const s = @max(@as(usize, 128), strip_m & ~@as(usize, 127));
    if (rem <= s or s < 256) return @min(rem, s);
    if (rem < s + 128) return @max(@as(usize, 128), (rem / 2) & ~@as(usize, 127));
    return s;
}

const StripGroup = struct {
    row0: usize,
    rows: usize,
    g_start: usize,
    g_end: usize,
    tile_off: usize,
    tile_len: usize,
};

/// Cached GPU-resident position & tile tables keyed by exact `grids[]` sequence + strip configuration.
const PosCache = struct {
    buf: ?DeviceBuffer = null,
    grids: []Grid = &.{},
    groups: []StripGroup = &.{},
    n: usize = 0,
    strip_m: usize = 0,
    d_hw: u64 = 0,
    d_idx: u64 = 0,
    d_wts: u64 = 0,
    d_tiles: u64 = 0,
    tile_count: usize = 0,

    fn matches(pc: *const PosCache, grids: []const Grid, n: usize, strip_m: usize) bool {
        if (pc.buf == null or pc.n != n or pc.strip_m != strip_m or pc.grids.len != grids.len) return false;
        for (pc.grids, grids) |a, b| {
            if (a.h != b.h or a.w != b.w) return false;
        }
        return true;
    }

    fn deinit(pc: *PosCache, gpa: std.mem.Allocator) void {
        if (pc.buf) |*b| b.free();
        if (pc.grids.len > 0) gpa.free(pc.grids);
        if (pc.groups.len > 0) gpa.free(pc.groups);
        pc.* = .{};
    }
};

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
    v166: V166Flags = .{},
    pos_cache: PosCache = .{},
    max_batch_patches: usize = max_patches,
    scratch_cap: usize = 0,
    fc2_k_pad: usize = 0,
    proj_hp_k: usize = 0,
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

    pub fn maxBatchPatches(t: *const Tower) usize {
        return t.max_batch_patches;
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
        t.fast.qkv_rope_bf16_v2 = t.mod.function("tf_qv_qkv_rope_bf16_v2") catch null;
        t.fast.gelu_bf16 = t.mod.function("tf_qv_gelu_bf16") catch null;
        t.fast.residual_bf16 = t.mod.function("tf_qv_residual_bf16") catch null;
        t.fast.f32_to_bf16 = t.mod.function("tf_qv_f32_to_bf16") catch null;
        t.fast.quant_mxfp8 = t.mod.function("tf_qv_quant_mxfp8") catch null;
        t.fast.gelu_quant_mxfp8 = t.mod.function("tf_qv_gelu_quant_mxfp8") catch null;
        t.fast.quant_mxfp8_headpad = t.mod.function("tf_qv_quant_mxfp8_headpad") catch null;
        t.fast.res_ln = t.mod.function("tf_qv_res_ln") catch null;
        t.fast.ln_mx8 = t.mod.function("tf_qv_ln_mx8") catch null;
        t.fast.res_ln_mx8 = t.mod.function("tf_qv_res_ln_mx8") catch null;
        t.fast.layernorm_v2 = t.mod.function("tf_qv_layernorm_v2") catch null;
        t.fast.res_ln_v2 = t.mod.function("tf_qv_res_ln_v2") catch null;
        t.fast.ln_mx8_v2 = t.mod.function("tf_qv_ln_mx8_v2") catch null;
        t.fast.res_ln_mx8_v2 = t.mod.function("tf_qv_res_ln_mx8_v2") catch null;
        t.fast.resize_h_u8 = t.mod.function("tf_qv_resize_h_u8") catch null;
        t.fast.resize_v_patchify_bf16 = t.mod.function("tf_qv_resize_v_patchify_bf16") catch null;
        const cap = d.capability(0) catch 0;
        t.v166 = .{
            .fc2_mx8 = envOn("TF_THOR_V166_VIT_FC2_MX8"),
            .strip_m = envUsize("TF_THOR_V166_VIT_STRIP"),
            .outer_m = envUsize("TF_THOR_V166_VIT_OUTER"),
            .attn_v2 = envOn("TF_THOR_V166_VIT_ATTN_V2"),
            .attn_mx8 = envOn("TF_THOR_V166_VIT_ATTN_V2") and !envOff("TF_THOR_V166_VIT_ATTN_MX8"),
            .ln_fix = envOn("TF_THOR_V166_VIT_LN_FIX"),
            .lt_autotune = envOn("TF_THOR_V166_VIT_LT_AUTOTUNE"),
        };
        if (cap == 110 and !envOff("TF_THOR_VISION_TC")) {
            const tc_name = if (c.headDim() == 64) "tf_qv_attention64_tc" else "tf_qv_attention72_tc";
            const smem: u32 = if (c.headDim() == 64) (2 * 16384 + 2 * 16384 + 2 * 32768 + 256) else (2 * 32768 + 2 * 32768 + 2 * 32768 + 256);
            if (t.mod.function(tc_name)) |fn_tc| {
                if (fn_tc.allowDynamicShared(smem)) {
                    t.fast.tc_attn = fn_tc;
                    t.fast.tc_smem = smem;
                } else |_| {}
            } else |_| {}
            if (t.v166.attn_v2 and t.fast.qkv_rope_bf16_v2 != null) {
                const v2_name = if (c.headDim() == 64) "tf_qv_attention64_tc_v2" else "tf_qv_attention72_tc_v2";
                const v2_mx8_name = if (c.headDim() == 64) "tf_qv_attention64_tc_v2_mx8" else "tf_qv_attention72_tc_v2_mx8";
                const v2_smem: u32 = if (c.headDim() == 64) (2 * 8192 + 2 * 8192 + 2 * 16384 + 256) else (2 * 16384 + 2 * 16384 + 2 * 16384 + 256);
                if (t.mod.function(v2_name)) |fn_v2| {
                    if (fn_v2.allowDynamicShared(v2_smem)) {
                        t.fast.tc_attn_v2 = fn_v2;
                        t.fast.tc_v2_smem = v2_smem;
                    } else |_| {}
                } else |_| {}
                if (t.v166.attn_mx8) {
                    if (t.mod.function(v2_mx8_name)) |fn_v2m| {
                        if (fn_v2m.allowDynamicShared(v2_smem)) {
                            t.fast.tc_attn_v2_mx8 = fn_v2m;
                        } else |_| {}
                    } else |_| {}
                }
            }
        }
        t.max_batch_patches = maxBatchPatchesFromEnv();
        t.scratch_cap = scratchBytes(c, t.max_batch_patches);
        t.arena = try DeviceBuffer.alloc(d, weightBytes(c) + t.scratch_cap);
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
        t.scratch = try t.take(t.scratch_cap);
        t.lt_cache = try LtCache.init(gpa, d, &t.lib, t.v166.lt_autotune);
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
        if (t.fast.tc_attn != null or t.fast.tc_attn_v2 != null) {
            std.log.info(
                "qwen vision: sm_110a tcgen05 attention (v2={}, mx8_ep={}, BT={d}) + persistent cuBLASLt (MXFP8={}, fc2_mx8={}, strip={d}, outer={d}, ln_fix={}, autotune={}, max_patches={d}, gpu_prep={}, nvjpeg={})",
                .{
                    t.fast.tc_attn_v2 != null,
                    t.fast.tc_attn_v2_mx8 != null and t.proj_hp_k != 0,
                    @as(u32, if (t.fast.tc_attn_v2 != null) 64 else 128),
                    t.mx8_on,
                    t.fc2_k_pad != 0,
                    t.v166.strip_m,
                    t.v166.outer_m,
                    t.v166.ln_fix,
                    t.v166.lt_autotune,
                    t.max_batch_patches,
                    t.gpu_prep_enabled,
                    t.nvjpeg != null,
                },
            );
        }
        return t;
    }

    fn initMx8Weights(t: *Tower) !void {
        const c = t.c;
        const hidden = c.hidden;
        const inter = c.intermediate;
        const merged = c.merged();
        const hd = c.headDim();
        const hd_mx_pad: usize = (hd + 31) & ~@as(usize, 31);
        const proj_hp_k = align128(c.heads * hd_mx_pad);
        const want_fc2_pad = t.v166.fc2_mx8 and !mx8Eligible(hidden, inter) and mx8EligiblePadded(hidden, inter) and t.fast.gelu_quant_mxfp8 != null;
        const want_proj_hp = t.v166.attn_mx8 and t.fast.tc_attn_v2_mx8 != null and
            (c.heads * hd_mx_pad == proj_hp_k) and mx8Eligible(hidden, proj_hp_k) and
            (hd_mx_pad != hd) and t.fast.quant_mxfp8_headpad != null;

        var total: usize = 0;
        const addSz = struct {
            fn f(tot: *usize, n: usize, k: usize, allow_pad: bool) void {
                if (allow_pad) {
                    if (!mx8EligiblePadded(n, k)) return;
                } else {
                    if (!mx8Eligible(n, k)) return;
                }
                const s = mx8Size(n, k);
                tot.* += s.q + s.sf;
            }
        }.f;
        addSz(&total, hidden, patch_width, false);
        for (0..c.depth) |_| {
            addSz(&total, 3 * hidden, hidden, false);
            addSz(&total, hidden, hidden, false);
            if (want_proj_hp) addSz(&total, hidden, proj_hp_k, false);
            addSz(&total, inter, hidden, false);
            addSz(&total, hidden, inter, want_fc2_pad);
        }
        addSz(&total, merged, merged, false);
        addSz(&total, c.out_hidden, merged, false);
        if (total == 0) return;
        var buf = try DeviceBuffer.alloc(t.d, total);
        errdefer buf.free();
        var cur: u64 = buf.ptr;
        const qfn = t.fast.quant_mxfp8.?;
        const quantOne = struct {
            fn f(tw: *Tower, qf: cuda.Function, cursor: *u64, src: u64, n: usize, k: usize, allow_pad: bool) !MxWeight {
                if (allow_pad) {
                    if (!mx8EligiblePadded(n, k)) return .{};
                } else {
                    if (!mx8Eligible(n, k)) return .{};
                }
                const sz = mx8Size(n, k);
                const wq = cursor.*;
                cursor.* += sz.q;
                const wsf = cursor.*;
                cursor.* += sz.sf;
                try tw.launchQuantMx8(qf, src, wq, wsf, n, k);
                return .{ .q = wq, .sf = wsf };
            }
        }.f;
        t.mx8_patch = try quantOne(t, qfn, &cur, t.patch_w, hidden, patch_width, false);
        for (t.blocks[0..c.depth], 0..) |b, i| {
            t.mx8_blocks[i].qkv = try quantOne(t, qfn, &cur, b.qkv_w, 3 * hidden, hidden, false);
            t.mx8_blocks[i].proj = try quantOne(t, qfn, &cur, b.proj_w, hidden, hidden, false);
            if (want_proj_hp) {
                const sz = mx8Size(hidden, proj_hp_k);
                const wq = cur;
                cur += sz.q;
                const wsf = cur;
                cur += sz.sf;
                try t.launchQuantMx8HeadPad(t.fast.quant_mxfp8_headpad.?, b.proj_w, wq, wsf, hidden, c.heads, hd);
                t.mx8_blocks[i].proj_hp = .{ .q = wq, .sf = wsf };
            } else if (t.v166.attn_mx8 and t.fast.tc_attn_v2_mx8 != null and hd_mx_pad == hd and t.mx8_blocks[i].proj.q != 0) {
                t.mx8_blocks[i].proj_hp = t.mx8_blocks[i].proj;
            }
            t.mx8_blocks[i].fc1 = try quantOne(t, qfn, &cur, b.fc1_w, inter, hidden, false);
            t.mx8_blocks[i].fc2 = try quantOne(t, qfn, &cur, b.fc2_w, hidden, inter, want_fc2_pad);
        }
        t.mx8_fc1 = try quantOne(t, qfn, &cur, t.fc1_w, merged, merged, false);
        t.mx8_fc2 = try quantOne(t, qfn, &cur, t.fc2_w, c.out_hidden, merged, false);
        try t.s.synchronize();
        t.mx8_buf = buf;
        t.mx8_on = true;
        if (want_fc2_pad or (t.v166.fc2_mx8 and mx8Eligible(hidden, inter))) {
            t.fc2_k_pad = align128(inter);
        }
        if (want_proj_hp or (t.v166.attn_mx8 and t.fast.tc_attn_v2_mx8 != null and hd_mx_pad == hd and c.depth > 0 and t.mx8_blocks[0].proj_hp.q != 0)) {
            t.proj_hp_k = proj_hp_k;
        }
    }

    fn launchQuantMx8(t: *Tower, qfn: cuda.Function, src: u64, out_q: u64, out_sf: u64, m: usize, k: usize) !void {
        const rp = align128(m);
        const kp = align128(k);
        const total_threads = rp * (kp / 32) * 4;
        const blocks = @min(@as(usize, 4096), (total_threads + 255) / 256);
        try t.go(qfn, blocks, 1, 256, .{ src, out_q, out_sf, int(m), int(k) });
    }

    fn launchGeluQuantMx8(t: *Tower, src: u64, out_q: u64, out_sf: u64, m: usize, k: usize, tanh_form: usize) !void {
        const rp = align128(m);
        const kp = align128(k);
        const total_threads = rp * (kp / 32) * 4;
        const blocks = @min(@as(usize, 4096), (total_threads + 255) / 256);
        try t.go(t.fast.gelu_quant_mxfp8.?, blocks, 1, 256, .{ src, out_q, out_sf, int(m), int(k), int(tanh_form) });
    }

    fn launchQuantMx8HeadPad(t: *Tower, qfn: cuda.Function, src: u64, out_q: u64, out_sf: u64, n: usize, heads: usize, hd: usize) !void {
        const rp = align128(n);
        const hd_pad = (hd + 31) & ~@as(usize, 31);
        const kp = align128(heads * hd_pad);
        const total_threads = rp * (kp / 32) * 4;
        const blocks = @min(@as(usize, 4096), (total_threads + 255) / 256);
        try t.go(qfn, blocks, 1, 256, .{ src, out_q, out_sf, int(n), int(heads), int(hd) });
    }

    fn useLnV2(t: *const Tower) bool {
        return t.v166.ln_fix and t.c.hidden <= 1280 and (t.c.hidden % 128 == 0) and
            t.fast.layernorm_v2 != null and t.fast.res_ln_v2 != null and
            t.fast.ln_mx8_v2 != null and t.fast.res_ln_mx8_v2 != null;
    }

    fn launchLn(t: *Tower, x: u64, w: u64, b: u64, y: u64, m: usize) !void {
        if (t.useLnV2()) {
            try t.go(t.fast.layernorm_v2.?, (m + 7) / 8, 1, 256, .{ x, w, b, y, int(m), int(t.c.hidden), eps });
        } else {
            try t.go(t.f.layernorm, m, 1, 256, .{ x, w, b, y, int(t.c.hidden), eps });
        }
    }

    fn launchResLn(t: *Tower, acc: u64, x: u64, w: u64, b: u64, y: u64, m: usize) !void {
        if (t.useLnV2()) {
            try t.go(t.fast.res_ln_v2.?, (m + 7) / 8, 1, 256, .{ acc, x, w, b, y, int(m), int(t.c.hidden), eps });
        } else if (t.fast.res_ln) |f_rln| {
            try t.go(f_rln, m, 1, 256, .{ acc, x, w, b, y, int(t.c.hidden), eps });
        } else {
            const total: i64 = @intCast(m * t.c.hidden);
            const blocks = @min(@as(usize, 4096), ((m * t.c.hidden + 7) / 8 + 255) / 256);
            try t.go(t.fast.residual_bf16.?, blocks, 1, 256, .{ acc, x, total });
            try t.go(t.f.layernorm, m, 1, 256, .{ x, w, b, y, int(t.c.hidden), eps });
        }
    }

    fn launchLnMx8(t: *Tower, x: u64, w: u64, b: u64, out_q: u64, out_sf: u64, m: usize) !void {
        const rp = align128(m);
        if (t.useLnV2()) {
            try t.go(t.fast.ln_mx8_v2.?, (rp + 7) / 8, 1, 256, .{ x, w, b, out_q, out_sf, int(m), int(t.c.hidden), eps });
        } else {
            try t.go(t.fast.ln_mx8.?, rp, 1, 256, .{ x, w, b, out_q, out_sf, int(m), int(t.c.hidden), eps });
        }
    }

    fn launchResLnMx8(t: *Tower, acc: u64, x: u64, w: u64, b: u64, out_q: u64, out_sf: u64, m: usize) !void {
        const rp = align128(m);
        if (t.useLnV2()) {
            try t.go(t.fast.res_ln_mx8_v2.?, (rp + 7) / 8, 1, 256, .{ acc, x, w, b, out_q, out_sf, int(m), int(t.c.hidden), eps });
        } else {
            try t.go(t.fast.res_ln_mx8.?, rp, 1, 256, .{ acc, x, w, b, out_q, out_sf, int(m), int(t.c.hidden), eps });
        }
    }

    pub fn deinit(t: *Tower) void {
        t.pos_cache.deinit(t.gpa);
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
        const qkv_hidden = c.heads * ((c.headDim() + 15) & ~@as(usize, 15));
        return n * patch_width * 2 + // patches
            2 * n * hidden * 2 + // x, h
            n * @max(3 * hidden, intermediate) * 4 + // fp32 Linear out / bf16 + mx8 x_q/x_sf scratch
            3 * n * qkv_hidden * 2 + // q, k, v (padded HD=72->80 for 32B-aligned V2 attention)
            n * hidden * 2 + // attention out (also fits fused MXFP8 att_q + att_sf)
            n * @max(intermediate, hidden) * 2 + // gelu rows
            n * (2 + 4) * 4 + n * 4 * 4 + // hw, idx, weights
            @max(@as(usize, 8192), aligned((n / (merge * merge)) * @sizeOf(Tile4))) + // tcgen05 varlen attention tile table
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
        var n: usize = 0;
        const grids = try gpa.alloc(Grid, images.len);
        defer gpa.free(grids);
        for (images, 0..) |im, i| {
            if (im.gh == 0 or im.gw == 0 or im.gh % merge != 0 or im.gw % merge != 0) return error.BadImageGrid;
            grids[i] = .{ .h = im.gh, .w = im.gw };
            n += @as(usize, im.gh) * im.gw;
        }
        if (n == 0 or n > t.max_batch_patches) return error.BadImagePatches;

        const d_px = t.scratch;
        const d_px_bytes = aligned(n * patch_width * 2);
        const scratch_end = t.scratch + t.scratch_cap;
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
        if (n == 0 or n > t.max_batch_patches or total_px != n * patch_width) return error.BadImagePatches;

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
        const c = t.c;
        const d_px_all_end = t.scratch + aligned(n * patch_width * 2);
        const outer_m = t.v166.outer_m;
        if (outer_m > 0 and n > outer_m and grids.len > 1) {
            errdefer @import("qwen_completion.zig").drain(t.d, t.s);
            var g0: usize = 0;
            var patch_off: usize = 0;
            while (g0 < grids.len) {
                var g1 = g0;
                var chunk_n: usize = 0;
                while (g1 < grids.len) {
                    const gl = @as(usize, grids[g1].h) * grids[g1].w;
                    if (g1 > g0 and chunk_n + gl > outer_m) break;
                    chunk_n += gl;
                    g1 += 1;
                }
                const d_px_chunk = t.scratch + patch_off * patch_width * 2;
                const out_chunk = out + (patch_off / (merge * merge)) * c.out_hidden * 2;
                try t.runTowerCore(chunk_n, grids[g0..g1], d_px_chunk, d_px_all_end, out_chunk, false);
                patch_off += chunk_n;
                g0 = g1;
            }
            try t.s.synchronize();
            return;
        }
        try t.runTowerCore(n, grids, t.scratch, d_px_all_end, out, true);
    }

    fn buildPosAndTiles(
        gpa: std.mem.Allocator,
        grids: []const Grid,
        strip_active: bool,
        strip_m: usize,
        hw: []i32,
        idx: []i32,
        wts: []f32,
        tiles_list: *std.ArrayList(Tile4),
        groups_list: *std.ArrayList(StripGroup),
    ) !void {
        var at: usize = 0;
        var prev_g: Grid = .{ .h = 0, .w = 0 };
        var prev_at: usize = 0;
        for (grids) |g| {
            const len = @as(usize, g.h) * g.w;
            if (g.h == prev_g.h and g.w == prev_g.w) {
                @memcpy(hw[at * 2 ..][0 .. len * 2], hw[prev_at * 2 ..][0 .. len * 2]);
                @memcpy(idx[at * 4 ..][0 .. len * 4], idx[prev_at * 4 ..][0 .. len * 4]);
                @memcpy(wts[at * 4 ..][0 .. len * 4], wts[prev_at * 4 ..][0 .. len * 4]);
            } else {
                positions(g, hw[at * 2 ..][0 .. len * 2], idx[at * 4 ..][0 .. len * 4], wts[at * 4 ..][0 .. len * 4]);
                prev_g = g;
                prev_at = at;
            }
            at += len;
        }
        if (strip_active) {
            var g0: usize = 0;
            var row0: usize = 0;
            while (g0 < grids.len) {
                var g1 = g0;
                var g_rows: usize = 0;
                const tile_off = tiles_list.items.len;
                while (g1 < grids.len) {
                    const gl = @as(usize, grids[g1].h) * grids[g1].w;
                    if (g1 > g0 and g_rows + gl > strip_m) break;
                    var qoff: usize = 0;
                    while (qoff < gl) : (qoff += 128) {
                        try tiles_list.append(gpa, .{ .s0 = @intCast(g_rows), .len = @intCast(gl), .qoff = @intCast(qoff), .pad = 0 });
                    }
                    g_rows += gl;
                    g1 += 1;
                }
                try groups_list.append(gpa, .{
                    .row0 = row0,
                    .rows = g_rows,
                    .g_start = g0,
                    .g_end = g1,
                    .tile_off = tile_off,
                    .tile_len = tiles_list.items.len - tile_off,
                });
                row0 += g_rows;
                g0 = g1;
            }
        } else {
            var s0: usize = 0;
            for (grids) |g| {
                const len = @as(usize, g.h) * g.w;
                var qoff: usize = 0;
                while (qoff < len) : (qoff += 128) {
                    try tiles_list.append(gpa, .{ .s0 = @intCast(s0), .len = @intCast(len), .qoff = @intCast(qoff), .pad = 0 });
                }
                s0 += len;
            }
        }
    }

    fn ensurePosCache(t: *Tower, n: usize, grids: []const Grid, strip_active: bool, strip_m: usize) !void {
        const eff_strip: usize = if (strip_active) strip_m else 0;
        if (t.pos_cache.matches(grids, n, eff_strip)) return;
        const gpa = t.gpa;
        const hw = try gpa.alloc(i32, n * 2);
        defer gpa.free(hw);
        const idx = try gpa.alloc(i32, n * 4);
        defer gpa.free(idx);
        const wts = try gpa.alloc(f32, n * 4);
        defer gpa.free(wts);
        var tiles_list: std.ArrayList(Tile4) = .empty;
        defer tiles_list.deinit(gpa);
        var groups_list: std.ArrayList(StripGroup) = .empty;
        defer groups_list.deinit(gpa);
        try buildPosAndTiles(gpa, grids, strip_active, strip_m, hw, idx, wts, &tiles_list, &groups_list);

        const hw_bytes = aligned(n * 2 * 4);
        const idx_bytes = aligned(n * 4 * 4);
        const wts_bytes = aligned(n * 4 * 4);
        const tiles_bytes = aligned(@max(@as(usize, 1), tiles_list.items.len) * @sizeOf(Tile4));
        const total = hw_bytes + idx_bytes + wts_bytes + tiles_bytes;
        var dev = try DeviceBuffer.alloc(t.d, total);
        errdefer dev.free();
        const d_hw = dev.ptr;
        const d_idx = d_hw + hw_bytes;
        const d_wts = d_idx + idx_bytes;
        const d_tiles = d_wts + wts_bytes;

        const grids_copy = try gpa.dupe(Grid, grids);
        errdefer gpa.free(grids_copy);
        const groups_copy = try gpa.dupe(StripGroup, groups_list.items);
        errdefer gpa.free(groups_copy);

        errdefer @import("qwen_completion.zig").drain(t.d, t.s);
        try t.upload(d_hw, std.mem.sliceAsBytes(hw));
        try t.upload(d_idx, std.mem.sliceAsBytes(idx));
        try t.upload(d_wts, std.mem.sliceAsBytes(wts));
        if (tiles_list.items.len > 0) try t.upload(d_tiles, std.mem.sliceAsBytes(tiles_list.items));
        // Drain uploads before freeing temporary host buffers so cached pointers are immediately safe across chunks.
        try t.s.synchronize();

        t.pos_cache.deinit(gpa);
        t.pos_cache = .{
            .buf = dev,
            .grids = grids_copy,
            .groups = groups_copy,
            .n = n,
            .strip_m = eff_strip,
            .d_hw = d_hw,
            .d_idx = d_idx,
            .d_wts = d_wts,
            .d_tiles = d_tiles,
            .tile_count = tiles_list.items.len,
        };
    }

    fn runTowerCore(t: *Tower, n: usize, grids: []const Grid, d_px: u64, scratch_after_px: u64, out: u64, do_sync: bool) !void {
        const gpa = t.gpa;
        const c = t.c;
        const out_hidden = c.out_hidden;
        const hidden = c.hidden;
        const heads = c.heads;
        const head_dim = c.headDim();
        const intermediate = c.intermediate;
        const merged = c.merged();
        const strip_m = t.v166.strip_m;
        const strip_active = (strip_m > 0 and n > strip_m);
        const use_attn_v2 = (t.v166.attn_v2 and t.fast.tc_attn_v2 != null and t.fast.qkv_rope_bf16_v2 != null);
        const qkv_stride: usize = if (use_attn_v2 and head_dim == 72) 80 else head_dim;
        const use_attn_mx8 = (use_attn_v2 and t.v166.attn_mx8 and t.mx8_on and t.fast.tc_attn_v2_mx8 != null and
            t.proj_hp_k != 0 and c.depth > 0 and t.mx8_blocks[0].proj_hp.q != 0);
        const use_fc2_mx8 = (t.v166.fc2_mx8 and t.mx8_on and t.fc2_k_pad != 0 and t.fast.gelu_quant_mxfp8 != null and
            c.depth > 0 and t.mx8_blocks[0].fc2.q != 0);

        var hw_owned: []i32 = &.{};
        defer if (hw_owned.len > 0) gpa.free(hw_owned);
        var idx_owned: []i32 = &.{};
        defer if (idx_owned.len > 0) gpa.free(idx_owned);
        var wts_owned: []f32 = &.{};
        defer if (wts_owned.len > 0) gpa.free(wts_owned);
        var tiles_list: std.ArrayList(Tile4) = .empty;
        defer tiles_list.deinit(gpa);
        var groups_list: std.ArrayList(StripGroup) = .empty;
        defer groups_list.deinit(gpa);

        const use_pos_cache = t.v166.lt_autotune;
        if (use_pos_cache) {
            try t.ensurePosCache(n, grids, strip_active, strip_m);
        } else {
            hw_owned = try gpa.alloc(i32, n * 2);
            idx_owned = try gpa.alloc(i32, n * 4);
            wts_owned = try gpa.alloc(f32, n * 4);
            try buildPosAndTiles(gpa, grids, strip_active, strip_m, hw_owned, idx_owned, wts_owned, &tiles_list, &groups_list);
        }

        var cur: u64 = scratch_after_px;
        const end = t.scratch + t.scratch_cap;
        const take_ = struct {
            fn f(p: *u64, len: usize) u64 {
                const r = p.*;
                p.* += std.mem.alignForward(usize, len, 256);
                return r;
            }
        }.f;
        const acc_len = n * @max(3 * hidden, intermediate) * 4;
        const x = take_(&cur, n * hidden * 2);
        const h = take_(&cur, n * hidden * 2);
        const acc = take_(&cur, acc_len);
        const qkv_plane = n * heads * qkv_stride * 2;
        const q = take_(&cur, qkv_plane);
        const k = take_(&cur, qkv_plane);
        const v = take_(&cur, qkv_plane);
        const att = take_(&cur, n * hidden * 2);
        const mid = take_(&cur, n * @max(intermediate, hidden) * 2);
        const d_hw = if (use_pos_cache) t.pos_cache.d_hw else take_(&cur, n * 2 * 4);
        const d_idx = if (use_pos_cache) t.pos_cache.d_idx else take_(&cur, n * 4 * 4);
        const d_wts = if (use_pos_cache) t.pos_cache.d_wts else take_(&cur, n * 4 * 4);
        const tile_count: usize = if (use_pos_cache) t.pos_cache.tile_count else tiles_list.items.len;
        const d_tiles = if (use_pos_cache) t.pos_cache.d_tiles else take_(&cur, tile_count * @sizeOf(Tile4));
        const groups: []const StripGroup = if (use_pos_cache) t.pos_cache.groups else groups_list.items;
        if (cur > end) return error.ArenaExhausted;
        const ws = cur;
        const ws_len = end - cur;
        // Second half of acc serves as dynamic MXFP8 activation scratch (x_q + x_sf) while first half holds BF16 GEMM output.
        const acc_half = aligned(acc_len / 2);
        const mx_scratch = acc + acc_half;
        const mx_scratch_len = acc_len - acc_half;

        errdefer @import("qwen_completion.zig").drain(t.d, t.s);
        if (!use_pos_cache) {
            try t.upload(d_hw, std.mem.sliceAsBytes(hw_owned));
            try t.upload(d_idx, std.mem.sliceAsBytes(idx_owned));
            try t.upload(d_wts, std.mem.sliceAsBytes(wts_owned));
            if (t.fast.tc_attn != null or use_attn_v2) try t.upload(d_tiles, std.mem.sliceAsBytes(tiles_list.items));
        }

        const lc = &t.lt_cache.?;
        const runLin = struct {
            fn f(tw: *Tower, cache: *LtCache, m_rows: usize, out_n: usize, in_k: usize, x_in: u64, w_bf: u64, w_mx: MxWeight, bias: u64, dst: u64, mx_base: u64, mx_cap: usize, wsp: u64, wsl: usize) !void {
                if (tw.mx8_on and m_rows >= 128 and w_mx.q != 0) {
                    const xsz = mx8Size(m_rows, in_k);
                    if (xsz.q + xsz.sf <= mx_cap) {
                        try tw.launchQuantMx8(tw.fast.quant_mxfp8.?, x_in, mx_base, mx_base + xsz.q, m_rows, in_k);
                        return cache.runMx8Bias(m_rows, out_n, align128(in_k), mx_base, mx_base + xsz.q, w_mx.q, w_mx.sf, bias, dst, wsp, wsl, tw.s, false);
                    }
                }
                return cache.runBf16Bias(m_rows, out_n, in_k, x_in, w_bf, bias, dst, wsp, wsl, tw.s);
            }
        }.f;

        const m4 = n / (merge * merge);
        try runLin(t, lc, n, hidden, patch_width, d_px, t.patch_w, t.mx8_patch, t.patch_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
        try t.go(t.fast.embed_bf16.?, n, 1, 256, .{ acc, t.pos, d_idx, d_wts, x, int(hidden) });

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const n_int_total: i64 = @intCast(n * intermediate);
        const int_blocks = @min(@as(usize, 4096), ((n * intermediate + 7) / 8 + 255) / 256);

        const hid_mx = mx8Size(n, hidden);
        const use_mx8_blk = t.mx8_on and n >= 128 and hidden <= 2048 and (hidden % 128 == 0) and
            hid_mx.q + hid_mx.sf <= mx_scratch_len and
            t.fast.ln_mx8 != null and t.fast.res_ln_mx8 != null and
            c.depth > 0 and t.mx8_blocks[0].qkv.q != 0 and t.mx8_blocks[0].fc1.q != 0;
        const use_rope_v2 = (use_attn_v2 or (t.v166.ln_fix and t.fast.qkv_rope_bf16_v2 != null));

        if (strip_active and c.depth > 0) {
            // V16.6 L2-resident inner per-block strip-tiling: keeps qkv_w/proj_w (5.5 MB) and fc1_w/fc2_w (10.4 MB)
            // + active strip intermediates (<= 16 MB) hot inside Thor's 32 MiB L2!
            for (t.blocks[0..c.depth], 0..) |b, bi| {
                const mxb = t.mx8_blocks[bi];
                // Sub-loop 1: Attention sub-block over frame-aligned groups <= strip_m rows.
                for (groups) |grp| {
                    const g_plane = aligned(grp.rows * heads * qkv_stride * 2);
                    const q_s = q;
                    const k_s = q + g_plane;
                    const v_s = q + 2 * g_plane;
                    var sub0: usize = 0;
                    while (sub0 < grp.rows) {
                        const sub_m = nextStripM(grp.rows - sub0, strip_m);
                        const x_sub = x + (grp.row0 + sub0) * hidden * 2;
                        const hw_sub = d_hw + (grp.row0 + sub0) * 2 * 4;
                        if (use_mx8_blk and sub_m >= 128) {
                            const smx = mx8Size(sub_m, hidden);
                            try t.launchLnMx8(x_sub, b.norm1_w, b.norm1_b, mx_scratch, mx_scratch + smx.q, sub_m);
                            try lc.runMx8Bias(sub_m, 3 * hidden, hidden, mx_scratch, mx_scratch + smx.q, mxb.qkv.q, mxb.qkv.sf, b.qkv_b, acc, ws, ws_len, t.s, false);
                        } else {
                            try t.launchLn(x_sub, b.norm1_w, b.norm1_b, h, sub_m);
                            try runLin(t, lc, sub_m, 3 * hidden, hidden, h, b.qkv_w, mxb.qkv, b.qkv_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                        }
                        if ((use_rope_v2 or sub_m < grp.rows) and t.fast.qkv_rope_bf16_v2 != null) {
                            try t.go(t.fast.qkv_rope_bf16_v2.?, (sub_m + 3) / 4, 1, 128, .{ acc, hw_sub, t.inv, q_s, k_s, v_s, int(sub_m), int(grp.rows), int(sub0), int(heads), int(head_dim), int(qkv_stride) });
                        } else {
                            try t.go(t.fast.qkv_rope_bf16.?, (sub_m + 3) / 4, heads, 128, .{ acc, hw_sub, t.inv, q_s, k_s, v_s, int(grp.rows), int(heads), int(head_dim) });
                        }
                        sub0 += sub_m;
                    }
                    const grp_tiles = d_tiles + grp.tile_off * @sizeOf(Tile4);
                    if (use_attn_mx8 and grp.rows >= 128) {
                        const amx = mx8Size(grp.rows, t.proj_hp_k);
                        var a: cuda.Args = .{};
                        inline for (.{ q_s, k_s, v_s, att, att + amx.q, grp_tiles, int(grp.rows), int(heads), scale }) |arg| a.add(arg);
                        try cuda.launch.launch(t.fast.tc_attn_v2_mx8.?, .{ .grid = .{ .x = @intCast(grp.tile_len), .y = @intCast(heads) }, .block = .{ .x = 224 }, .shared = t.fast.tc_v2_smem }, t.s, &a);
                        try lc.runMx8Bias(grp.rows, hidden, t.proj_hp_k, att, att + amx.q, mxb.proj_hp.q, mxb.proj_hp.sf, b.proj_b, acc, ws, ws_len, t.s, false);
                    } else {
                        if (use_attn_v2) {
                            var a: cuda.Args = .{};
                            inline for (.{ q_s, k_s, v_s, att, grp_tiles, int(grp.rows), int(heads), scale }) |arg| a.add(arg);
                            try cuda.launch.launch(t.fast.tc_attn_v2.?, .{ .grid = .{ .x = @intCast(grp.tile_len), .y = @intCast(heads) }, .block = .{ .x = 224 }, .shared = t.fast.tc_v2_smem }, t.s, &a);
                        } else if (t.fast.tc_attn) |f_tc| {
                            var a: cuda.Args = .{};
                            inline for (.{ q_s, k_s, v_s, att, grp_tiles, int(grp.rows), int(heads), scale }) |arg| a.add(arg);
                            try cuda.launch.launch(f_tc, .{ .grid = .{ .x = @intCast(grp.tile_len), .y = @intCast(heads) }, .block = .{ .x = 288 }, .shared = t.fast.tc_smem }, t.s, &a);
                        } else {
                            var ls0: usize = 0;
                            for (grids[grp.g_start..grp.g_end]) |g| {
                                const len = @as(usize, g.h) * g.w;
                                try t.go(t.f.attention, (len + 63) / 64, heads, 64, .{ q_s, k_s, v_s, att, int(grp.rows), int(heads), int(ls0), int(len), scale });
                                ls0 += len;
                            }
                        }
                        try runLin(t, lc, grp.rows, hidden, hidden, att, b.proj_w, mxb.proj, b.proj_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                    }
                    const g_elems: i64 = @intCast(grp.rows * hidden);
                    const g_blks = @min(@as(usize, 4096), ((grp.rows * hidden + 7) / 8 + 255) / 256);
                    try t.go(t.fast.residual_bf16.?, g_blks, 1, 256, .{ acc, x + grp.row0 * hidden * 2, g_elems });
                }

                // Sub-loop 2: MLP sub-block over L2-resident strips <= strip_m rows.
                var m0: usize = 0;
                while (m0 < n) {
                    const m_cur = nextStripM(n - m0, strip_m);
                    const x_s = x + m0 * hidden * 2;
                    if (use_mx8_blk and m_cur >= 128) {
                        const smx = mx8Size(m_cur, hidden);
                        try t.launchLnMx8(x_s, b.norm2_w, b.norm2_b, mx_scratch, mx_scratch + smx.q, m_cur);
                        const mid_mx = mx8Size(m_cur, intermediate);
                        if (use_fc2_mx8 and mid_mx.q + mid_mx.sf <= mx_scratch_len) {
                            try lc.runMx8Bias(m_cur, intermediate, hidden, mx_scratch, mx_scratch + smx.q, mxb.fc1.q, mxb.fc1.sf, b.fc1_b, mid, ws, ws_len, t.s, false);
                            try t.launchGeluQuantMx8(mid, mx_scratch, mx_scratch + mid_mx.q, m_cur, intermediate, 1);
                            try lc.runMx8Bias(m_cur, hidden, t.fc2_k_pad, mx_scratch, mx_scratch + mid_mx.q, mxb.fc2.q, mxb.fc2.sf, b.fc2_b, acc, ws, ws_len, t.s, false);
                        } else {
                            try lc.runMx8Bias(m_cur, intermediate, hidden, mx_scratch, mx_scratch + smx.q, mxb.fc1.q, mxb.fc1.sf, b.fc1_b, mid, ws, ws_len, t.s, true);
                            try runLin(t, lc, m_cur, hidden, intermediate, mid, b.fc2_w, mxb.fc2, b.fc2_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                        }
                    } else {
                        // Use `att` (dead during MLP) as LN2 BF16 scratch so `h` stays untouched for final-block merger_norm.
                        try t.launchLn(x_s, b.norm2_w, b.norm2_b, att, m_cur);
                        try runLin(t, lc, m_cur, intermediate, hidden, att, b.fc1_w, mxb.fc1, b.fc1_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                        const m_int_elems: i64 = @intCast(m_cur * intermediate);
                        const m_int_blks = @min(@as(usize, 4096), ((m_cur * intermediate + 7) / 8 + 255) / 256);
                        try t.go(t.fast.gelu_bf16.?, m_int_blks, 1, 256, .{ acc, mid, m_int_elems, int(1) });
                        try runLin(t, lc, m_cur, hidden, intermediate, mid, b.fc2_w, mxb.fc2, b.fc2_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                    }
                    if (bi + 1 == c.depth) {
                        try t.launchResLn(acc, x_s, t.merger_norm_w, t.merger_norm_b, h + m0 * hidden * 2, m_cur);
                    } else {
                        const m_hid_elems: i64 = @intCast(m_cur * hidden);
                        const m_hid_blks = @min(@as(usize, 4096), ((m_cur * hidden + 7) / 8 + 255) / 256);
                        try t.go(t.fast.residual_bf16.?, m_hid_blks, 1, 256, .{ acc, x_s, m_hid_elems });
                    }
                    m0 += m_cur;
                }
            }
        } else {
            if (c.depth > 0) {
                if (use_mx8_blk) {
                    try t.launchLnMx8(x, t.blocks[0].norm1_w, t.blocks[0].norm1_b, mx_scratch, mx_scratch + hid_mx.q, n);
                } else {
                    try t.launchLn(x, t.blocks[0].norm1_w, t.blocks[0].norm1_b, h, n);
                }
            } else {
                try t.launchLn(x, t.merger_norm_w, t.merger_norm_b, h, n);
            }

            const rope_gx = (n + 3) / 4;
            for (t.blocks[0..c.depth], 0..) |b, bi| {
                const mxb = t.mx8_blocks[bi];
                if (use_mx8_blk) {
                    try lc.runMx8Bias(n, 3 * hidden, hidden, mx_scratch, mx_scratch + hid_mx.q, mxb.qkv.q, mxb.qkv.sf, b.qkv_b, acc, ws, ws_len, t.s, false);
                } else {
                    try runLin(t, lc, n, 3 * hidden, hidden, h, b.qkv_w, mxb.qkv, b.qkv_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                }
                if (use_rope_v2) {
                    try t.go(t.fast.qkv_rope_bf16_v2.?, rope_gx, 1, 128, .{ acc, d_hw, t.inv, q, k, v, int(n), int(n), int(0), int(heads), int(head_dim), int(qkv_stride) });
                } else {
                    try t.go(t.fast.qkv_rope_bf16.?, rope_gx, heads, 128, .{ acc, d_hw, t.inv, q, k, v, int(n), int(heads), int(head_dim) });
                }
                if (use_attn_mx8 and n >= 128) {
                    const amx = mx8Size(n, t.proj_hp_k);
                    var a: cuda.Args = .{};
                    inline for (.{ q, k, v, att, att + amx.q, d_tiles, int(n), int(heads), scale }) |arg| a.add(arg);
                    try cuda.launch.launch(t.fast.tc_attn_v2_mx8.?, .{ .grid = .{ .x = @intCast(tile_count), .y = @intCast(heads) }, .block = .{ .x = 224 }, .shared = t.fast.tc_v2_smem }, t.s, &a);
                    try lc.runMx8Bias(n, hidden, t.proj_hp_k, att, att + amx.q, mxb.proj_hp.q, mxb.proj_hp.sf, b.proj_b, acc, ws, ws_len, t.s, false);
                } else {
                    if (use_attn_v2) {
                        var a: cuda.Args = .{};
                        inline for (.{ q, k, v, att, d_tiles, int(n), int(heads), scale }) |arg| a.add(arg);
                        try cuda.launch.launch(t.fast.tc_attn_v2.?, .{ .grid = .{ .x = @intCast(tile_count), .y = @intCast(heads) }, .block = .{ .x = 224 }, .shared = t.fast.tc_v2_smem }, t.s, &a);
                    } else if (t.fast.tc_attn) |f_tc| {
                        var a: cuda.Args = .{};
                        inline for (.{ q, k, v, att, d_tiles, int(n), int(heads), scale }) |arg| a.add(arg);
                        try cuda.launch.launch(f_tc, .{ .grid = .{ .x = @intCast(tile_count), .y = @intCast(heads) }, .block = .{ .x = 288 }, .shared = t.fast.tc_smem }, t.s, &a);
                    } else {
                        var s0: usize = 0;
                        for (grids) |g| {
                            const len = @as(usize, g.h) * g.w;
                            try t.go(t.f.attention, (len + 63) / 64, heads, 64, .{ q, k, v, att, int(n), int(heads), int(s0), int(len), scale });
                            s0 += len;
                        }
                    }
                    try runLin(t, lc, n, hidden, hidden, att, b.proj_w, mxb.proj, b.proj_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                }
                // Fused proj residual + norm2 (+ inline MXFP8 quant when active)
                if (use_mx8_blk) {
                    try t.launchResLnMx8(acc, x, b.norm2_w, b.norm2_b, mx_scratch, mx_scratch + hid_mx.q, n);
                    const mid_mx = mx8Size(n, intermediate);
                    if (use_fc2_mx8 and mid_mx.q + mid_mx.sf <= mx_scratch_len) {
                        try lc.runMx8Bias(n, intermediate, hidden, mx_scratch, mx_scratch + hid_mx.q, mxb.fc1.q, mxb.fc1.sf, b.fc1_b, mid, ws, ws_len, t.s, false);
                        try t.launchGeluQuantMx8(mid, mx_scratch, mx_scratch + mid_mx.q, n, intermediate, 1);
                        try lc.runMx8Bias(n, hidden, t.fc2_k_pad, mx_scratch, mx_scratch + mid_mx.q, mxb.fc2.q, mxb.fc2.sf, b.fc2_b, acc, ws, ws_len, t.s, false);
                    } else {
                        // Fused cuBLASLt EPILOGUE_GELU_BIAS writes gelu_tanh(h @ fc1_w^T + fc1_b) directly into `mid`!
                        try lc.runMx8Bias(n, intermediate, hidden, mx_scratch, mx_scratch + hid_mx.q, mxb.fc1.q, mxb.fc1.sf, b.fc1_b, mid, ws, ws_len, t.s, true);
                        try runLin(t, lc, n, hidden, intermediate, mid, b.fc2_w, mxb.fc2, b.fc2_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                    }
                } else {
                    try t.launchResLn(acc, x, b.norm2_w, b.norm2_b, h, n);
                    try runLin(t, lc, n, intermediate, hidden, h, b.fc1_w, mxb.fc1, b.fc1_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                    try t.go(t.fast.gelu_bf16.?, int_blocks, 1, 256, .{ acc, mid, n_int_total, int(1) });
                    try runLin(t, lc, n, hidden, intermediate, mid, b.fc2_w, mxb.fc2, b.fc2_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
                }
                // Fused fc2 residual + next block's norm1 (or merger_norm on the final block)
                if (bi + 1 < c.depth) {
                    const nb = t.blocks[bi + 1];
                    if (use_mx8_blk) {
                        try t.launchResLnMx8(acc, x, nb.norm1_w, nb.norm1_b, mx_scratch, mx_scratch + hid_mx.q, n);
                    } else {
                        try t.launchResLn(acc, x, nb.norm1_w, nb.norm1_b, h, n);
                    }
                } else {
                    try t.launchResLn(acc, x, t.merger_norm_w, t.merger_norm_b, h, n);
                }
            }
        }
        // merger: four merge-ordered rows read as one of 4608 (exact erf GELU)
        try runLin(t, lc, m4, merged, merged, h, t.fc1_w, t.mx8_fc1, t.fc1_b, acc, mx_scratch, mx_scratch_len, ws, ws_len);
        const m4_mx = mx8Size(m4, merged);
        if (t.v166.fc2_mx8 and t.mx8_on and m4 >= 128 and t.mx8_fc2.q != 0 and t.fast.gelu_quant_mxfp8 != null and m4_mx.q + m4_mx.sf <= mx_scratch_len) {
            try t.launchGeluQuantMx8(acc, mx_scratch, mx_scratch + m4_mx.q, m4, merged, 0);
            try lc.runMx8Bias(m4, out_hidden, merged, mx_scratch, mx_scratch + m4_mx.q, t.mx8_fc2.q, t.mx8_fc2.sf, t.fc2_b, out, ws, ws_len, t.s, false);
        } else {
            const m4_merged_total: i64 = @intCast(m4 * merged);
            const m4_blocks = @min(@as(usize, 4096), ((m4 * merged + 7) / 8 + 255) / 256);
            try t.go(t.fast.gelu_bf16.?, m4_blocks, 1, 256, .{ acc, mid, m4_merged_total, int(0) });
            // Merger fc2 writes bf16+bias straight into `out`, eliminating tf_qv_bias_cast!
            try runLin(t, lc, m4, out_hidden, merged, mid, t.fc2_w, t.mx8_fc2, t.fc2_b, out, mx_scratch, mx_scratch_len, ws, ws_len);
        }
        if (do_sync) try t.s.synchronize();
    }

    /// `encode` over `Matmuls`, cuBLASLt's or a test's; a failure drains the stream before an upload's source is freed.
    pub fn encodeWith(t: *Tower, pixels: []const f32, grids: []const Grid, out: u64, comptime Matmuls: type) !void {
        var n: usize = 0;
        for (grids) |g| {
            if (g.h == 0 or g.w == 0 or g.h % merge != 0 or g.w % merge != 0) return error.BadImageGrid;
            n += @as(usize, g.h) * g.w;
        }
        const cap_n = if (t.max_batch_patches > 0) t.max_batch_patches else max_patches;
        if (n == 0 or n > cap_n or pixels.len != n * patch_width) return error.BadImagePatches;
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
        const end = t.scratch + (if (t.scratch_cap > 0) t.scratch_cap else scratchBytes(c, cap_n));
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

test "v166 padded MXFP8 sizing, strip partitioning, and position/tile grouping invariants" {
    try std.testing.expect(!mx8Eligible(1152, 4304));
    try std.testing.expect(mx8EligiblePadded(1152, 4304));
    try std.testing.expectEqual(@as(usize, 4352), align128(4304));
    const fc2_w = mx8Size(1152, 4304);
    try std.testing.expectEqual(aligned(1152 * 4352), fc2_w.q);
    try std.testing.expectEqual(aligned(1152 * 136), fc2_w.sf);

    // Strip partitioning never leaves a <128 tail when total >= 128.
    const cases = [_][2]usize{ .{ 14080, 1024 }, .{ 14080, 2048 }, .{ 16128, 1024 }, .{ 2304, 1024 }, .{ 2100, 2048 }, .{ 880, 1024 } };
    for (cases) |tc| {
        var rem = tc[0];
        var sum: usize = 0;
        while (rem > 0) {
            const step = nextStripM(rem, tc[1]);
            try std.testing.expect(step >= 128 and step <= tc[1]);
            rem -= step;
            sum += step;
        }
        try std.testing.expectEqual(tc[0], sum);
    }

    // Strip-group builder packs identical 640p frames into 2-frame (1760-patch) groups for strip_m=2048.
    const gpa = std.testing.allocator;
    const grids: [4]Grid = @splat(.{ .h = 22, .w = 40 });
    const n: usize = 4 * 880;
    const hw = try gpa.alloc(i32, n * 2);
    defer gpa.free(hw);
    const idx = try gpa.alloc(i32, n * 4);
    defer gpa.free(idx);
    const wts = try gpa.alloc(f32, n * 4);
    defer gpa.free(wts);
    var tiles: std.ArrayList(Tower.Tile4) = .empty;
    defer tiles.deinit(gpa);
    var groups: std.ArrayList(StripGroup) = .empty;
    defer groups.deinit(gpa);
    try Tower.buildPosAndTiles(gpa, &grids, true, 2048, hw, idx, wts, &tiles, &groups);
    try std.testing.expectEqual(@as(usize, 2), groups.items.len);
    try std.testing.expectEqual(@as(usize, 0), groups.items[0].row0);
    try std.testing.expectEqual(@as(usize, 1760), groups.items[0].rows);
    try std.testing.expectEqual(@as(usize, 1760), groups.items[1].row0);
    try std.testing.expectEqual(@as(usize, 1760), groups.items[1].rows);
    try std.testing.expectEqual(@as(usize, 14), groups.items[0].tile_len);
    try std.testing.expectEqual(@as(i32, 0), tiles.items[0].s0);
    try std.testing.expectEqual(@as(i32, 880), tiles.items[7].s0);
    // Deduplicated positions match frame 0 bit-for-bit.
    try std.testing.expectEqualSlices(i32, hw[0 .. 880 * 2], hw[880 * 2 .. 1760 * 2]);
    try std.testing.expectEqualSlices(i32, idx[0 .. 880 * 4], idx[880 * 4 .. 1760 * 4]);
    try std.testing.expectEqualSlices(f32, wts[0 .. 880 * 4], wts[880 * 4 .. 1760 * 4]);
}

test "v166 cross-worker integration: MAX_PATCHES scratch fit, ATTN_MX8 att fit, and PosCache LRU miss invalidation" {
    try std.testing.expectEqual(@as(usize, max_patches), parseMaxBatchPatches(null));
    try std.testing.expectEqual(@as(usize, max_patches), parseMaxBatchPatches("0"));
    try std.testing.expectEqual(@as(usize, max_patches), parseMaxBatchPatches("8192"));
    try std.testing.expectEqual(@as(usize, 40960), parseMaxBatchPatches("40960"));
    try std.testing.expectEqual(@as(usize, max_batch_patches_ceiling), parseMaxBatchPatches("999999"));

    // Qwen4-35B vision config: verify scratchBytes(c, 40960) covers full 16f_1024 (36,864 patches) & 40,960 max + >=32 MiB ws.
    const cfg: Config = .{
        .hidden = 1152,
        .heads = 16,
        .depth = 27,
        .intermediate = 4304,
        .out_hidden = 2048,
        .image_token = 151655,
        .vision_start = 151652,
        .vision_end = 151653,
    };
    for ([_]usize{ max_patches, 36864, 40960, max_batch_patches_ceiling }) |cap_n| {
        const sc = Tower.scratchBytes(cfg, cap_n);
        const qkv_stride: usize = 80;
        const max_tiles = cap_n / (merge * merge);
        var used: usize = 0;
        used += aligned(cap_n * patch_width * 2);
        used += aligned(cap_n * cfg.hidden * 2) * 2;
        used += aligned(cap_n * @max(3 * cfg.hidden, cfg.intermediate) * 4);
        used += aligned(cap_n * cfg.heads * qkv_stride * 2) * 3;
        used += aligned(cap_n * cfg.hidden * 2);
        used += aligned(cap_n * @max(cfg.intermediate, cfg.hidden) * 2);
        used += aligned(cap_n * 2 * 4) + aligned(cap_n * 4 * 4) + aligned(cap_n * 4 * 4);
        used += aligned(max_tiles * @sizeOf(Tower.Tile4));
        try std.testing.expect(used + workspace_bytes <= sc);
    }

    // Verify fused ATTN_MX8 epilogue (proj_hp_k = 1536) fits strictly inside `att` (n * hidden * 2) across all batch sizes.
    const proj_hp_k = align128(cfg.heads * ((cfg.headDim() + 31) & ~@as(usize, 31)));
    try std.testing.expectEqual(@as(usize, 1536), proj_hp_k);
    for ([_]usize{ 128, 129, 880, 1760, 2304, 14080, 36864, 40960 }) |m_rows| {
        const amx = mx8Size(m_rows, proj_hp_k);
        try std.testing.expect(amx.q + amx.sf <= aligned(m_rows * cfg.hidden * 2));
    }

    // Verify PosCache key invalidates across partial LRU miss batches and strip mode transitions.
    const g16: [16]Grid = @splat(.{ .h = 22, .w = 40 });
    const g2: [2]Grid = @splat(.{ .h = 22, .w = 40 });
    const g1: [1]Grid = @splat(.{ .h = 22, .w = 40 });
    const g1_alt: [1]Grid = @splat(.{ .h = 36, .w = 64 });
    var pc: PosCache = .{
        .buf = .{ .d = undefined, .ptr = 0x1000, .len = 64 },
        .grids = @constCast(&g16),
        .n = 16 * 880,
        .strip_m = 2048,
    };
    try std.testing.expect(pc.matches(&g16, 16 * 880, 2048));
    try std.testing.expect(!pc.matches(&g16, 16 * 880, 0)); // strip_active toggled off
    try std.testing.expect(!pc.matches(&g2, 2 * 880, 2048)); // partial LRU miss (2 frames)
    try std.testing.expect(!pc.matches(&g1, 880, 0)); // single LRU miss frame
    pc.grids = @constCast(&g1);
    pc.n = 880;
    pc.strip_m = 0;
    try std.testing.expect(pc.matches(&g1, 880, 0));
    try std.testing.expect(!pc.matches(&g1_alt, 2304, 0));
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
