//! Muse Glimmer 1.5 HIP vision tower: 0-bit-diff packed/bf16 storage, bounded 50-layer rocBLAS-vs-cuBLASLt parity.
const std = @import("std");
const hip = @import("hip");
pub const VisionConfig = @import("vision_config.zig").VisionConfig;
const vplan = @import("vision_plan.zig");
const wts = @import("hip_vision_weights.zig");

/// The host plan and decoders the contract checks the device decoders against.
pub const vision_plan = vplan;
pub const splice = @import("vision_splice.zig");
pub const media = @import("media.zig");
pub const compare = @import("hip_vision_compare.zig");
pub const Config = VisionConfig;
pub const prefixes = wts.prefixes;
pub const Storage = wts.Storage;
pub const Linear = wts.Linear;
pub const Kernels = wts.Kernels;
pub const Layer = wts.Layer;
pub const Weights = wts.Weights;
pub const stagingBytes = wts.stagingBytes;
pub const weightBytes = wts.weightBytes;
pub const validateConfig = wts.validateConfig;

const Allocator = std.mem.Allocator;

fn copyDevice(r: *const hip.Runtime, s: hip.Stream, dst: u64, src: u64, n: usize) !void {
    try hip.runtime.check(r.api.hipMemcpyDtoDAsync(@ptrFromInt(dst), @ptrFromInt(src), n, s.handle));
}

/// One image's device buffers at `rows` patches, 256-byte aligned in one allocation.
pub const Scratch = struct {
    px: u64 = 0, // f32 [N, K]
    h: u64 = 0, // bf16 [N, D]: the residual; then the projection's bf16 rows [T, text]
    n: u64 = 0, // bf16 [N, D]: a norm's rows or projection update
    att: u64 = 0, // bf16 [N, D]; then the adapter's second rows [T, P]
    qkv: u64 = 0, // bf16 [N, 3 D]; then the adapter's first rows [T, P]
    mlp: u64 = 0, // bf16 [N, F]; then the merged rows [T, 4 D]
    acc: u64 = 0, // f32 [N, D]: patch-dot sums before pos_add
    idx: u64 = 0, // i32 [N, 4]
    tw: u64 = 0, // f32 [N, 4]
    cs: u64 = 0, // f32 [N, head_dim / 2]
    sn: u64 = 0,
    src: u64 = 0, // u32 [N]
    spans: u64 = 0, // u32 [windows + 1, 2]: the windows, then the whole image
    bytes: u64 = 0,

    pub fn of(c: *const VisionConfig, rows: u64) Scratch {
        const D: u64 = c.hidden_size;
        const F: u64 = c.intermediate_size;
        const P: u64 = c.projector_hidden_size;
        const tokens: u64 = (rows + 3) / 4;
        const half: u64 = c.headDim() / 2;
        var s: Scratch = .{};
        const parts = [_]struct { *u64, u64 }{
            .{ &s.px, rows * c.patchInputDim() * 4 },
            .{ &s.h, @max(rows * D * 2, tokens * c.text_hidden_size * 2) },
            .{ &s.n, rows * D * 2 },
            .{ &s.att, @max(rows * D * 2, tokens * P * 2) },
            .{ &s.qkv, @max(rows * 3 * D * 2, tokens * P * 2) },
            .{ &s.mlp, @max(rows * F * 2, tokens * c.out_hidden_size * 2) },
            .{ &s.acc, rows * D * 4 },
            .{ &s.idx, rows * 16 },
            .{ &s.tw, rows * 16 },
            .{ &s.cs, rows * half * 4 },
            .{ &s.sn, rows * half * 4 },
            .{ &s.src, rows * 4 },
            .{ &s.spans, (rows + 1) * 8 },
        };
        for (parts) |p| {
            p[0].* = s.bytes;
            s.bytes += std.mem.alignForward(u64, p[1], 256);
        }
        return s;
    }

    fn at(s: Scratch, base: u64) Scratch {
        var out = s;
        inline for (.{ "px", "h", "n", "att", "qkv", "mlp", "acc", "idx", "tw", "cs", "sn", "src", "spans" }) |f| @field(out, f) += base;
        return out;
    }
};

/// Refuses builds whose compiled HIP vision code object is not gfx12 (RDNA 4 WMMA).
pub fn requireGfx12Image(image_arch: []const u8) error{MuseGlimmerHipNeedsGfx12}!void {
    const caps = hip.caps.Caps.of(image_arch) orelse return error.MuseGlimmerHipNeedsGfx12;
    if (caps.matrix != .wmma12) return error.MuseGlimmerHipNeedsGfx12;
}

/// Refuses non-gfx12 builds, non-gfx12 GPUs, or mismatched image/device targets before weight access.
pub fn requireGfx12(image_arch: []const u8, device_arch: []const u8) error{ MuseGlimmerHipNeedsGfx12, UnsupportedGpu, KernelArch }!void {
    try requireGfx12Image(image_arch);
    const dev_caps = hip.caps.Caps.of(device_arch) orelse return error.UnsupportedGpu;
    if (dev_caps.matrix != .wmma12) return error.MuseGlimmerHipNeedsGfx12;
    if (!hip.caps.compatible(image_arch, device_arch)) return error.KernelArch;
}

fn activeDeviceArch(r: *hip.Runtime, out: []u8) ![]const u8 {
    const GetDevice = *const fn (*c_int) callconv(.c) hip.abi.Result;
    const get_device = r.lib.lookup(GetDevice, "hipGetDevice") orelse return error.MissingSymbol;
    var ordinal: c_int = 0;
    try hip.runtime.check(get_device(&ordinal));
    return hip.Device.archName(r, ordinal, out);
}

/// Verifies a packed projection decode into `staging[slot..]` fits within the staging allocation.
pub fn checkStagingSlot(staging_len: u64, l: Linear, slot: u64) error{VisionStagingOverflow}!void {
    const need_elems = std.math.mul(u64, l.rows, l.cols) catch return error.VisionStagingOverflow;
    const need_bytes = std.math.mul(u64, need_elems, 2) catch return error.VisionStagingOverflow;
    if (slot > staging_len or need_bytes > staging_len - slot) return error.VisionStagingOverflow;
}

pub const GridShape = struct { rows: usize, tokens: u32 };
pub const EncodeShape = struct { rows: usize, tokens: usize, patch_dim: usize };

/// Validates grid dimensions and token budget with checked arithmetic before any allocation or launch.
pub fn validateGrid(c: *const VisionConfig, gh: u32, gw: u32) error{ InvalidVisionGrid, TooManyImageTokens }!GridShape {
    if (gh == 0 or gw == 0 or c.merge_size != 2 or gh % c.merge_size != 0 or gw % c.merge_size != 0) return error.InvalidVisionGrid;
    if (c.pos_emb_height == 0 or c.pos_emb_width == 0 or c.pos_emb_height != c.pos_emb_width) return error.InvalidVisionGrid;
    const rows64 = std.math.mul(u64, gh, gw) catch return error.InvalidVisionGrid;
    if (rows64 > std.math.maxInt(u32)) return error.InvalidVisionGrid;
    const tokens64 = rows64 / 4;
    if (tokens64 == 0 or tokens64 > c.max_image_tokens) return error.TooManyImageTokens;
    return .{ .rows = @intCast(rows64), .tokens = @intCast(tokens64) };
}

/// Validates grid dimensions, token budget and pixel slice length before `Plan.init` allocates.
pub fn validateEncodeInput(c: *const VisionConfig, pixels_len: usize, gh: u32, gw: u32) !EncodeShape {
    const grid = try validateGrid(c, gh, gw);
    const patch_dim: u64 = c.patchInputDim();
    const need_pixels = std.math.mul(u64, grid.rows, patch_dim) catch return error.InvalidVisionPixels;
    if (pixels_len != need_pixels) return error.InvalidVisionPixels;
    return .{ .rows = grid.rows, .tokens = grid.tokens, .patch_dim = @intCast(patch_dim) };
}

/// Device bytes: weights, the packed layer's staging, scratch at max_image_tokens and rocBLAS's 32 MiB.
pub fn deviceBytes(c: *const VisionConfig, storage: Storage) u64 {
    const staging: u64 = if (storage == .@"packed") stagingBytes(c) else 0;
    return weightBytes(c, storage) + staging + Scratch.of(c, @as(u64, c.max_image_tokens) * 4).bytes + hip.blas.workspace_bytes;
}

/// Host upload buffers kept alive on the tower after stream synchronization fails, until quiescence.
pub const RetainedUpload = struct {
    plan: vplan.Plan,
    pixels: []f32,
    spans: []u32,

    fn deinit(u: *RetainedUpload, gpa: Allocator) void {
        gpa.free(u.spans);
        gpa.free(u.pixels);
        u.plan.deinit(gpa);
    }
};

pub const Tower = struct {
    gpa: Allocator,
    r: *const hip.Runtime,
    s: hip.Stream,
    c: VisionConfig,
    w: Weights,
    k: Kernels,
    blas: hip.blas.Blas,
    staging: ?hip.DeviceBuffer = null,
    scratch: ?hip.DeviceBuffer = null,
    cap: u64 = 0,
    /// Set once stream synchronization fails; subsequent encode calls fail fast so buffers cannot accumulate.
    sync_faulted: bool = false,
    /// Retained host upload buffers awaiting a proven stream drain before free.
    retained_upload: ?RetainedUpload = null,

    /// Opens the tower on stream `s`; enforces gfx12 and config bounds before weight access.
    pub fn open(gpa: Allocator, io: std.Io, r: *hip.Runtime, s: hip.Stream, dir: []const u8, storage: Storage) !*Tower {
        try requireGfx12Image(hip.kernels.arch);
        var arch_buf: [64]u8 = undefined;
        const dev_arch = activeDeviceArch(r, &arch_buf) catch return error.UnsupportedGpu;
        try requireGfx12(hip.kernels.arch, dev_arch);
        const c = (try VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.VisionNotInCheckpoint;
        try validateConfig(&c);
        const t = try gpa.create(Tower);
        errdefer gpa.destroy(t);
        var k = try Kernels.load(r);
        errdefer k.unload();
        var w = try Weights.load(gpa, io, r, s, &k, dir, &c, storage);
        errdefer w.deinit();
        var blas = try hip.blas.Blas.open(s);
        errdefer blas.close();
        t.* = .{ .gpa = gpa, .r = r, .s = s, .c = c, .w = w, .k = k, .blas = blas };
        if (storage == .@"packed") t.staging = try hip.DeviceBuffer.alloc(r, stagingBytes(&c));
        return t;
    }

    /// Frees retained upload buffers after the caller has proven `t.s` is quiesced.
    pub fn freeRetainedUploads(t: *Tower) void {
        if (t.retained_upload) |*u| {
            u.deinit(t.gpa);
            t.retained_upload = null;
        }
    }

    /// Reclaims retained upload buffers if `t.s` drains cleanly; returns whether the stream is quiesced.
    pub fn drainRetainedUploads(t: *Tower) bool {
        if (t.retained_upload == null) return true;
        t.s.synchronize() catch return false;
        t.freeRetainedUploads();
        return true;
    }

    fn retainFaultedUpload(t: *Tower, p: vplan.Plan, px: []f32, spans: []u32) void {
        std.debug.assert(t.retained_upload == null);
        t.retained_upload = .{ .plan = p, .pixels = px, .spans = spans };
        t.sync_faulted = true;
    }

    /// Frees device resources and unloads modules only after proving the stream drained; otherwise preserves them.
    pub fn deinit(t: *Tower) void {
        t.s.synchronize() catch |err| {
            if (!@import("builtin").is_test) std.log.warn("muse_glimmer HIP vision deinit: stream synchronize failed ({s}); retaining tower resources", .{@errorName(err)});
            return;
        };
        t.freeRetainedUploads();
        if (t.scratch) |*b| b.free();
        if (t.staging) |*b| b.free();
        t.blas.close();
        t.w.deinit();
        t.k.unload();
        const gpa = t.gpa;
        gpa.destroy(t);
    }

    /// The validated image token count for a gh x gw patch grid.
    pub fn tokensOf(t: *const Tower, gh: u32, gw: u32) error{ InvalidVisionGrid, TooManyImageTokens }!u32 {
        return (try validateGrid(&t.c, gh, gw)).tokens;
    }

    /// Device bytes the tower holds now: weights, staging and the scratch of the largest image so far.
    pub fn heldBytes(t: *const Tower) u64 {
        const staging: u64 = if (t.staging) |b| b.len else 0;
        return t.w.bytes + staging + t.cap;
    }

    fn ensure(t: *Tower, rows: u64) !Scratch {
        const plan = Scratch.of(&t.c, rows);
        if (t.scratch == null or plan.bytes > t.cap) {
            t.s.synchronize() catch |err| {
                t.sync_faulted = true;
                return err;
            };
            if (t.scratch) |*b| b.free();
            t.scratch = null;
            t.cap = 0;
            t.scratch = try hip.DeviceBuffer.alloc(t.r, plan.bytes);
            t.cap = plan.bytes;
        }
        return plan.at(t.scratch.?.base());
    }

    /// The bf16 rows of `l`: its own under bf16 storage, else decoded into staging slot `slot` after bounds check.
    fn rowsOf(t: *Tower, l: Linear, slot: u64) !u64 {
        if (l.kind == .bf16) return l.data;
        const buf = t.staging orelse return error.VisionStagingOverflow;
        try checkStagingSlot(buf.len, l, slot);
        const at = buf.base() + slot;
        try t.k.decode(t.s, l, at);
        return at;
    }

    fn upload(t: *Tower, dst: u64, bytes: []const u8) !void {
        try hip.runtime.check(t.r.api.hipMemcpyHtoDAsync(@ptrFromInt(dst), bytes.ptr, bytes.len, t.s.handle));
    }

    /// One image's raster patches [gh gw, 1176] f32 to text rows bf16 at `out`; drains the stream, returns tokens.
    pub fn encode(t: *Tower, pixels: []const f32, gh: u32, gw: u32, out: u64) !u32 {
        if (t.sync_faulted) return error.VisionStreamFaulted;
        const c = &t.c;
        const in = try validateEncodeInput(c, pixels.len, gh, gw);
        var p = try vplan.Plan.init(t.gpa, c, gh, gw);
        var retained = false;
        defer if (!retained) p.deinit(t.gpa);
        const N: usize = in.rows;
        const T: usize = in.tokens;
        const K: usize = in.patch_dim;
        const D: usize = c.hidden_size;
        const F: usize = c.intermediate_size;
        const P: usize = c.projector_hidden_size;
        const H: usize = c.num_attention_heads;
        const hd: usize = c.headDim();
        const s = t.s;
        const a = try t.ensure(N);
        // the rows go in window order: every step before attention and after it is per row
        const px = try t.gpa.alloc(f32, N * K);
        defer if (!retained) t.gpa.free(px);
        for (p.perm, 0..) |orig, row| @memcpy(px[row * K ..][0..K], pixels[orig * K ..][0..K]);
        const spans = try t.gpa.alloc(u32, 2 * (p.windows.len + 1));
        defer if (!retained) t.gpa.free(spans);
        var longest: usize = 0;
        for (p.windows, 0..) |win, i| {
            spans[2 * i] = win.start;
            spans[2 * i + 1] = win.len;
            longest = @max(longest, win.len);
        }
        spans[2 * p.windows.len] = 0;
        spans[2 * p.windows.len + 1] = @intCast(N);
        var queued = false;
        errdefer if (queued) {
            s.synchronize() catch {
                t.retainFaultedUpload(p, px, spans);
                retained = true;
            };
        };
        queued = true;
        try t.upload(a.px, std.mem.sliceAsBytes(px));
        try t.upload(a.idx, std.mem.sliceAsBytes(p.tap_idx));
        try t.upload(a.tw, std.mem.sliceAsBytes(p.tap_w));
        try t.upload(a.cs, std.mem.sliceAsBytes(p.cos));
        try t.upload(a.sn, std.mem.sliceAsBytes(p.sin));
        try t.upload(a.src, std.mem.sliceAsBytes(p.merge_src));
        try t.upload(a.spans, std.mem.sliceAsBytes(spans));
        const whole = a.spans + p.windows.len * 8;

        const g = &t.blas;
        const k = &t.k;
        const eps = c.layer_norm_eps;
        try k.patchProj(s, a.px, t.w.patch_w, a.acc, N, K, D);
        try k.posAdd(s, a.acc, t.w.pos, a.idx, a.tw, a.n, N, D);
        try k.layerNorm(s, a.n, t.w.ln_pre_w, t.w.ln_pre_b, a.h, N, D, eps);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const D64: u64 = D;
        const F64: u64 = F;
        const slot_proj: u64 = 3 * D64 * D64 * 2;
        const slot_fc1: u64 = slot_proj + D64 * D64 * 2;
        const slot_fc2: u64 = slot_fc1 + F64 * D64 * 2;
        for (t.w.layers, 0..) |l, i| {
            try k.layerNorm(s, a.h, l.norm1_w, l.norm1_b, a.n, N, D, eps);
            try g.project(a.n, try t.rowsOf(l.qkv, 0), a.qkv, N, 3 * D, D);
            try k.qkvRope(s, a.qkv, l.qkv_b, a.cs, a.sn, N, H, hd);
            if (c.is_full_layer[i]) {
                try k.attention(s, a.qkv, whole, 1, N, a.att, H, scale);
            } else {
                try k.attention(s, a.qkv, a.spans, p.windows.len, longest, a.att, H, scale);
            }
            try g.project(a.att, try t.rowsOf(l.proj, slot_proj), a.n, N, D, D);
            try k.residual(s, a.h, a.n, l.proj_b, N, D);
            try k.layerNorm(s, a.h, l.norm2_w, l.norm2_b, a.n, N, D, eps);
            try g.project(a.n, try t.rowsOf(l.fc1, slot_fc1), a.mlp, N, F, D);
            try k.biasGelu(s, a.mlp, l.fc1_b, N, F);
            try g.project(a.mlp, try t.rowsOf(l.fc2, slot_fc2), a.n, N, D, F);
            try k.residual(s, a.h, a.n, l.fc2_b, N, D);
        }
        try k.layerNorm(s, a.h, t.w.ln_post_w, t.w.ln_post_b, a.n, N, D, eps);
        try k.merge(s, a.n, a.src, a.mlp, T, D);
        try g.project(a.mlp, try t.rowsOf(t.w.ad1, 0), a.qkv, T, P, 4 * D);
        try k.gelu(s, a.qkv, T * P);
        try g.project(a.qkv, try t.rowsOf(t.w.ad2, 0), a.att, T, P, P);
        try k.gelu(s, a.att, T * P);
        try g.project(a.att, try t.rowsOf(t.w.proj, 0), a.h, T, c.text_hidden_size, P);
        try k.rms(s, a.h, out, T, c.text_hidden_size, c.perception_norm_eps);
        s.synchronize() catch |err| {
            queued = false;
            t.retainFaultedUpload(p, px, spans);
            retained = true;
            return err;
        };
        return @intCast(T);
    }
};

/// Copies a prefill chunk's image rows from the tower's `rows` [*, width] into its hidden rows `h` per `copies`.
pub fn spliceRows(r: *const hip.Runtime, s: hip.Stream, rows: u64, h: u64, width: usize, copies: []const splice.Copy) !void {
    const row_bytes: u64 = width * 2;
    for (copies) |cp| {
        if (cp.count == 0) continue;
        try copyDevice(r, s, h + cp.dst_row * row_bytes, rows + cp.src_row * row_bytes, cp.count * row_bytes);
    }
}

/// What the server reads of the tower: processor, image token, markers and limits (as cuda_vision.Offer).
pub const Offer = struct {
    pub const part_type = "image_url";
    pub const Marks = struct { open: u32, image: u32, close: u32 };
    pub const Limits = struct { image_tokens: u32, max_images: u32 };
    /// tokenizer.json's <|image_start|> and <|image_end|>, around image_token_id's run.
    pub const image_open: u32 = 200080;
    pub const image_close: u32 = 200081;

    tower: *Tower,
    io: std.Io,
    marks: Marks,
    mark_ids: [3]u32,
    limits: Limits,

    pub fn init(tower: *Tower, io: std.Io, limits: Limits) Offer {
        const image = tower.c.image_token_id;
        return .{
            .tower = tower,
            .io = io,
            .marks = .{ .open = image_open, .image = image, .close = image_close },
            .mark_ids = .{ image_open, image, image_close },
            .limits = .{ .image_tokens = @min(limits.image_tokens, tower.c.max_image_tokens), .max_images = limits.max_images },
        };
    }

    /// The server's processor (on the HTTP thread): media.zig's resize and patches, at most `max_tokens` tokens.
    pub fn prepare(o: *Offer, a: Allocator, bytes: []const u8, max_tokens: u32) !media.PreparedImage {
        return media.prepareImage(o.io, a, &o.tower.c, bytes, @min(max_tokens, o.limits.image_tokens));
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.ImageTooSmall => "the image is too small for Muse Glimmer 1.5's 28-pixel merge blocks",
            error.TooManyImageTokens => "the request's images exceed Muse Glimmer 1.5's image token budget: send fewer or smaller images",
            error.ImageRowsMismatch, error.ImageRowsOverlap => "an image's placeholder tokens do not match its rows: send images as image_url parts",
            else => null,
        };
    }
};

test "Scratch: every buffer 256-byte aligned and inside the allocation, reused slots fit largest consumer" {
    const c: VisionConfig = .{};
    const s = Scratch.of(&c, 16384);
    inline for (.{ "px", "h", "n", "att", "qkv", "mlp", "acc", "idx", "tw", "cs", "sn", "src", "spans" }) |f| {
        try std.testing.expectEqual(@as(u64, 0), @field(s, f) % 256);
        try std.testing.expect(@field(s, f) < s.bytes);
    }
    // the projection's bf16 rows [T, text] fit in the residual; the merged rows [T, 4 D] in mlp
    try std.testing.expect(16384 / 4 * @as(u64, c.text_hidden_size) * 2 <= s.n - s.h);
    try std.testing.expect(16384 / 4 * 4 * @as(u64, c.hidden_size) * 2 <= s.acc - s.mlp);

    // Witness geometry: D=1536, F=8960, P=8192 at 256 patches (64 merged tokens).
    var wide: VisionConfig = .{};
    wide.projector_hidden_size = 8192;
    const sw = Scratch.of(&wide, 256);
    const ad2_bytes: u64 = 64 * 8192 * 2; // 1,048,576
    try std.testing.expect(ad2_bytes <= sw.qkv - sw.att);
    try std.testing.expect(ad2_bytes <= sw.mlp - sw.qkv);
    try std.testing.expect(stagingBytes(&wide) >= 8192 * 8192 * 2);
    // Staging bounds check rejects overflowing adapter decode into smaller layer staging and accepts sized staging.
    const ad2_lin: Linear = .{ .kind = .mxfp8, .data = 1, .rows = 8192, .cols = 8192 };
    try std.testing.expectError(error.VisionStagingOverflow, checkStagingSlot(73_925_632, ad2_lin, 0));
    try checkStagingSlot(stagingBytes(&wide), ad2_lin, 0);
}

test "validateGrid, Tower.tokensOf and validateEncodeInput refuse overflowing u32 dims, odd grids and bad configs" {
    const c: VisionConfig = .{};
    var t: Tower = undefined;
    t.c = c;
    // Overflowing u32 products (1<<17 * 1<<17, 0xfffffffe * 0xfffffffe, 65536 * 65536) must error, never wrap or trap.
    for ([_][2]u32{ .{ 0, 2 }, .{ 2, 0 }, .{ 3, 2 }, .{ 1 << 16, 1 << 16 }, .{ 1 << 17, 1 << 17 }, .{ 0xffff_fffe, 0xffff_fffe }, .{ 0xffff_ffff, 0xffff_ffff } }) |g| {
        try std.testing.expectError(error.InvalidVisionGrid, validateGrid(&c, g[0], g[1]));
        try std.testing.expectError(error.InvalidVisionGrid, t.tokensOf(g[0], g[1]));
        try std.testing.expectError(error.InvalidVisionGrid, validateEncodeInput(&c, 0, g[0], g[1]));
    }
    // 130x130 patches = 4225 tokens > max_image_tokens (4096).
    try std.testing.expectError(error.TooManyImageTokens, validateGrid(&c, 130, 130));
    try std.testing.expectError(error.TooManyImageTokens, t.tokensOf(130, 130));
    try std.testing.expectError(error.TooManyImageTokens, validateEncodeInput(&c, 130 * 130 * c.patchInputDim(), 130, 130));
    try std.testing.expectError(error.InvalidVisionPixels, validateEncodeInput(&c, 1, 2, 2));
    var bad = c;
    bad.merge_size = 0;
    try std.testing.expectError(error.InvalidVisionGrid, validateGrid(&bad, 2, 2));
    bad = c;
    bad.pos_emb_height = 0;
    bad.pos_emb_width = 0;
    try std.testing.expectError(error.InvalidVisionGrid, validateGrid(&bad, 2, 2));
    try std.testing.expectError(error.InvalidVisionGrid, validateEncodeInput(&bad, 4 * bad.patchInputDim(), 2, 2));
    try std.testing.expectEqual(@as(u32, 1), try t.tokensOf(2, 2));
    try std.testing.expectEqual(@as(u32, 8), try t.tokensOf(4, 8));
    const ok = try validateEncodeInput(&c, 4 * c.patchInputDim(), 2, 2);
    try std.testing.expectEqual(@as(usize, 4), ok.rows);
    try std.testing.expectEqual(@as(usize, 1), ok.tokens);
}

test "Tower.open enforces gfx12 guard before checkpoint or weight access" {
    try requireGfx12("gfx1201", "gfx1201");
    try requireGfx12("gfx1200", "gfx1200");
    try std.testing.expectError(error.KernelArch, requireGfx12("gfx1201", "gfx1200"));
    for ([_][]const u8{ "", "gfx1030", "gfx1035", "gfx1100", "gfx1151", "gfx942" }) |arch| {
        try std.testing.expectError(error.MuseGlimmerHipNeedsGfx12, requireGfx12Image(arch));
        try std.testing.expectError(error.MuseGlimmerHipNeedsGfx12, requireGfx12(arch, "gfx1201"));
        if (hip.caps.Caps.of(arch) != null)
            try std.testing.expectError(error.MuseGlimmerHipNeedsGfx12, requireGfx12("gfx1201", arch))
        else
            try std.testing.expectError(error.UnsupportedGpu, requireGfx12("gfx1201", arch));
    }
    // Host build has empty hip.kernels.arch: Tower.open refuses before touching r or dir.
    var fake_r: hip.Runtime = undefined;
    const fake_s: hip.Stream = undefined;
    try std.testing.expectError(
        error.MuseGlimmerHipNeedsGfx12,
        Tower.open(std.testing.allocator, std.testing.io, &fake_r, fake_s, "/nonexistent-vision-dir", .@"packed"),
    );
}

test {
    _ = &Offer.prepare;
    _ = &spliceRows;
    _ = wts;
    _ = compare;
    _ = @import("hip_vision_kernels.zig");
    _ = @import("hip_vision_stem_test.zig");
    _ = @import("hip_vision_teardown_test.zig");
    _ = @import("hip_vision_parity_test.zig");
    _ = vplan;
    _ = splice;
}
