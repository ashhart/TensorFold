//! Muse Glimmer 1.5's image tower, adapter, projection and perception norm on HIP: patches to text rows bf16.
const std = @import("std");
const hip = @import("hip");
pub const VisionConfig = @import("vision_config.zig").VisionConfig;
const vplan = @import("vision_plan.zig");
const wts = @import("hip_vision_weights.zig");

/// The host plan and decoders the contract checks the device decoders against.
pub const vision_plan = vplan;
pub const splice = @import("vision_splice.zig");
pub const media = @import("media.zig");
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

pub const EncodeShape = struct { rows: usize, tokens: usize, patch_dim: usize };

/// Validates grid dimensions, token budget and pixel slice length before `Plan.init` allocates.
pub fn validateEncodeInput(c: *const VisionConfig, pixels_len: usize, gh: u32, gw: u32) !EncodeShape {
    if (gh == 0 or gw == 0 or c.merge_size != 2 or gh % c.merge_size != 0 or gw % c.merge_size != 0) return error.InvalidVisionGrid;
    if (c.pos_emb_height == 0 or c.pos_emb_width == 0 or c.pos_emb_height != c.pos_emb_width) return error.InvalidVisionGrid;
    const rows64 = std.math.mul(u64, gh, gw) catch return error.InvalidVisionGrid;
    if (rows64 > std.math.maxInt(u32)) return error.InvalidVisionGrid;
    const tokens64 = rows64 / 4;
    if (tokens64 == 0 or tokens64 > c.max_image_tokens) return error.TooManyImageTokens;
    const patch_dim: u64 = c.patchInputDim();
    const need_pixels = std.math.mul(u64, rows64, patch_dim) catch return error.InvalidVisionPixels;
    if (pixels_len != need_pixels) return error.InvalidVisionPixels;
    return .{ .rows = @intCast(rows64), .tokens = @intCast(tokens64), .patch_dim = @intCast(patch_dim) };
}

/// Device bytes: weights, the packed layer's staging, scratch at max_image_tokens and rocBLAS's 32 MiB.
pub fn deviceBytes(c: *const VisionConfig, storage: Storage) u64 {
    const staging: u64 = if (storage == .@"packed") stagingBytes(c) else 0;
    return weightBytes(c, storage) + staging + Scratch.of(c, @as(u64, c.max_image_tokens) * 4).bytes + hip.blas.workspace_bytes;
}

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

    pub fn deinit(t: *Tower) void {
        t.s.synchronize() catch {};
        if (t.scratch) |*b| b.free();
        if (t.staging) |*b| b.free();
        t.blas.close();
        t.w.deinit();
        t.k.unload();
        const gpa = t.gpa;
        gpa.destroy(t);
    }

    /// The image tokens a grid of gh x gw patches gives.
    pub fn tokensOf(t: *const Tower, gh: u32, gw: u32) u32 {
        return (gh / t.c.merge_size) * (gw / t.c.merge_size);
    }

    /// Device bytes the tower holds now: weights, staging and the scratch of the largest image so far.
    pub fn heldBytes(t: *const Tower) u64 {
        const staging: u64 = if (t.staging) |b| b.len else 0;
        return t.w.bytes + staging + t.cap;
    }

    fn ensure(t: *Tower, rows: u64) !Scratch {
        const plan = Scratch.of(&t.c, rows);
        if (t.scratch == null or plan.bytes > t.cap) {
            try t.s.synchronize();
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
        const c = &t.c;
        const in = try validateEncodeInput(c, pixels.len, gh, gw);
        var p = try vplan.Plan.init(t.gpa, c, gh, gw);
        defer p.deinit(t.gpa);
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
        defer t.gpa.free(px);
        for (p.perm, 0..) |orig, row| @memcpy(px[row * K ..][0..K], pixels[orig * K ..][0..K]);
        const spans = try t.gpa.alloc(u32, 2 * (p.windows.len + 1));
        defer t.gpa.free(spans);
        var longest: usize = 0;
        for (p.windows, 0..) |win, i| {
            spans[2 * i] = win.start;
            spans[2 * i + 1] = win.len;
            longest = @max(longest, win.len);
        }
        spans[2 * p.windows.len] = 0;
        spans[2 * p.windows.len + 1] = @intCast(N);
        errdefer s.synchronize() catch {};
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
        try s.synchronize();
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

test "validateEncodeInput refuses oversized grids, zero pos sides and mismatched pixel buffers before Plan.init" {
    const c: VisionConfig = .{};
    try std.testing.expectError(error.InvalidVisionGrid, validateEncodeInput(&c, 0, 0, 2));
    try std.testing.expectError(error.InvalidVisionGrid, validateEncodeInput(&c, 0, 3, 2));
    try std.testing.expectError(error.InvalidVisionGrid, validateEncodeInput(&c, 0, 1 << 16, 1 << 16));
    // 130x130 patches = 4225 tokens > max_image_tokens (4096)
    try std.testing.expectError(error.TooManyImageTokens, validateEncodeInput(&c, 130 * 130 * c.patchInputDim(), 130, 130));
    try std.testing.expectError(error.InvalidVisionPixels, validateEncodeInput(&c, 1, 2, 2));
    var bad = c;
    bad.pos_emb_height = 0;
    bad.pos_emb_width = 0;
    try std.testing.expectError(error.InvalidVisionGrid, validateEncodeInput(&bad, 4 * bad.patchInputDim(), 2, 2));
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

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact replica of CUDA vision.cu:45-51 and reduce.cuh:11-16 (32-lane strided accumulation + XOR butterfly tree).
fn warpTreeDot(xr: []const f32, wr: []const u16) f32 {
    var lanes: [32]f32 = @splat(0.0);
    for (0..xr.len) |i| {
        const prod: f32 = xr[i] * bf16ToF32(wr[i]);
        lanes[i & 31] = lanes[i & 31] + prod;
    }
    var m: usize = 16;
    while (m > 0) : (m >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = lanes[l] + lanes[l ^ m];
        lanes = next;
    }
    return lanes[0];
}

/// Exact replica of zig/kernels/cuda/muse_glimmer/vision.cu:33-95 for whole-stem comparison.
fn cudaStemRef(c: *const VisionConfig, pixels: []const f32, w_bf16: []const u16, pos_bf16: []const u16, gh: u32, gw: u32, D: usize, out: []u16) void {
    const K: usize = c.patchInputDim();
    const N: usize = @as(usize, gh) * gw;
    const side: u32 = c.pos_emb_height;
    const gh_eff: u32 = if (c.use_ij_pos_encoding) gh else gw;
    const gw_eff: u32 = if (c.use_ij_pos_encoding) gw else gh;
    const h_scale: f32 = @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gh_eff));
    const w_scale: f32 = @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gw_eff));
    for (0..N) |r| {
        const py: u32 = @intCast(r / gw_eff);
        const px: u32 = @intCast(r % gw_eff);
        const h_pos = (@as(f32, @floatFromInt(py)) + 0.5) * h_scale - 0.5;
        const w_pos = (@as(f32, @floatFromInt(px)) + 0.5) * w_scale - 0.5;
        const hf: i32 = @intFromFloat(@floor(h_pos));
        const wf: i32 = @intFromFloat(@floor(w_pos));
        const hc = hf + 1;
        const wc = wf + 1;
        const h_frac = h_pos - @as(f32, @floatFromInt(hf));
        const w_frac = w_pos - @as(f32, @floatFromInt(wf));
        const hf_ok = hf >= 0 and hf < @as(i32, @intCast(side));
        const hc_ok = hc >= 0 and hc < @as(i32, @intCast(side));
        const wf_ok = wf >= 0 and wf < @as(i32, @intCast(side));
        const wc_ok = wc >= 0 and wc < @as(i32, @intCast(side));
        const hf_c: usize = @intCast(std.math.clamp(hf, 0, @as(i32, @intCast(side)) - 1));
        const hc_c: usize = @intCast(std.math.clamp(hc, 0, @as(i32, @intCast(side)) - 1));
        const wf_c: usize = @intCast(std.math.clamp(wf, 0, @as(i32, @intCast(side)) - 1));
        const wc_c: usize = @intCast(std.math.clamp(wc, 0, @as(i32, @intCast(side)) - 1));
        const om_h = 1.0 - h_frac;
        const om_w = 1.0 - w_frac;
        const w00: f32 = if (hf_ok and wf_ok) om_h * om_w else 0.0;
        const w01: f32 = if (hf_ok and wc_ok) om_h * w_frac else 0.0;
        const w10: f32 = if (hc_ok and wf_ok) h_frac * om_w else 0.0;
        const w11: f32 = if (hc_ok and wc_ok) h_frac * w_frac else 0.0;
        const side_u: usize = side;
        for (0..D) |d| {
            const acc = warpTreeDot(pixels[r * K ..][0..K], w_bf16[d * K ..][0..K]);
            var pval: f32 = w00 * bf16ToF32(pos_bf16[(hf_c * side_u + wf_c) * D + d]);
            pval += w01 * bf16ToF32(pos_bf16[(hf_c * side_u + wc_c) * D + d]);
            pval += w10 * bf16ToF32(pos_bf16[(hc_c * side_u + wf_c) * D + d]);
            pval += w11 * bf16ToF32(pos_bf16[(hc_c * side_u + wc_c) * D + d]);
            out[r * D + d] = vplan.bf16Bits(acc + pval);
        }
    }
}

/// Exact host model of the HIP stem: Plan.init + tf_mgv_patch_proj (warp tree) + tf_mgv_pos_add.
fn hipStemModel(a: Allocator, c: *const VisionConfig, pixels: []const f32, w_bf16: []const u16, pos_bf16: []const u16, gh: u32, gw: u32, D: usize, out_raster: []u16) !void {
    var p = try vplan.Plan.init(a, c, gh, gw);
    defer p.deinit(a);
    const K: usize = c.patchInputDim();
    for (p.perm, 0..) |orig, row| {
        for (0..D) |d| {
            const acc = warpTreeDot(pixels[@as(usize, orig) * K ..][0..K], w_bf16[d * K ..][0..K]);
            var pval: f32 = p.tap_w[row * 4] * bf16ToF32(pos_bf16[@as(usize, @intCast(p.tap_idx[row * 4])) * D + d]);
            for (1..4) |t| {
                const idx: usize = @intCast(p.tap_idx[row * 4 + t]);
                pval += p.tap_w[row * 4 + t] * bf16ToF32(pos_bf16[idx * D + d]);
            }
            out_raster[@as(usize, orig) * D + d] = vplan.bf16Bits(acc + pval);
        }
    }
}

test "stem warp reduction tree matches CUDA on lanes (1, 2^-24, -1) and diverges from serial dot" {
    var px: [32]f32 = @splat(0.0);
    var w: [32]u16 = @splat(0);
    px[0] = 1.0;
    px[1] = 0x1p-24;
    px[2] = -1.0;
    w[0] = vplan.bf16Bits(1.0);
    w[1] = vplan.bf16Bits(1.0);
    w[2] = vplan.bf16Bits(1.0);
    const tree = warpTreeDot(&px, &w);
    var serial: f32 = 0.0;
    for (px, w) |x, wb| serial = serial + x * bf16ToF32(wb);
    try std.testing.expectEqual(@as(f32, 0x1p-24), tree);
    try std.testing.expectEqual(@as(f32, 0.0), serial);
    try std.testing.expectEqual(@as(u16, 0x3380), vplan.bf16Bits(tree));
    try std.testing.expectEqual(@as(u16, 0x0000), vplan.bf16Bits(serial));
}

test "whole-stem parity: real media.prepareRgbImage FP32 output matches CUDA stem (witness and rectangular grids)" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    const K: usize = c.patchInputDim();

    // 1. Witness: RGB sample 2, zero pos table, weight 0.625 -> -0.61328125 (not -0.6171875).
    const rgb_w = try a.alloc(u8, 28 * 28 * 3);
    defer a.free(rgb_w);
    @memset(rgb_w, 2);
    const prep_w = try media.prepareRgbImage(a, &c, .{ .pixels = rgb_w, .width = 28, .height = 28 }, 1, 64);
    defer a.free(prep_w.pixels);
    try std.testing.expectEqual(@as(u32, 2), prep_w.gh);
    try std.testing.expectEqual(@as(u32, 2), prep_w.gw);

    const w_one = try a.alloc(u16, K);
    defer a.free(w_one);
    @memset(w_one, 0);
    w_one[0] = vplan.bf16Bits(0.625);
    const pos_zero = try a.alloc(u16, @as(usize, c.pos_emb_height) * c.pos_emb_width);
    defer a.free(pos_zero);
    @memset(pos_zero, 0);

    var cuda_w: [4]u16 = undefined;
    var hip_w: [4]u16 = undefined;
    cudaStemRef(&c, prep_w.pixels, w_one, pos_zero, prep_w.gh, prep_w.gw, 1, &cuda_w);
    try hipStemModel(a, &c, prep_w.pixels, w_one, pos_zero, prep_w.gh, prep_w.gw, 1, &hip_w);
    try std.testing.expectEqual(vplan.bf16Bits(-0.61328125), cuda_w[0]);
    try std.testing.expectEqualSlices(u16, &cuda_w, &hip_w);
    // Negative control: pre-casting FP32 pixel to BF16 reproduces the old -0.6171875 divergence.
    const cast_first = vplan.bf16Bits(bf16ToF32(vplan.bf16Bits(prep_w.pixels[0])) * 0.625);
    try std.testing.expectEqual(vplan.bf16Bits(-0.6171875), cast_first);
    try std.testing.expect(cast_first != hip_w[0]);

    // 2. Non-uniform rectangular 28x56 RGB image (gh=2, gw=4), non-zero pos table, both use_ij_pos_encoding modes.
    const rgb_rect = try a.alloc(u8, 28 * 56 * 3);
    defer a.free(rgb_rect);
    for (rgb_rect, 0..) |*px, i| px.* = @intCast((i * 37 + 2) % 256);
    const prep_r = try media.prepareRgbImage(a, &c, .{ .pixels = rgb_rect, .width = 56, .height = 28 }, 2, 64);
    defer a.free(prep_r.pixels);
    try std.testing.expectEqual(@as(u32, 2), prep_r.gh);
    try std.testing.expectEqual(@as(u32, 4), prep_r.gw);

    const D_small: usize = 8;
    const w_small = try a.alloc(u16, D_small * K);
    defer a.free(w_small);
    for (w_small, 0..) |*v, i| v.* = vplan.bf16Bits((@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9))) * 0.015625);
    const pos_small = try a.alloc(u16, @as(usize, c.pos_emb_height) * c.pos_emb_width * D_small);
    defer a.free(pos_small);
    for (pos_small, 0..) |*v, i| v.* = vplan.bf16Bits((@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14))) * 0.0625);

    const cuda_r = try a.alloc(u16, 8 * D_small);
    defer a.free(cuda_r);
    const hip_r = try a.alloc(u16, 8 * D_small);
    defer a.free(hip_r);
    for ([_]bool{ true, false }) |use_ij| {
        var cfg = c;
        cfg.use_ij_pos_encoding = use_ij;
        cudaStemRef(&cfg, prep_r.pixels, w_small, pos_small, prep_r.gh, prep_r.gw, D_small, cuda_r);
        try hipStemModel(a, &cfg, prep_r.pixels, w_small, pos_small, prep_r.gh, prep_r.gw, D_small, hip_r);
        try std.testing.expectEqualSlices(u16, cuda_r, hip_r);
    }
}

test {
    _ = &Offer.prepare;
    _ = &spliceRows;
    _ = wts;
    _ = @import("hip_vision_kernels.zig");
    _ = @import("hip_vision_parity_test.zig");
    _ = vplan;
    _ = splice;
}
