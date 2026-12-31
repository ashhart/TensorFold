//! The DFlash2 drafter's weights on HIP: BF16 projections as MLX affine-4 g64, a ModelOpt checkpoint's as stored.
const std = @import("std");
const builtin = @import("builtin");
const hip = @import("hip");
const core = @import("core");
const config = @import("config.zig");

const quant = core.quant;
const Projection = hip.quant.Projection;
/// The drafter's safetensors as `load` reads them.
pub const Checkpoint = core.Checkpoint;
/// Whether this platform supports POSIX lazy per-tensor safetensors maps (false on Windows).
pub const lazy_maps_supported = builtin.os.tag != .windows;

/// Opens a drafter checkpoint using lazy maps where supported, keeping eager `openModel` on Windows.
pub fn openCheckpoint(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Checkpoint {
    return openCheckpointFor(gpa, io, dir, lazy_maps_supported);
}

/// Opens a drafter checkpoint lazily when `lazy` and supported on this OS, else eager `Checkpoint.openModel`.
pub fn openCheckpointFor(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, lazy: bool) !Checkpoint {
    if (comptime lazy_maps_supported) {
        if (lazy) return Checkpoint.openModelLazy(gpa, io, dir);
    }
    return Checkpoint.openModel(gpa, io, dir);
}

pub const Layer = struct {
    input_norm: u64, // fp32 rows of the norms, as the target's
    post_norm: u64,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    q_norm: u64,
    k_norm: u64,
    gate: Projection,
    up: Projection,
    down: Projection,
    attn_conv: Projection, // kernel_projection: hidden -> 4 * groups dynamic coefficients
    attn_base: u64, // base_kernel (2 branches, 2 lags, hidden) fp32
    mlp_conv: Projection,
    mlp_base: u64,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    fc: Projection = undefined, // the taps' concatenation -> hidden
    hidden_norm: u64 = 0,
    final_norm: u64 = 0,
    selector: Projection = undefined, // hidden_projection: hidden -> rank
    predecessor: []u16 = &.{}, // codebooks (vocab, rank) bf16, on the host
    successor: []u16 = &.{},
    predecessor_dev: u64 = 0, // optional device copies of the bf16 codebooks for in-graph greedy selection
    successor_dev: u64 = 0,
    layers: []Layer = &.{},

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.predecessor);
        w.gpa.free(w.successor);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    /// Device bytes of every uploaded tensor.
    pub fn deviceBytes(w: *const Weights) usize {
        var n: usize = 0;
        for (w.buffers.items) |b| n += b.len;
        return n;
    }
};

/// The drafter's widths the loader needs.
pub const Shape = struct {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    vocab: usize,
    q_width: usize,
    kv_width: usize,
    head_dim: usize,
    dynamic: usize,
    rank: usize,
    taps: usize,

    pub fn of(c: config.Config) Shape {
        return .{
            .hidden = c.hidden,
            .intermediate = c.intermediate,
            .layers = c.layers,
            .vocab = c.vocab,
            .q_width = c.qWidth(),
            .kv_width = c.kvWidth(),
            .head_dim = c.head_dim,
            .dynamic = c.dynamic(),
            .rank = c.rank,
            .taps = c.n_taps,
        };
    }
};

/// Use `.bf16` handles for unquantized ModelOpt weights on blas targets or 64-aligned gfx12 BF16 (`bf16Gemm`).
pub fn useBf16Handle(has_blas: bool, is_bf16: bool, wmma12: bool, s: Shape) bool {
    if (has_blas) return true;
    return is_bf16 and wmma12 and s.hidden > 0 and s.q_width > 0 and s.intermediate > 0 and
        s.hidden % 64 == 0 and s.q_width % 64 == 0 and s.intermediate % 64 == 0;
}

fn bf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn toBf16(x: f32) u16 {
    // round to nearest even, as the device does
    const u: u32 = @bitCast(x);
    const rounding: u32 = 0x7fff + ((u >> 16) & 1);
    return @intCast((u +% rounding) >> 16);
}

/// One (n, k) projection in MLX's affine layout: words (n, k / 8) low nibble first, tables (n, k / 64) bf16.
pub const Quantized = struct {
    words: []u32,
    scales: []u16,
    biases: []u16,
    n: usize,
    k: usize,

    pub fn deinit(q: *Quantized, gpa: std.mem.Allocator) void {
        gpa.free(q.words);
        gpa.free(q.scales);
        gpa.free(q.biases);
        q.* = undefined;
    }

    /// The tensors as an MLX checkpoint stores them, which the HIP MLX format uploads as they are.
    pub fn host(q: *const Quantized) quant.mlx.Host {
        const g = q.k / 64;
        const sb = std.mem.sliceAsBytes;
        return .{
            .words = .{ .dtype = .i32, .rank = 2, .shape = .{ q.n, q.k / 8, 1, 1, 1 }, .bytes = sb(q.words) },
            .scales = .{ .dtype = .bf16, .rank = 2, .shape = .{ q.n, g, 1, 1, 1 }, .bytes = sb(q.scales) },
            .biases = .{ .dtype = .bf16, .rank = 2, .shape = .{ q.n, g, 1, 1, 1 }, .bytes = sb(q.biases) },
            .bits = 4,
            .group = 64,
        };
    }
};

/// MLX affine-4, group 64: scale bf16((max - min) / 15), bias bf16(min), nibbles round((w - bias) / scale), low first.
pub fn quantize(gpa: std.mem.Allocator, w: []align(1) const u16, n: usize, k: usize) !Quantized {
    if (n == 0 or k == 0 or k % 64 != 0 or w.len != n * k) return error.BadDraftShape;
    const groups = k / 64;
    const words = try gpa.alloc(u32, n * k / 8);
    errdefer gpa.free(words);
    const scales = try gpa.alloc(u16, n * groups);
    errdefer gpa.free(scales);
    const biases = try gpa.alloc(u16, n * groups);
    errdefer gpa.free(biases);
    for (0..n) |r| {
        for (0..groups) |g| {
            const row = w[r * k + g * 64 ..][0..64];
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            for (row) |h| {
                const x = bf16(h);
                if (!std.math.isFinite(x)) return error.BadDraftWeights;
                lo = @min(lo, x);
                hi = @max(hi, x);
            }
            const scale = toBf16((hi - lo) / 15.0);
            const bias = toBf16(lo);
            scales[r * groups + g] = scale;
            biases[r * groups + g] = bias;
            const s = bf16(scale);
            const b = bf16(bias);
            const inv = if (s == 0) 0.0 else 1.0 / s;
            for (0..8) |j| {
                var word: u32 = 0;
                for (0..8) |i| {
                    const q = std.math.clamp(@round((bf16(row[j * 8 + i]) - b) * inv), 0.0, 15.0);
                    word |= @as(u32, @intFromFloat(q)) << @intCast(4 * i);
                }
                words[(r * k + g * 64) / 8 + j] = word;
            }
        }
    }
    return .{ .words = words, .scales = scales, .biases = biases, .n = n, .k = k };
}

/// Repacks 4-bit g64 words/scales/biases in-place into gfx12 WMMA 16-col tile order (`scale.kind == 3`).
pub fn packW12InPlace(gpa: std.mem.Allocator, q: *Quantized) !void {
    const groups = q.k / 64;
    const nt_n = q.n / 16;
    const pw = try gpa.alloc(u32, q.words.len);
    errdefer gpa.free(pw);
    const ps = try gpa.alloc(u16, q.scales.len);
    errdefer gpa.free(ps);
    const pb = try gpa.alloc(u16, q.biases.len);
    errdefer gpa.free(pb);
    for (0..nt_n) |nt| {
        for (0..groups) |g| {
            for (0..2) |rh| {
                for (0..16) |cl| {
                    const lane = rh * 16 + cl;
                    const src = (nt * 16 + cl) * (q.k / 8) + g * 8 + rh * 4;
                    const dst = ((nt * groups + g) * 32 + lane) * 4;
                    @memcpy(pw[dst..][0..4], q.words[src..][0..4]);
                }
            }
            for (0..16) |cl| {
                const src = (nt * 16 + cl) * groups + g;
                const dst = (nt * groups + g) * 16 + cl;
                ps[dst] = q.scales[src];
                pb[dst] = q.biases[src];
            }
        }
    }
    gpa.free(q.words);
    gpa.free(q.scales);
    gpa.free(q.biases);
    q.words = pw;
    q.scales = ps;
    q.biases = pb;
}

/// Whether `lib`, `act`, `c`, and frame/absorb row bounds admit opt-in `packed_w12` MLX drafter weights.
pub fn packW12Eligible(lib: *const hip.Launcher, act: hip.ops.Kind, c: config.Config, streams: usize, absorb_limit: usize) bool {
    return lib.draft_wmma and lib.fuse and lib.affine.wmma12 != null and act == .bf16 and
        c.hidden >= 512 and c.qWidth() >= 512 and c.intermediate >= 512 and
        streams * c.block <= 64 and absorb_limit <= 64;
}

/// How a checkpoint keeps its projections: BF16 the loader quantizes, or ModelOpt's as it wrote them.
pub const Stored = enum { bf16, modelopt };

/// A ModelOpt checkpoint quantizes fc, which every DFlash2 drafter has: its group scales name the format.
pub fn stored(ck: *const core.Checkpoint) Stored {
    return if (ck.has("fc.weight_scale")) .modelopt else .bf16;
}

/// The load-time repack of NVFP4 projections into gfx12 WMMA records (hip.nvfp4_wmma).
pub const Packer = struct {
    kernels: *const hip.nvfp4_wmma.Kernels,
    stream: hip.Stream,

    /// A packer when `lib` carries the WMMA bodies (gfx12), else null.
    pub fn of(lib: *const hip.Launcher, stream: hip.Stream) ?Packer {
        return if (lib.nvfp4_wmma.wmma12) .{ .kernels = &lib.nvfp4_wmma, .stream = stream } else null;
    }

    /// Codes (n, k / 2) and E4M3 scales (n, k / 16) on the host into WMMA records appended to `up`'s buffers.
    pub fn records(p: Packer, up: *const hip.Upload, codes: []const u8, scales: []const u8, n: usize, k: usize) !u64 {
        try up.buffers.ensureUnusedCapacity(up.gpa, 1);
        var cb = try hip.DeviceBuffer.fromHost(up.r, codes);
        defer cb.free();
        var sb = try hip.DeviceBuffer.fromHost(up.r, scales);
        defer sb.free();
        var rb = try hip.DeviceBuffer.alloc(up.r, hip.nvfp4_wmma.packBytes(n, k));
        errdefer rb.free();
        try p.kernels.pack(up.r, cb.base(), sb.base(), rb.base(), n, k, p.stream.handle);
        try p.stream.synchronize();
        up.buffers.appendAssumeCapacity(rb);
        return rb.base();
    }

    /// Packs codes & scales already staged on device at `dev_codes`/`dev_scales` into WMMA records on `p.stream`.
    fn recordsFromDev(p: Packer, up: *const hip.Upload, dev_codes: u64, dev_scales: u64, n: usize, k: usize) !u64 {
        try up.buffers.ensureUnusedCapacity(up.gpa, 1);
        var rb = try hip.DeviceBuffer.alloc(up.r, hip.nvfp4_wmma.packBytes(n, k));
        errdefer rb.free();
        try p.kernels.pack(up.r, dev_codes, dev_scales, rb.base(), n, k, p.stream.handle);
        up.buffers.appendAssumeCapacity(rb);
        return rb.base();
    }
};

const Stage = struct {
    host: hip.HostBuffer,
    dev: hip.DeviceBuffer,
    done: hip.Event,
    busy: bool = false,
    stream: hip.Stream,

    fn init(r: *const hip.Runtime, stream: hip.Stream, cap: usize) !Stage {
        var h = try hip.HostBuffer.alloc(r, cap);
        errdefer h.free();
        var d = try hip.DeviceBuffer.alloc(r, cap);
        errdefer d.free();
        var ev = try hip.Event.init(r, false);
        errdefer ev.deinit();
        return .{ .host = h, .dev = d, .done = ev, .stream = stream };
    }

    fn deinit(st: *Stage) void {
        st.stream.synchronize() catch {};
        st.done.deinit();
        st.dev.free();
        st.host.free();
    }

    fn wait(st: *Stage) !void {
        if (st.busy) {
            try st.done.synchronize();
            st.busy = false;
        }
    }

    fn copyToNew(st: *Stage, up: *const hip.Upload, raw: []const u8) !u64 {
        try st.wait();
        try up.buffers.ensureUnusedCapacity(up.gpa, 1);
        @memcpy(st.host.bytes[0..raw.len], raw);
        var db = try hip.DeviceBuffer.alloc(up.r, raw.len);
        errdefer {
            st.stream.synchronize() catch {};
            db.free();
        }
        try hip.runtime.check(up.r.api.hipMemcpyHtoDAsync(db.ptr, st.host.bytes.ptr, raw.len, st.stream.handle));
        try st.done.record(st.stream);
        st.busy = true;
        up.buffers.appendAssumeCapacity(db);
        return db.base();
    }
};

const Loader = struct {
    gpa: std.mem.Allocator,
    up: hip.Upload,
    ck: *core.Checkpoint,
    stored: Stored,
    packer: ?Packer = null,
    stage: ?*Stage = null,
    /// BF16 matrices go to rocBLAS / BF16 direct path rather than the dot2 dense tile.
    blas: bool = false,
    /// Repack BF16-quantized MLX affine-4 g64 matrices into gfx12 WMMA 16-col tile order.
    pack_w12: bool = false,

    /// An (n, k) projection: quantized to MLX affine-4 from BF16, or a ModelOpt checkpoint's own NVFP4 or BF16.
    fn linear(l: *const Loader, name: []const u8, n: usize, k: usize) !Projection {
        if (l.stored == .modelopt) return l.kept(name, n, k);
        const sp = try l.ck.expectSpan(name, .bf16, &.{ n, k });
        const raw = try l.gpa.alloc(u8, sp.len);
        defer l.gpa.free(raw);
        try l.ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = raw }}, 8);
        var q = try quantize(l.gpa, std.mem.bytesAsSlice(u16, raw), n, k);
        defer q.deinit(l.gpa);
        const do_pack = l.pack_w12 and n % 16 == 0 and k % 64 == 0 and k >= 512;
        if (do_pack) try packW12InPlace(l.gpa, &q);
        var view = try hip.quant.view(try hip.quant.upload(l.up.uploader(), .{ .mlx = q.host() }), false);
        if (do_pack) view.handle.?.mlx.packed_w12 = true;
        return view;
    }

    /// A ModelOpt projection as stored: NVFP4 where `name`'s group scales sit beside it, else its BF16 rows.
    fn kept(l: *const Loader, name: []const u8, n: usize, k: usize) !Projection {
        const suffix = ".weight";
        if (!std.mem.endsWith(u8, name, suffix)) return error.BadDraftWeights;
        const key = name[0 .. name.len - suffix.len];
        var buf: [96]u8 = undefined;
        if (!l.ck.has(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{key}))) {
            const sp = try l.ck.expectSpan(name, .bf16, &.{ n, k });
            if (l.stage) |st| if (sp.len <= st.host.bytes.len) {
                try st.wait();
                try l.up.buffers.ensureUnusedCapacity(l.up.gpa, 1);
                try l.ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = st.host.bytes[0..sp.len] }}, 8);
                var db = try hip.DeviceBuffer.alloc(l.up.r, sp.len);
                errdefer {
                    st.stream.synchronize() catch {};
                    db.free();
                }
                try hip.runtime.check(l.up.r.api.hipMemcpyHtoDAsync(db.ptr, st.host.bytes.ptr, sp.len, st.stream.handle));
                try st.done.record(st.stream);
                st.busy = true;
                l.up.buffers.appendAssumeCapacity(db);
                return .{
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .handle = if (l.blas) .{ .bf16 = .{ .weight = db.base() } } else .{ .dense = .{ .weight = db.base(), .dtype = .bf16 } },
                };
            };
            const raw = try l.gpa.alloc(u8, sp.len);
            defer l.gpa.free(raw);
            try l.ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = raw }}, 8);
            const t: core.checkpoint.Tensor = .{ .dtype = sp.dtype, .rank = sp.rank, .shape = sp.shape, .bytes = raw };
            if (l.blas) return hip.quant.view(try hip.quant.upload(l.up.uploader(), .{ .bf16 = .{ .weight = t } }), false);
            return hip.quant.view(try hip.quant.upload(l.up.uploader(), .{ .dense = .{ .weight = t } }), false);
        }
        const codes_sp = try l.ck.expectSpan(name, .u8, &.{ n, k / 2 });
        const scales_sp = try l.ck.expectSpan(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{key}), .f8_e4m3, &.{ n, k / quant.nvfp4.group });
        const gname = try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{key});
        const gmeta = l.ck.meta(gname) orelse return error.MissingTensor;
        if (gmeta.dtype != .f32 or gmeta.len != 4) return error.UnexpectedTensor;
        const gsp = try l.ck.expectSpan(gname, .f32, gmeta.shape[0..gmeta.rank]);
        var graw: [4]u8 = undefined;
        if (l.packer) |p| if (hip.nvfp4_wmma.fits(n, k)) {
            const scales_off = std.mem.alignForward(usize, codes_sp.len, 256);
            const need = scales_off + scales_sp.len;
            if (l.stage) |st| if (need <= st.host.bytes.len) {
                try st.wait();
                try l.ck.readParallel(&.{
                    .{ .file_idx = codes_sp.file_idx, .offset = codes_sp.offset, .dest = st.host.bytes[0..codes_sp.len] },
                    .{ .file_idx = scales_sp.file_idx, .offset = scales_sp.offset, .dest = st.host.bytes[scales_off..][0..scales_sp.len] },
                    .{ .file_idx = gsp.file_idx, .offset = gsp.offset, .dest = &graw },
                }, 8);
                const wt: core.checkpoint.Tensor = .{ .dtype = codes_sp.dtype, .rank = codes_sp.rank, .shape = codes_sp.shape, .bytes = st.host.bytes[0..codes_sp.len] };
                const st_t: core.checkpoint.Tensor = .{ .dtype = scales_sp.dtype, .rank = scales_sp.rank, .shape = scales_sp.shape, .bytes = st.host.bytes[scales_off..][0..scales_sp.len] };
                const gt: core.checkpoint.Tensor = .{ .dtype = gsp.dtype, .rank = gsp.rank, .shape = gsp.shape, .bytes = &graw };
                if (quant.nvfp4.unfit(wt, st_t, gt) != null) return error.UnexpectedTensor;
                const global: f32 = @bitCast(std.mem.readInt(u32, &graw, .little));
                try hip.runtime.check(l.up.r.api.hipMemcpyHtoDAsync(st.dev.ptr, st.host.bytes.ptr, need, st.stream.handle));
                const recs = try p.recordsFromDev(&l.up, st.dev.base(), st.dev.base() + scales_off, n, k);
                try st.done.record(st.stream);
                st.busy = true;
                return .{ .n = @intCast(n), .k = @intCast(k), .nvfp4 = .{ .codes = 0, .scale = 0, .tables = .bf16, .global = global, .records = recs } };
            };
            const codes_buf = try l.gpa.alloc(u8, codes_sp.len);
            defer l.gpa.free(codes_buf);
            const scales_buf = try l.gpa.alloc(u8, scales_sp.len);
            defer l.gpa.free(scales_buf);
            try l.ck.readParallel(&.{
                .{ .file_idx = codes_sp.file_idx, .offset = codes_sp.offset, .dest = codes_buf },
                .{ .file_idx = scales_sp.file_idx, .offset = scales_sp.offset, .dest = scales_buf },
                .{ .file_idx = gsp.file_idx, .offset = gsp.offset, .dest = &graw },
            }, 8);
            const wt: core.checkpoint.Tensor = .{ .dtype = codes_sp.dtype, .rank = codes_sp.rank, .shape = codes_sp.shape, .bytes = codes_buf };
            const st_t: core.checkpoint.Tensor = .{ .dtype = scales_sp.dtype, .rank = scales_sp.rank, .shape = scales_sp.shape, .bytes = scales_buf };
            const gt: core.checkpoint.Tensor = .{ .dtype = gsp.dtype, .rank = gsp.rank, .shape = gsp.shape, .bytes = &graw };
            if (quant.nvfp4.unfit(wt, st_t, gt) != null) return error.UnexpectedTensor;
            const global: f32 = @bitCast(std.mem.readInt(u32, &graw, .little));
            const recs = try p.records(&l.up, codes_buf, scales_buf, n, k);
            return .{ .n = @intCast(n), .k = @intCast(k), .nvfp4 = .{ .codes = 0, .scale = 0, .tables = .bf16, .global = global, .records = recs } };
        };
        const codes_raw = try l.gpa.alloc(u8, codes_sp.len);
        defer l.gpa.free(codes_raw);
        const scales_raw = try l.gpa.alloc(u8, scales_sp.len);
        defer l.gpa.free(scales_raw);
        try l.ck.readParallel(&.{
            .{ .file_idx = codes_sp.file_idx, .offset = codes_sp.offset, .dest = codes_raw },
            .{ .file_idx = scales_sp.file_idx, .offset = scales_sp.offset, .dest = scales_raw },
            .{ .file_idx = gsp.file_idx, .offset = gsp.offset, .dest = &graw },
        }, 8);
        const wt: core.checkpoint.Tensor = .{ .dtype = codes_sp.dtype, .rank = codes_sp.rank, .shape = codes_sp.shape, .bytes = codes_raw };
        const st: core.checkpoint.Tensor = .{ .dtype = scales_sp.dtype, .rank = scales_sp.rank, .shape = scales_sp.shape, .bytes = scales_raw };
        const gt: core.checkpoint.Tensor = .{ .dtype = gsp.dtype, .rank = gsp.rank, .shape = gsp.shape, .bytes = &graw };
        if (quant.nvfp4.unfit(wt, st, gt) != null) return error.UnexpectedTensor;
        const wide_scales = try l.gpa.alloc(u16, scales_raw.len);
        defer l.gpa.free(wide_scales);
        for (wide_scales, scales_raw) |*o, b| {
            const val: f32 = @floatCast(quant.fp8.e4m3(b));
            o.* = @truncate(@as(u32, @bitCast(val)) >> 16);
        }
        const one = [_]f32{@bitCast(std.mem.readInt(u32, &graw, .little))};
        const h: quant.nvfp4.Host = .{
            .weight = wt,
            .scale = .{ .dtype = .bf16, .rank = scales_sp.rank, .shape = scales_sp.shape, .bytes = std.mem.sliceAsBytes(wide_scales) },
            .global = &one,
        };
        const v = try quant.nvfp4.view(try quant.nvfp4.upload(l.up.uploader(), h), false);
        return .{ .n = v.n, .k = v.k, .nvfp4 = v.matrix };
    }

    /// A bf16 vector widened to fp32 on the device, as the target keeps its norms.
    fn vector(l: *const Loader, name: []const u8, shape: []const usize) !u64 {
        const sp = try l.ck.expectSpan(name, .bf16, shape);
        const raw = try l.gpa.alloc(u8, sp.len);
        defer l.gpa.free(raw);
        try l.ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = raw }}, 1);
        const t: core.checkpoint.Tensor = .{ .dtype = sp.dtype, .rank = sp.rank, .shape = sp.shape, .bytes = raw };
        const wide = try quant.convert.float32(l.gpa, t);
        defer l.gpa.free(wide.bytes);
        if (l.stage) |st| if (wide.bytes.len <= st.host.bytes.len) return st.copyToNew(&l.up, wide.bytes);
        return (try l.up.uploader().tensor(wide)).ptr;
    }
};

/// The drafter checkpoint in `dir` (model.safetensors) on the device `d`, shaped as `s`.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const hip.Runtime, dir: []const u8, s: Shape, packer: ?Packer, blas: bool) !Weights {
    return loadWith(gpa, io, d, dir, s, packer, blas, false);
}

/// Loads the drafter checkpoint, optionally repacking 4-bit g64 MLX matrices for gfx12 WMMA (`pack_w12`).
pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, d: *const hip.Runtime, dir: []const u8, s: Shape, packer: ?Packer, blas: bool, pack_w12: bool) !Weights {
    var ck = try openCheckpoint(gpa, io, dir);
    defer ck.close();
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    const is_modelopt = stored(&ck) == .modelopt;
    const cb_bytes = s.vocab * s.rank * 2;
    var stage: ?Stage = null;
    if (is_modelopt) if (packer) |p| {
        const fc_need = std.mem.alignForward(usize, s.hidden * (s.taps * s.hidden / 2), 256) + s.hidden * (s.taps * s.hidden / quant.nvfp4.group);
        const mlp_need = std.mem.alignForward(usize, s.intermediate * (s.hidden / 2), 256) + s.intermediate * (s.hidden / quant.nvfp4.group);
        const cb_cap = if (cb_bytes * 2 <= 512 * 1024 * 1024) cb_bytes else 0;
        const cap = @max(@max(fc_need, mlp_need), @max(cb_cap, s.dynamic * s.hidden * 2));
        stage = Stage.init(d, p.stream, cap) catch null;
    };
    defer if (stage) |*st| st.deinit();
    const up = if (stage != null) hip.Upload.initWithStage(d, &w.buffers, gpa, 0) else hip.Upload.init(d, &w.buffers, gpa);
    var l: Loader = .{ .gpa = gpa, .up = up, .ck = &ck, .stored = stored(&ck), .packer = packer, .stage = if (stage) |*st| st else null, .blas = blas, .pack_w12 = pack_w12 };
    defer l.up.deinit();
    w.fc = try l.linear("fc.weight", s.hidden, s.taps * s.hidden);
    w.hidden_norm = try l.vector("hidden_norm.weight", &.{s.hidden});
    w.final_norm = try l.vector("norm.weight", &.{s.hidden});
    w.selector = try l.linear("candidate_selector.hidden_projection.weight", s.rank, s.hidden);
    // Read both codebooks in parallel in one multi-threaded batch.
    {
        const pred_sp = try ck.expectSpan("candidate_selector.predecessor_codebook", .bf16, &.{ s.vocab, s.rank });
        const succ_sp = try ck.expectSpan("candidate_selector.successor_codebook", .bf16, &.{ s.vocab, s.rank });
        w.predecessor = try gpa.alloc(u16, pred_sp.len / 2);
        w.successor = try gpa.alloc(u16, succ_sp.len / 2);
        try ck.readParallel(&.{
            .{ .file_idx = pred_sp.file_idx, .offset = pred_sp.offset, .dest = std.mem.sliceAsBytes(w.predecessor) },
            .{ .file_idx = succ_sp.file_idx, .offset = succ_sp.offset, .dest = std.mem.sliceAsBytes(w.successor) },
        }, 8);
    }
    if (cb_bytes > 0 and cb_bytes * 2 <= 512 * 1024 * 1024) {
        if (stage) |*st| if (cb_bytes <= st.host.bytes.len) {
            w.predecessor_dev = try st.copyToNew(&l.up, std.mem.sliceAsBytes(w.predecessor));
            w.successor_dev = try st.copyToNew(&l.up, std.mem.sliceAsBytes(w.successor));
        } else {
            w.predecessor_dev = try l.up.bytes(std.mem.sliceAsBytes(w.predecessor));
            w.successor_dev = try l.up.bytes(std.mem.sliceAsBytes(w.successor));
        } else {
            w.predecessor_dev = try l.up.bytes(std.mem.sliceAsBytes(w.predecessor));
            w.successor_dev = try l.up.bytes(std.mem.sliceAsBytes(w.successor));
        }
    }
    w.layers = try gpa.alloc(Layer, s.layers);
    for (w.layers, 0..) |*layer, i| {
        var buf: [96]u8 = undefined;
        const Name = struct {
            buf: *[96]u8,
            i: usize,
            fn of(self: @This(), suffix: []const u8) ![]const u8 {
                return std.fmt.bufPrint(self.buf, "layers.{d}.{s}", .{ self.i, suffix });
            }
        };
        const nm: Name = .{ .buf = &buf, .i = i };
        layer.* = .{
            .input_norm = try l.vector(try nm.of("input_layernorm.weight"), &.{s.hidden}),
            .post_norm = try l.vector(try nm.of("post_attention_layernorm.weight"), &.{s.hidden}),
            .q = try l.linear(try nm.of("self_attn.q_proj.weight"), s.q_width, s.hidden),
            .k = try l.linear(try nm.of("self_attn.k_proj.weight"), s.kv_width, s.hidden),
            .v = try l.linear(try nm.of("self_attn.v_proj.weight"), s.kv_width, s.hidden),
            .o = try l.linear(try nm.of("self_attn.o_proj.weight"), s.hidden, s.q_width),
            .q_norm = try l.vector(try nm.of("self_attn.q_norm.weight"), &.{s.head_dim}),
            .k_norm = try l.vector(try nm.of("self_attn.k_norm.weight"), &.{s.head_dim}),
            .gate = try l.linear(try nm.of("mlp.gate_proj.weight"), s.intermediate, s.hidden),
            .up = try l.linear(try nm.of("mlp.up_proj.weight"), s.intermediate, s.hidden),
            .down = try l.linear(try nm.of("mlp.down_proj.weight"), s.hidden, s.intermediate),
            .attn_conv = try l.linear(try nm.of("attention_conv.kernel_projection.weight"), s.dynamic, s.hidden),
            .attn_base = try l.vector(try nm.of("attention_conv.base_kernel"), &.{ 2, 2, s.hidden }),
            .mlp_conv = try l.linear(try nm.of("mlp_conv.kernel_projection.weight"), s.dynamic, s.hidden),
            .mlp_base = try l.vector(try nm.of("mlp_conv.base_kernel"), &.{ 2, 2, s.hidden }),
        };
    }
    if (stage) |st| try st.stream.synchronize();
    return w;
}
