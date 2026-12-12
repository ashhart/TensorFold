//! Projection loading preserves dense BF16 bits and MXFP8 codes/scales; affine layouts keep their existing packer.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const projection = @import("cuda_projection.zig");
const Cut = @import("cuda_modelopt_experts.zig").Cut;

pub const Micro = struct {
    n: usize,
    k: usize,
    codes: []u8,
    scales: []u8,

    pub fn deinit(self: *Micro, a: std.mem.Allocator) void {
        a.free(self.codes);
        a.free(self.scales);
        self.* = undefined;
    }
};

/// Own each plane before the store advances to a possibly different mapped shard.
pub fn readMicro(a: std.mem.Allocator, store: anytype, prefix: []const u8) !Micro {
    var buf: [512]u8 = undefined;
    const w = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    if (w.dtype != .f8_e4m3 or w.rank != 2 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = w.dim(0);
    const k = w.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (w.bytes.len != count) return error.UnexpectedTensor;
    const codes = try a.dupe(u8, w.bytes);
    errdefer a.free(codes);
    const s = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{prefix}));
    if (!s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32) return error.UnexpectedTensor;
    return .{ .n = n, .k = k, .codes = codes, .scales = try a.dupe(u8, s.bytes) };
}

/// Concatenate output rows of compatible projections without converting or recalibrating either plane.
pub fn readStitched(a: std.mem.Allocator, store: anytype, prefix: []const u8, names: []const []const u8) !Micro {
    if (names.len == 0 or names.len > 6) return error.UnexpectedTensor;
    var parts: [6]Micro = undefined;
    var held: usize = 0;
    defer for (parts[0..held]) |*part| part.deinit(a);
    var n: usize = 0;
    var k: usize = 0;
    var buf: [512]u8 = undefined;
    for (names) |name| {
        parts[held] = try readMicro(a, store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }));
        held += 1;
        const part = parts[held - 1];
        if (k != 0 and k != part.k) return error.UnexpectedTensor;
        k = part.k;
        n = try std.math.add(usize, n, part.n);
    }
    const count = try std.math.mul(usize, n, k);
    const codes = try a.alloc(u8, count);
    errdefer a.free(codes);
    const scales = try a.alloc(u8, count / 32);
    var row: usize = 0;
    for (parts[0..held]) |part| {
        @memcpy(codes[row * k ..][0..part.codes.len], part.codes);
        @memcpy(scales[row * (k / 32) ..][0..part.scales.len], part.scales);
        row += part.n;
    }
    return .{ .n = n, .k = k, .codes = codes, .scales = scales };
}

fn uploadMicro(a: std.mem.Allocator, d: *const cuda.Driver, value: Micro) !wt.Q4 {
    return projection.mxfp8(a, d, .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ value.n, value.k, 1, 1, 1 }, .bytes = value.codes }, .{ .dtype = .u8, .rank = 2, .shape = .{ value.n, value.k / 32, 1, 1, 1 }, .bytes = value.scales });
}

/// Repack stored EXL3 trellis `[K/16, N/16, 8*halves]` (i16) into coalesced 128-col strips `[N/128, K/16, 8, 8*halves]`.
pub fn repackToStrips(dst: []u8, src: []const u8, k: usize, n: usize, halves: usize) !void {
    if (k == 0 or n == 0 or k % 16 != 0 or n % 128 != 0 or halves == 0) return error.UnexpectedTensor;
    const kt = k / 16;
    const nt = n / 16;
    const nb = n / 128;
    const tile_bytes = halves * 16;
    const strip_bytes = 8 * tile_bytes;
    const need = try std.math.mul(usize, try std.math.mul(usize, kt, nt), tile_bytes);
    if (src.len != need or dst.len != need) return error.UnexpectedTensor;
    if (comptime @hasDecl(cuda.exl3, "repackToStrips")) {
        cuda.exl3.repackToStrips(dst, src, k, n, halves);
        return;
    }
    const src_row_bytes = nt * tile_bytes;
    for (0..nb) |b| {
        const dst_nb = b * kt * strip_bytes;
        const src_col = b * strip_bytes;
        for (0..kt) |tk| {
            @memcpy(
                dst[dst_nb + tk * strip_bytes ..][0..strip_bytes],
                src[tk * src_row_bytes + src_col ..][0..strip_bytes],
            );
        }
    }
}

pub fn expandSigns(words: []const u8, dest: []u8) !void {
    if (words.len % 2 != 0 or words.len != dest.len / 16 or dest.len % 32 != 0) return error.UnexpectedTensor;
    for (0..dest.len / 2) |i| {
        const word = std.mem.readInt(u16, words[(i / 16) * 2 ..][0..2], .little);
        const value: u16 = if (word & (@as(u16, 1) << @intCast(i % 16)) != 0) 0xbc00 else 0x3c00;
        std.mem.writeInt(u16, dest[i * 2 ..][0..2], value, .little);
    }
}

pub fn detectExl3Codebook(store: *wt.Store, prefix: []const u8) !cuda.exl3.Codebook {
    var buf: [512]u8 = undefined;
    const mul1_key = try std.fmt.bufPrint(&buf, "{s}.mul1", .{prefix});
    if (store.has(mul1_key)) {
        const m = try store.tensor(mul1_key);
        if (m.dtype != .i32 or m.numel() != 1 or m.bytes.len != 4 or
            std.mem.readInt(u32, m.bytes[0..4], .little) != core.exl3_load.markers[1].value)
            return error.UnsupportedQuantization;
        return .mul1;
    }
    const mcg_key = try std.fmt.bufPrint(&buf, "{s}.mcg", .{prefix});
    if (store.has(mcg_key)) {
        const m = try store.tensor(mcg_key);
        if (m.dtype != .i32 or m.numel() != 1 or m.bytes.len != 4 or
            std.mem.readInt(u32, m.bytes[0..4], .little) != core.exl3_load.markers[0].value)
            return error.UnsupportedQuantization;
        return .mcg;
    }
    return .inst3;
}

fn uploadExl3Scale(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, full_suffix: []const u8, packed_suffix: []const u8, elems: usize) !cuda.DeviceBuffer {
    var buf: [512]u8 = undefined;
    const full_key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, full_suffix });
    if (store.has(full_key)) {
        const t = try store.tensor(full_key);
        if (t.dtype != .f16 or t.numel() != elems or t.bytes.len != elems * 2) return error.UnexpectedTensor;
        return cuda.DeviceBuffer.fromHost(d, t.bytes);
    }
    const packed_key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, packed_suffix });
    const t = try store.tensor(packed_key);
    if (t.dtype != .i16 or t.numel() != elems / 16 or t.bytes.len != (elems / 16) * 2) return error.UnexpectedTensor;
    const expanded = try a.alloc(u8, elems * 2);
    defer a.free(expanded);
    try expandSigns(t.bytes, expanded);
    return cuda.DeviceBuffer.fromHost(d, expanded);
}

fn loadExl3Seg(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, expected_k: usize, expected_n: ?usize, col_offset: usize) !projection.Exl3Seg {
    var buf: [512]u8 = undefined;
    const codebook = try detectExl3Codebook(store, prefix);
    const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.trellis", .{prefix}));
    if (t.dtype != .i16 or t.rank != 3) return error.UnexpectedTensor;
    const kt = t.dim(0);
    const nt = t.dim(1);
    const last = t.dim(2);
    const k = kt * 16;
    const n = nt * 16;
    if (k != expected_k or (expected_n != null and n != expected_n.?)) return error.UnexpectedTensor;
    if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or last % 8 != 0) return error.UnexpectedTensor;
    const halves = last / 8;
    if (halves < 2 or halves > 16) return error.UnsupportedQuantization;
    if ((halves & 1) != 0 and (codebook != .mul1 or halves > 13)) return error.UnsupportedQuantization;
    if (t.bytes.len != kt * nt * halves * 16) return error.UnexpectedTensor;

    const repacked = try a.alloc(u8, t.bytes.len);
    defer a.free(repacked);
    try repackToStrips(repacked, t.bytes, k, n, halves);

    var seg = projection.Exl3Seg.empty(d);
    errdefer seg.free();
    seg.trellis_buf = try cuda.DeviceBuffer.fromHost(d, repacked);
    seg.suh_buf = try uploadExl3Scale(a, d, store, prefix, "suh", "su", k);
    seg.svh_buf = try uploadExl3Scale(a, d, store, prefix, "svh", "sv", n);
    const bias_key = try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix});
    if (store.has(bias_key)) {
        const bt = try store.tensor(bias_key);
        if (bt.dtype != .f16 or bt.numel() != n or bt.bytes.len != n * 2) return error.UnexpectedTensor;
        seg.bias_buf = try cuda.DeviceBuffer.fromHost(d, bt.bytes);
    }
    const st = cuda.exl3.strides(k, n, halves, true);
    seg.weight = .{
        .trellis = seg.trellis_buf.ptr,
        .suh = seg.suh_buf.ptr,
        .svh = seg.svh_buf.ptr,
        .bias = seg.bias_buf.ptr,
        .k = @intCast(k),
        .n = @intCast(n),
        .halves = @intCast(halves),
        .codebook = codebook,
        .stride_k = st.k,
        .stride_nb = st.nb,
    };
    seg.col_offset = col_offset;
    return seg;
}

pub fn loadExl3Single(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, n: usize, k: usize) !wt.Q4 {
    var ex = projection.Exl3Proj.empty(d);
    errdefer ex.free();
    ex.segs[0] = try loadExl3Seg(a, d, store, prefix, k, n, 0);
    ex.count = 1;
    var p = wt.Q4.empty(d);
    p.n = n;
    p.k = k;
    p.exl3 = ex;
    return p;
}

fn loadExl3Stitched(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, names: []const []const u8, n: usize, k: usize) !wt.Q4 {
    var ex = projection.Exl3Proj.empty(d);
    errdefer ex.free();
    var buf: [512]u8 = undefined;
    var col: usize = 0;
    var tail_start: ?usize = null;
    for (names, 0..) |name, idx| {
        const full = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name });
        var key_buf: [540]u8 = undefined;
        const trel_key = try std.fmt.bufPrint(&key_buf, "{s}.trellis", .{full});
        if (store.has(trel_key)) {
            if (tail_start != null or ex.count >= ex.segs.len) return error.UnexpectedTensor;
            const seg = try loadExl3Seg(a, d, store, full, k, null, col);
            ex.segs[ex.count] = seg;
            ex.count += 1;
            col += seg.weight.n;
        } else {
            if (tail_start == null) tail_start = idx;
        }
    }
    if (ex.count == 0) return error.UnexpectedTensor;
    if (tail_start) |ts| {
        if (col >= n) return error.UnexpectedTensor;
        const tail_n = n - col;
        const bytes = try a.alloc(u8, try std.math.mul(usize, try std.math.mul(usize, tail_n, k), 2));
        defer a.free(bytes);
        var at: usize = 0;
        for (names[ts..]) |name| {
            const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
            if ((t.dtype != .bf16 and t.dtype != .f16) or t.rank != 2 or t.dim(1) != k or t.bytes.len != t.dim(0) * k * 2 or t.bytes.len > bytes.len - at)
                return error.UnexpectedTensor;
            try wt.copyDenseToBf16(bytes[at..][0..t.bytes.len], t);
            at += t.bytes.len;
        }
        if (at != bytes.len) return error.UnexpectedTensor;
        var tail_p = try projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ tail_n, k, 1, 1, 1 }, .bytes = bytes });
        errdefer tail_p.free();
        ex.tail_w = tail_p.w;
        ex.tail_native = tail_p.native;
        ex.tail_col = col;
        ex.tail_n = tail_n;
        // tail_p.s and tail_p.b are empty for projection.dense; tail_w ownership moved to ex
        col += tail_n;
    }
    if (col != n) return error.UnexpectedTensor;
    var p = wt.Q4.empty(d);
    p.n = n;
    p.k = k;
    p.exl3 = ex;
    return p;
}

const has_thor_exl3_prefill = @hasDecl(cuda, "thor_exl3_prefill");
const Exl3DequantState = if (has_thor_exl3_prefill) struct {
    ctx: cuda.abi.Context = null,
    driver: ?*const cuda.Driver = null,
    probed: bool = false,
    pf: ?cuda.thor_exl3_prefill.Prefill = null,
    stream: ?cuda.Stream = null,
    scratch: ?cuda.DeviceBuffer = null,
} else struct {};

var exl3_dequant_mutex: std.atomic.Mutex = .unlocked;
var exl3_dequant_cache: Exl3DequantState = .{};
var exl3_dense_native_logged = std.atomic.Value(bool).init(false);

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    return std.mem.span(raw);
}

/// Pure env/capability gate for load-time EXL3 -> native dense materialization (default ON on Thor sm_110a).
/// Disables on non-Thor GPUs or when `TF_THOR_EXL3_DENSE_NATIVE` is `"0"`, `"off"`, `"false"`, or `"no"`.
pub fn exl3DenseNativeEnabledFor(cap: u32, raw_env: ?[]const u8) bool {
    if (cap != 110) return false;
    const v = raw_env orelse return true;
    const trimmed = std.mem.trim(u8, v, " \t\r\n");
    if (trimmed.len == 0) return true;
    for ([_][]const u8{ "0", "off", "false", "no" }) |off| {
        if (std.ascii.eqlIgnoreCase(trimmed, off)) return false;
    }
    return true;
}

/// Runtime gate for load-time EXL3 -> native dense materialization on Thor (`sm_110a`).
pub fn exl3DenseNativeEnabled(d: *const cuda.Driver) bool {
    const cap = d.currentCapability() catch 0;
    return exl3DenseNativeEnabledFor(cap, envSlice("TF_THOR_EXL3_DENSE_NATIVE"));
}

/// Never materialize `lm_head` through the dense projection path (`lm_head` stays EXL3 / Head1b).
pub fn isLmHeadPrefix(prefix: []const u8) bool {
    return std.mem.endsWith(u8, prefix, "lm_head");
}

/// Whether an EXL3-dequantized dense projection should be packed as OCP MXFP8 gs=32 (1.45 GiB, 517 TF thor_lane).
/// Defaults ON for EXL3 dense targets (`linear_attn`, `self_attn`, `mlp.shared_expert`, MTP fc) on Thor unless
/// explicitly opted out via `TF_THOR_DENSE_MXFP8=0` or `TF_THOR_EXL3_DENSE_NATIVE=bf16`.
pub fn exl3ShouldQuantizeMxfp8For(prefix: []const u8, native_env: ?[]const u8, dense_mx_env: ?[]const u8, mtp_mx_env: ?[]const u8) bool {
    if (isLmHeadPrefix(prefix)) return false;
    if (native_env) |nv| {
        if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, nv, " \t\r\n"), "bf16")) return false;
    }
    const dense_on = if (dense_mx_env) |dv| blk: {
        const s = std.mem.trim(u8, dv, " \t\r\n");
        for ([_][]const u8{ "0", "off", "false", "no" }) |off| {
            if (std.ascii.eqlIgnoreCase(s, off)) break :blk false;
        }
        break :blk true;
    } else true;
    if (!dense_on) return false;
    const mxfp8 = @import("cuda_bf16_mxfp8.zig");
    if (mxfp8.isDenseTarget(prefix)) return true;
    if (mxfp8.isMtpDenseTarget(prefix)) {
        if (mtp_mx_env) |mv| {
            if (std.mem.eql(u8, std.mem.trim(u8, mv, " \t\r\n"), "0")) return false;
        }
        return true;
    }
    return false;
}

fn exl3ShouldQuantizeMxfp8(prefix: []const u8) bool {
    return exl3ShouldQuantizeMxfp8For(
        prefix,
        envSlice("TF_THOR_EXL3_DENSE_NATIVE"),
        envSlice("TF_THOR_DENSE_MXFP8"),
        envSlice("TF_THOR_MTP_MXFP8"),
    );
}

fn logExl3DenseNativeOnce(mode: []const u8) void {
    if (!exl3_dense_native_logged.swap(true, .acq_rel)) {
        std.log.info(
            "flashnext(thor): load-time EXL3 -> native {s} dense materialization active (TF_THOR_EXL3_DENSE_NATIVE=0 keeps pure EXL3)",
            .{mode},
        );
    }
}

fn currentCudaContext(d: *const cuda.Driver) cuda.abi.Context {
    var cur: cuda.abi.Context = null;
    if (d.api.cuCtxGetCurrent(&cur) != cuda.abi.success) return null;
    return cur;
}

/// Release the cached load-time EXL3 -> BF16 GPU dequant module, stream, and scratch buffer.
/// Safe to call repeatedly; called at the end of `Engine.initRank` (and on rollback) so zero GPU state lingers.
pub fn releaseExl3DequantCache() void {
    if (comptime has_thor_exl3_prefill) {
        while (!exl3_dequant_mutex.tryLock()) std.atomic.spinLoopHint();
        defer exl3_dequant_mutex.unlock();
        releaseExl3DequantCacheLocked();
    }
}

fn releaseExl3DequantCacheLocked() void {
    if (comptime has_thor_exl3_prefill) {
        if (exl3_dequant_cache.stream) |*st| {
            st.synchronize() catch {};
        }
        if (exl3_dequant_cache.scratch) |*buf| buf.free();
        if (exl3_dequant_cache.stream) |*st| st.deinit();
        if (exl3_dequant_cache.pf) |*pf| pf.unload();
        exl3_dequant_cache = .{};
        exl3_dense_native_logged.store(false, .release);
    }
}

const Exl3DequantRunner = if (has_thor_exl3_prefill) struct {
    cached: bool,
    pf: cuda.thor_exl3_prefill.Prefill = undefined,
    stream: cuda.Stream = undefined,
    scratch: ?cuda.DeviceBuffer = null,

    fn acquire(d: *const cuda.Driver, allow_cache: bool) !?Exl3DequantRunner {
        if (allow_cache) {
            while (!exl3_dequant_mutex.tryLock()) std.atomic.spinLoopHint();
            defer exl3_dequant_mutex.unlock();
            const cur_ctx = currentCudaContext(d) orelse return null;
            if (exl3_dequant_cache.probed) {
                if (exl3_dequant_cache.ctx != cur_ctx or exl3_dequant_cache.driver != d) {
                    releaseExl3DequantCacheLocked();
                } else {
                    if (exl3_dequant_cache.pf == null) return null;
                    return .{ .cached = true };
                }
            }
            var pf = (try cuda.thor_exl3_prefill.Prefill.load(d)) orelse {
                exl3_dequant_cache = .{ .ctx = cur_ctx, .driver = d, .probed = true };
                return null;
            };
            errdefer pf.unload();
            const st = try cuda.Stream.init(d, true);
            exl3_dequant_cache = .{
                .ctx = cur_ctx,
                .driver = d,
                .probed = true,
                .pf = pf,
                .stream = st,
                .scratch = null,
            };
            return .{ .cached = true };
        }
        // One-shot path (e.g. MTP layer loaded after Engine.initRank already released the cache): zero lingering GPU state.
        var pf = (try cuda.thor_exl3_prefill.Prefill.load(d)) orelse return null;
        errdefer pf.unload();
        const st = try cuda.Stream.init(d, true);
        return .{ .cached = false, .pf = pf, .stream = st, .scratch = null };
    }

    fn deinit(self: *Exl3DequantRunner) void {
        if (self.cached) return;
        self.stream.synchronize() catch {};
        if (self.scratch) |*buf| buf.free();
        self.stream.deinit();
        self.pf.unload();
    }

    fn dequant(self: *Exl3DequantRunner, d: *const cuda.Driver, w: cuda.exl3.Weight, dst_host: []u8) !void {
        if (self.cached) {
            while (!exl3_dequant_mutex.tryLock()) std.atomic.spinLoopHint();
            defer exl3_dequant_mutex.unlock();
            const pf = if (exl3_dequant_cache.pf) |*p| p else return error.Invalid;
            const st = exl3_dequant_cache.stream orelse return error.Invalid;
            try runDequant(d, pf, st, &exl3_dequant_cache.scratch, w, dst_host);
            return;
        }
        try runDequant(d, &self.pf, self.stream, &self.scratch, w, dst_host);
    }

    fn runDequant(
        d: *const cuda.Driver,
        pf: *const cuda.thor_exl3_prefill.Prefill,
        st: cuda.Stream,
        scratch_slot: *?cuda.DeviceBuffer,
        w: cuda.exl3.Weight,
        dst_host: []u8,
    ) !void {
        const need = dst_host.len;
        if (scratch_slot.*) |*cur| {
            if (cur.len < need) {
                try st.synchronize();
                cur.free();
                scratch_slot.* = null;
            }
        }
        if (scratch_slot.* == null) {
            scratch_slot.* = try cuda.DeviceBuffer.alloc(d, need);
        }
        const dev = scratch_slot.*.?;
        errdefer cuda.completion.drain(d, st, "EXL3 dense dequant did not drain before rollback");
        try pf.dequantToBf16(st, w, dev.ptr);
        try st.synchronize();
        try dev.download(0, dst_host);
    }
} else struct {};

fn exl3SegDequantRows(store: *wt.Store, seg_prefix: []const u8, expected_k: usize, expected_n: ?usize) !?usize {
    if (comptime has_thor_exl3_prefill) {
        var buf: [540]u8 = undefined;
        if (store.has(try std.fmt.bufPrint(&buf, "{s}.bias", .{seg_prefix}))) return null;
        const codebook = try detectExl3Codebook(store, seg_prefix);
        if (codebook != .mul1) return null;
        const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.trellis", .{seg_prefix}));
        if (t.dtype != .i16 or t.rank != 3) return error.UnexpectedTensor;
        const k = t.dim(0) * 16;
        const n = t.dim(1) * 16;
        const last = t.dim(2);
        if (k != expected_k or (expected_n != null and n != expected_n.?)) return error.UnexpectedTensor;
        if (k == 0 or n == 0 or last % 8 != 0) return error.UnexpectedTensor;
        const halves = last / 8;
        if (k > std.math.maxInt(u32) or n > std.math.maxInt(u32) or halves > std.math.maxInt(u32)) return error.UnexpectedTensor;
        const probe: cuda.exl3.Weight = .{
            .trellis = 0,
            .suh = 0,
            .svh = 0,
            .bias = 0,
            .k = @intCast(k),
            .n = @intCast(n),
            .halves = @intCast(halves),
            .codebook = codebook,
            .stride_k = 0,
            .stride_nb = 0,
        };
        if (!cuda.thor_exl3_prefill.Prefill.supportsDequant(probe)) return null;
        return n;
    } else {
        _ = .{ store, seg_prefix, expected_k, expected_n };
        return null;
    }
}

fn uploadMaterializedExl3Dense(
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    prefix: []const u8,
    n: usize,
    k: usize,
    bf16_host: []const u8,
) !wt.Q4 {
    const tensor: core.safetensors.Tensor = .{
        .dtype = .bf16,
        .rank = 2,
        .shape = .{ n, k, 1, 1, 1 },
        .bytes = bf16_host,
    };
    const rht4 = @import("cuda_bf16_rht4.zig");
    const mxfp8 = @import("cuda_bf16_mxfp8.zig");
    if (rht4.simConfig()) |sc| {
        if (rht4.simMatchesDense(sc, prefix)) {
            logExl3DenseNativeOnce("RHT4-SIM BF16");
            return rht4.uploadSimBf16(a, d, tensor, sc);
        }
    }
    if (rht4.shouldQuantizeDense(prefix)) {
        logExl3DenseNativeOnce("RHT4/MXFP8");
        return rht4.uploadAsRht4(a, d, tensor, false);
    }
    if (exl3ShouldQuantizeMxfp8(prefix)) {
        logExl3DenseNativeOnce(if (rht4.denseEnabled()) "RHT4/MXFP8" else "OCP MXFP8");
        return mxfp8.uploadAsMxfp8(a, d, tensor, false);
    }
    logExl3DenseNativeOnce("BF16");
    return projection.dense(a, d, tensor);
}

fn loadExl3SingleAsNative(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, n: usize, k: usize) !?wt.Q4 {
    if (comptime has_thor_exl3_prefill) {
        if (!exl3DenseNativeEnabled(d) or isLmHeadPrefix(prefix)) return null;
        if ((try exl3SegDequantRows(store, prefix, k, n)) == null) return null;
        const allow_cache = std.mem.indexOf(u8, prefix, ".mtp.") == null;
        var runner = (try Exl3DequantRunner.acquire(d, allow_cache)) orelse return null;
        defer runner.deinit();

        const bf16_bytes = try std.math.mul(usize, try std.math.mul(usize, n, k), 2);
        const bf16_host = try a.alloc(u8, bf16_bytes);
        defer a.free(bf16_host);
        {
            var seg = try loadExl3Seg(a, d, store, prefix, k, n, 0);
            defer seg.free();
            if (seg.weight.bias != 0 or !cuda.thor_exl3_prefill.Prefill.supportsDequant(seg.weight)) return null;
            try runner.dequant(d, seg.weight, bf16_host);
        }
        return try uploadMaterializedExl3Dense(a, d, prefix, n, k, bf16_host);
    } else {
        _ = .{ a, d, store, prefix, n, k };
        return null;
    }
}

fn loadExl3StitchedAsNative(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, names: []const []const u8, n: usize, k: usize) !?wt.Q4 {
    if (comptime has_thor_exl3_prefill) {
        if (!exl3DenseNativeEnabled(d) or isLmHeadPrefix(prefix)) return null;
        if (k == 0 or (k % 128) != 0) return null;

        var full_buf: [512]u8 = undefined;
        var key_buf: [540]u8 = undefined;
        var total_rows: usize = 0;
        var exl3_count: usize = 0;
        for (names) |name| {
            const full = try std.fmt.bufPrint(&full_buf, "{s}{s}", .{ prefix, name });
            const trel_key = try std.fmt.bufPrint(&key_buf, "{s}.trellis", .{full});
            if (store.has(trel_key)) {
                const seg_n = (try exl3SegDequantRows(store, full, k, null)) orelse return null;
                total_rows = try std.math.add(usize, total_rows, seg_n);
                exl3_count += 1;
            } else {
                const wt_key = try std.fmt.bufPrint(&key_buf, "{s}.weight", .{full});
                if (!store.has(wt_key)) return null;
                const t = try store.tensor(wt_key);
                if ((t.dtype != .bf16 and t.dtype != .f16) or t.rank != 2 or t.dim(0) == 0 or t.dim(1) != k or t.bytes.len != try std.math.mul(usize, try std.math.mul(usize, t.dim(0), k), 2))
                    return null;
                total_rows = try std.math.add(usize, total_rows, t.dim(0));
            }
        }
        if (exl3_count == 0 or total_rows != n) return null;

        const allow_cache = std.mem.indexOf(u8, prefix, ".mtp.") == null;
        var runner = (try Exl3DequantRunner.acquire(d, allow_cache)) orelse return null;
        defer runner.deinit();

        const total_bytes = try std.math.mul(usize, try std.math.mul(usize, n, k), 2);
        const bf16_host = try a.alloc(u8, total_bytes);
        defer a.free(bf16_host);
        var at: usize = 0;
        for (names) |name| {
            const full = try std.fmt.bufPrint(&full_buf, "{s}{s}", .{ prefix, name });
            const trel_key = try std.fmt.bufPrint(&key_buf, "{s}.trellis", .{full});
            if (store.has(trel_key)) {
                var seg = try loadExl3Seg(a, d, store, full, k, null, 0);
                defer seg.free();
                if (seg.weight.bias != 0 or !cuda.thor_exl3_prefill.Prefill.supportsDequant(seg.weight)) return null;
                const seg_bytes = try std.math.mul(usize, try std.math.mul(usize, seg.weight.n, k), 2);
                if (seg_bytes > bf16_host.len - at) return error.UnexpectedTensor;
                try runner.dequant(d, seg.weight, bf16_host[at..][0..seg_bytes]);
                at += seg_bytes;
            } else {
                const t = try store.tensor(try std.fmt.bufPrint(&key_buf, "{s}.weight", .{full}));
                if ((t.dtype != .bf16 and t.dtype != .f16) or t.rank != 2 or t.dim(1) != k or t.bytes.len != t.dim(0) * k * 2 or t.bytes.len > bf16_host.len - at)
                    return error.UnexpectedTensor;
                try wt.copyDenseToBf16(bf16_host[at..][0..t.bytes.len], t);
                at += t.bytes.len;
            }
        }
        if (at != bf16_host.len) return error.UnexpectedTensor;
        return try uploadMaterializedExl3Dense(a, d, prefix, n, k, bf16_host);
    } else {
        _ = .{ a, d, store, prefix, names, n, k };
        return null;
    }
}

pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, n: usize, k: usize) !wt.Q4 {
    var buf: [512]u8 = undefined;
    if (store.has(try std.fmt.bufPrint(&buf, "{s}.trellis", .{prefix}))) {
        if (try loadExl3SingleAsNative(a, d, store, prefix, n, k)) |p| return p;
        return loadExl3Single(a, d, store, prefix, n, k);
    }
    const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    switch (t.dtype) {
        .bf16, .f16 => {
            if (t.rank != 2 or t.dim(0) != n or t.dim(1) != k or t.bytes.len != n * k * 2) return error.UnexpectedTensor;
            const conv: ?[]u8 = if (t.dtype == .f16) try wt.f16ToBf16Alloc(a, t.bytes) else null;
            defer if (conv) |c| a.free(c);
            const bt: core.safetensors.Tensor = if (conv) |c| .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = c } else t;
            const rht4 = @import("cuda_bf16_rht4.zig");
            if (rht4.simConfig()) |sc| if (rht4.simMatchesDense(sc, prefix)) return rht4.uploadSimBf16(a, d, bt, sc);
            if (rht4.shouldQuantizeDense(prefix)) return rht4.uploadAsRht4(a, d, bt, false);
            if (@import("cuda_bf16_mxfp8.zig").shouldQuantizeDense(prefix)) return @import("cuda_bf16_mxfp8.zig").uploadAsMxfp8(a, d, bt, false);
            return projection.dense(a, d, bt);
        },
        .f8_e4m3 => {
            var value = try readMicro(a, store, prefix);
            defer value.deinit(a);
            if (value.n != n or value.k != k) return error.UnexpectedTensor;
            return uploadMicro(a, d, value);
        },
        .u32 => {
            if (t.is(.u32, &.{ n, k / 4 })) return @import("cuda_tfq3.zig").loadMlx8Dense(a, d, store, prefix, n, k);
            if (!t.is(.u32, &.{ n, k / 8 })) return error.UnexpectedTensor;
            const planes = try wt.join3(a, store, &buf, prefix, "");
            defer a.free(planes.w);
            defer a.free(planes.s);
            defer a.free(planes.b);
            return wt.uploadQ4(a, d, planes.w, planes.s, planes.b, n, k / 8);
        },
        else => return error.UnsupportedQuantization,
    }
}

pub fn loadStitched(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, names: []const []const u8, n: usize, k: usize) !wt.Q4 {
    if (names.len == 0) return error.UnexpectedTensor;
    var buf: [512]u8 = undefined;
    if (store.has(try std.fmt.bufPrint(&buf, "{s}{s}.trellis", .{ prefix, names[0] }))) {
        if (try loadExl3StitchedAsNative(a, d, store, prefix, names, n, k)) |p| return p;
        return loadExl3Stitched(a, d, store, prefix, names, n, k);
    }
    const first = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, names[0] }));
    if (first.dtype == .f8_e4m3) {
        var value = try readStitched(a, store, prefix, names);
        defer value.deinit(a);
        if (value.n != n or value.k != k) return error.UnexpectedTensor;
        return uploadMicro(a, d, value);
    }
    if (first.dtype == .bf16 or first.dtype == .f16) {
        const bytes = try a.alloc(u8, try std.math.mul(usize, try std.math.mul(usize, n, k), 2));
        defer a.free(bytes);
        var at: usize = 0;
        for (names) |name| {
            const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
            if ((t.dtype != .bf16 and t.dtype != .f16) or t.rank != 2 or t.dim(1) != k or t.bytes.len != t.dim(0) * k * 2 or t.bytes.len > bytes.len - at)
                return error.UnexpectedTensor;
            try wt.copyDenseToBf16(bytes[at..][0..t.bytes.len], t);
            at += t.bytes.len;
        }
        if (at != bytes.len) return error.UnexpectedTensor;
        const tensor: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = bytes };
        const rht4 = @import("cuda_bf16_rht4.zig");
        if (rht4.simConfig()) |sc| if (rht4.simMatchesDense(sc, prefix)) return rht4.uploadSimBf16(a, d, tensor, sc);
        if (rht4.shouldQuantizeDense(prefix)) return rht4.uploadAsRht4(a, d, tensor, false);
        if (@import("cuda_bf16_mxfp8.zig").shouldQuantizeDense(prefix)) return @import("cuda_bf16_mxfp8.zig").uploadAsMxfp8(a, d, tensor, false);
        return projection.dense(a, d, tensor);
    }
    if (first.dtype != .u32) return error.UnsupportedQuantization;
    if (first.rank == 2 and first.dim(1) == k / 4) return @import("cuda_tfq3.zig").loadMlx8StitchedDense(a, d, store, prefix, names, n, k);
    const planes = try wt.stitch(a, store, prefix, names);
    defer a.free(planes.w);
    defer a.free(planes.s);
    defer a.free(planes.b);
    if (planes.w.len != n * (k / 8) * 4) return error.UnexpectedTensor;
    return wt.uploadQ4(a, d, planes.w, planes.s, planes.b, n, k / 8);
}

/// What a rank's cut of a projection keeps: output rows, or each row's input columns.
pub const Axis = enum { rows, cols };

/// A rank's own BF16 [cut, k] rows or [n, cut] input columns, copied before the store moves on.
pub fn cutBytes(a: std.mem.Allocator, t: core.safetensors.Tensor, cut: Cut, axis: Axis) ![]u8 {
    if (t.dtype != .bf16 or t.rank != 2 or t.dim(0) == 0 or t.dim(1) == 0) return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    if (t.bytes.len != try std.math.mul(usize, try std.math.mul(usize, n, k), 2)) return error.UnexpectedTensor;
    if (cut.from >= cut.to or cut.to > (if (axis == .rows) n else k)) return error.UnexpectedTensor;
    const w = cut.width();
    switch (axis) {
        .rows => return a.dupe(u8, t.bytes[cut.from * k * 2 ..][0 .. w * k * 2]),
        .cols => {
            if (w % 64 != 0) return error.UnexpectedTensor;
            const out = try a.alloc(u8, n * w * 2);
            for (0..n) |row| @memcpy(out[row * w * 2 ..][0 .. w * 2], t.bytes[(row * k + cut.from) * 2 ..][0 .. w * 2]);
            return out;
        },
    }
}

/// A BF16 [n, k] projection's cut on this rank, packed as `load` packs a whole one; other formats are refused.
pub fn loadCut(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, n: usize, k: usize, cut: Cut, axis: Axis) !wt.Q4 {
    var buf: [512]u8 = undefined;
    const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    if (t.dtype != .bf16) return error.UnsupportedQuantization;
    if (!t.is(.bf16, &.{ n, k })) return error.UnexpectedTensor;
    const bytes = try cutBytes(a, t, cut, axis);
    defer a.free(bytes);
    const rows = if (axis == .rows) cut.width() else n;
    const cols = if (axis == .rows) k else cut.width();
    var value = try projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ rows, cols, 1, 1, 1 }, .bytes = bytes });
    if (axis == .rows) value.native.?.sk = cuda.qmmf.splitK(n, k);
    return value;
}

/// Up to four [from, to) output-row ranges kept of one stitched part, copied in order.
pub const Ranges = struct {
    cuts: [4]Cut = undefined,
    len: usize = 0,

    pub fn of(cuts: []const Cut) Ranges {
        std.debug.assert(cuts.len <= 4);
        var out: Ranges = .{ .len = cuts.len };
        @memcpy(out.cuts[0..cuts.len], cuts);
        return out;
    }

    pub fn items(self: *const Ranges) []const Cut {
        return self.cuts[0..self.len];
    }

    pub fn rows(self: Ranges) usize {
        var n: usize = 0;
        for (self.items()) |c| n += c.width();
        return n;
    }
};

/// Copy `kept` rows of a row-major `src` into the front of `dst`, in order; returns the bytes written.
pub fn copyRanges(dst: []u8, src: []const u8, row_bytes: usize, kept: Ranges) !usize {
    var at: usize = 0;
    for (kept.items()) |c| {
        if (c.from >= c.to or try std.math.mul(usize, c.to, row_bytes) > src.len) return error.UnexpectedTensor;
        const len = c.width() * row_bytes;
        if (len > dst.len - at) return error.UnexpectedTensor;
        @memcpy(dst[at..][0..len], src[c.from * row_bytes ..][0..len]);
        at += len;
    }
    return at;
}

/// One rank's BF16 [n, k] rows of a stitched projection: each part's ranges in order, copied before the store moves on.
pub fn stitchCut(a: std.mem.Allocator, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize) ![]u8 {
    if (parts.len == 0 or parts.len != ranges.len) return error.UnexpectedTensor;
    const out = try a.alloc(u8, try std.math.mul(usize, try std.math.mul(usize, n, k), 2));
    errdefer a.free(out);
    var buf: [512]u8 = undefined;
    var at: usize = 0;
    for (parts, ranges) |name, kept| {
        const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ prefix, name }));
        if (t.dtype != .bf16) return error.UnsupportedQuantization;
        if (t.rank != 2 or t.dim(0) == 0 or t.dim(1) != k or t.bytes.len != try std.math.mul(usize, t.dim(0) * k, 2))
            return error.UnexpectedTensor;
        at += try copyRanges(out[at..], t.bytes, k * 2, kept);
    }
    if (at != out.len) return error.UnexpectedTensor;
    return out;
}

/// `stitchCut` packed as `loadStitched` packs, its K slices pinned to `sk` (the whole stitched shape's) for equal sums.
pub fn loadStitchedCut(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, parts: []const []const u8, ranges: []const Ranges, n: usize, k: usize, sk: u32) !wt.Q4 {
    // the pin is checked on the shape before anything is read, so a bad one never reaches the driver
    const view = try cuda.qmmf.pinned(cuda.modelopt.bf16Weight(0, n, k), sk);
    const bytes = try stitchCut(a, store, prefix, parts, ranges, n, k);
    defer a.free(bytes);
    var p = try projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = bytes });
    p.native.?.sk = view.sk;
    return p;
}

test "EXL3 repackToStrips matches cuda.exl3.strides strip layout tile-for-tile" {
    const k: usize = 256;
    const n: usize = 256;
    const halves: usize = 10;
    const kt = k / 16;
    const nt = n / 16;
    const tile_u32 = halves * 4;
    const total_u32 = kt * nt * tile_u32;
    const src = try std.testing.allocator.alloc(u32, total_u32);
    defer std.testing.allocator.free(src);
    const dst = try std.testing.allocator.alloc(u32, total_u32);
    defer std.testing.allocator.free(dst);
    for (src, 0..) |*v, i| v.* = @intCast((i * 2654435761) & 0xFFFF_FFFF);

    try repackToStrips(std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(src), k, n, halves);

    const st_stored = cuda.exl3.strides(k, n, halves, false);
    const st_strip = cuda.exl3.strides(k, n, halves, true);
    for (0..n / 128) |nb| {
        for (0..kt) |tk| {
            for (0..8) |sub| {
                const src_off = tk * st_stored.k + nb * st_stored.nb + sub * tile_u32;
                const dst_off = tk * st_strip.k + nb * st_strip.nb + sub * tile_u32;
                try std.testing.expectEqualSlices(u32, src[src_off..][0..tile_u32], dst[dst_off..][0..tile_u32]);
            }
        }
    }
}

test "EXL3 dense native materializer: capability, env kill-switch, lm_head guard, and MXFP8 target matching" {
    // Non-Thor GPUs always stay pure EXL3 regardless of env.
    for ([_]u32{ 0, 80, 86, 89, 90, 100, 120, 121 }) |cap| {
        try std.testing.expect(!exl3DenseNativeEnabledFor(cap, null));
        try std.testing.expect(!exl3DenseNativeEnabledFor(cap, "1"));
    }
    // Thor sm_110a: default ON, explicit kill-switch disables.
    for ([_]?[]const u8{ null, "", "  ", "1", "true", "yes", "on", "mxfp8", "bf16" }) |on_val| {
        try std.testing.expect(exl3DenseNativeEnabledFor(110, on_val));
    }
    for ([_][]const u8{ "0", "off", "OFF", "false", "False", "no", "NO", " 0 " }) |off_val| {
        try std.testing.expect(!exl3DenseNativeEnabledFor(110, off_val));
    }

    // lm_head is always excluded; all 40-layer dense + MTP prefixes are eligible.
    try std.testing.expect(isLmHeadPrefix("language_model.lm_head"));
    try std.testing.expect(isLmHeadPrefix("lm_head"));
    const dense_prefixes = [_][]const u8{
        "language_model.model.layers.0.linear_attn",
        "language_model.model.layers.0.linear_attn.out_proj",
        "language_model.model.layers.3.self_attn",
        "language_model.model.layers.3.self_attn.o_proj",
        "language_model.model.layers.0.mlp.shared_expert.gate_proj",
        "language_model.model.layers.0.mlp.shared_expert.up_proj",
        "language_model.model.layers.0.mlp.shared_expert.down_proj",
        "language_model.mtp.fc_embedding",
        "language_model.mtp.fc_hidden",
        "language_model.mtp.layers.0.self_attn",
        "language_model.mtp.layers.0.self_attn.o_proj",
        "language_model.mtp.layers.0.mlp.shared_expert.gate_proj",
    };
    for (dense_prefixes) |p| {
        try std.testing.expect(!isLmHeadPrefix(p));
        // Default env on Thor materializes EXL3 dense faces to OCP MXFP8 (not 2x-larger BF16).
        try std.testing.expect(exl3ShouldQuantizeMxfp8For(p, null, null, null));
        try std.testing.expect(exl3ShouldQuantizeMxfp8For(p, "1", "1", null));
        // Explicit BF16 overrides keep exact BF16.
        try std.testing.expect(!exl3ShouldQuantizeMxfp8For(p, "bf16", null, null));
        try std.testing.expect(!exl3ShouldQuantizeMxfp8For(p, null, "0", null));
    }
    // PLE and lm_head are never MXFP8-quantized.
    try std.testing.expect(!exl3ShouldQuantizeMxfp8For("language_model.model.layers.1.ple.key_proj", null, null, null));
    try std.testing.expect(!exl3ShouldQuantizeMxfp8For("language_model.model.layers.1.ple.value_proj", null, null, null));
    try std.testing.expect(!exl3ShouldQuantizeMxfp8For("language_model.lm_head", null, null, null));
    // TF_THOR_MTP_MXFP8=0 disables MTP fc_* MXFP8 while keeping decoder dense targets active.
    try std.testing.expect(!exl3ShouldQuantizeMxfp8For("language_model.mtp.fc_embedding", null, null, "0"));
    try std.testing.expect(!exl3ShouldQuantizeMxfp8For("language_model.mtp.fc_hidden", null, null, "0"));
    try std.testing.expect(exl3ShouldQuantizeMxfp8For("language_model.model.layers.0.linear_attn", null, null, "0"));
    // Empty cache release is idempotent and safe without CUDA.
    releaseExl3DequantCache();
    releaseExl3DequantCache();
}

test {
    _ = @import("cuda_projection_load_test.zig");
    _ = @import("cuda_bf16_mxfp8.zig");
    _ = @import("cuda_bf16_rht4.zig");
}
