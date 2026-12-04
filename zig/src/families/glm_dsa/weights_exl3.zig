//! HF EXL3 (mul1 routed experts + BF16 dense/attention/shared core) loader for GLM-5.3 on one Mac.
//! Streams directly from .safetensors shards via F_NOCACHE pread into Metal buffers so macOS
//! never double-caches 373 GiB in the unified file page cache alongside GPU allocations.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const st = @import("../../core/safetensors.zig");
const ckpt = @import("../../core/checkpoint.zig");
const file_cache = @import("../../core/checkpoint_file_cache.zig");
const exl3 = @import("../../core/exl3_projection.zig");
const cfg = @import("config.zig");
const gpu = @import("gpu.zig");
const wt = @import("weights.zig");
const pack = ex.pack;

const F_NOCACHE: c_int = 48;

pub const TensorLoc = struct {
    shard: u32,
    offset: u64,
    len: usize,
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize,

    pub fn is(self: TensorLoc, dtype: st.DType, shape: []const usize) bool {
        if (self.dtype != dtype or self.rank != shape.len) return false;
        for (shape, 0..) |d, i| if (self.shape[i] != d) return false;
        return true;
    }
};

/// O(1) indexed, page-cache-evicting (.safetensors) shard reader for huge checkpoints on unified memory.
pub const ShardReader = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    fds: []platform.c.fd_t,
    touched: []bool,
    index: std.StringHashMapUnmanaged(TensorLoc) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !ShardReader {
        const paths = try ckpt.shardFiles(gpa, io, dir);
        defer ckpt.freeShardFiles(gpa, paths);

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const fds = try gpa.alloc(platform.c.fd_t, paths.len);
        errdefer gpa.free(fds);
        const touched = try gpa.alloc(bool, paths.len);
        errdefer gpa.free(touched);
        @memset(touched, false);
        var opened: usize = 0;
        errdefer for (fds[0..opened]) |fd| {
            _ = platform.c.close(fd);
        };

        var index: std.StringHashMapUnmanaged(TensorLoc) = .empty;
        errdefer index.deinit(gpa);

        for (paths, 0..) |path, s_idx| {
            const fd = platform.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.OpenShardFailed;
            fds[s_idx] = fd;
            opened += 1;

            if (builtin.os.tag == .macos) {
                // Evict any stale file-cache pages already resident from HF download or prior runs.
                file_cache.release(fd);
                // Bypass the macOS unified buffer cache on all subsequent pread calls.
                _ = platform.c.fcntl(fd, F_NOCACHE, @as(c_int, 1));
            }

            const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
            if (end < 8) return error.BadSafetensors;
            const file_len: usize = @intCast(end);

            var hlen_bytes: [8]u8 = undefined;
            try preadAll(fd, &hlen_bytes, 0);
            const hlen: usize = std.mem.readInt(u64, &hlen_bytes, .little);
            if (hlen == 0 or 8 + hlen > file_len) return error.BadSafetensors;

            const json_buf = try gpa.alloc(u8, hlen);
            defer gpa.free(json_buf);
            try preadAll(fd, json_buf, 8);

            var hdr = try st.parseHeader(aa, json_buf, file_len - 8 - hlen);
            try index.ensureUnusedCapacity(gpa, @intCast(hdr.count()));
            var it = hdr.iterator();
            while (it.next()) |kv| {
                const e = kv.value_ptr.*;
                index.putAssumeCapacity(kv.key_ptr.*, .{
                    .shard = @intCast(s_idx),
                    .offset = 8 + hlen + e.begin,
                    .len = e.end - e.begin,
                    .dtype = e.dtype,
                    .rank = e.rank,
                    .shape = e.shape,
                });
            }
        }

        std.log.info("glm_dsa (EXL3): indexed {d} tensors across {d} shards (msync cache eviction enabled)", .{ index.count(), fds.len });
        return .{ .gpa = gpa, .arena = arena, .fds = fds, .touched = touched, .index = index };
    }

    pub fn deinit(self: *ShardReader) void {
        self.evictTouched();
        for (self.fds) |fd| _ = platform.c.close(fd);
        self.gpa.free(self.fds);
        self.gpa.free(self.touched);
        self.index.deinit(self.gpa);
        self.arena.deinit();
    }

    /// Evict file-cache pages for every shard read since the last call (keeps macOS UBC near 0 GiB).
    pub fn evictTouched(self: *ShardReader) void {
        for (self.touched, 0..) |*t, i| {
            if (!t.*) continue;
            file_cache.release(self.fds[i]);
            t.* = false;
        }
    }

    pub fn has(self: *const ShardReader, name: []const u8) bool {
        return self.index.contains(name);
    }

    pub fn get(self: *const ShardReader, name: []const u8) !TensorLoc {
        return self.index.get(name) orelse {
            std.log.err("glm_dsa (EXL3): missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    pub fn expect(self: *const ShardReader, name: []const u8, dtype: st.DType, shape: []const usize) !TensorLoc {
        const loc = try self.get(name);
        if (!loc.is(dtype, shape)) {
            std.log.err("glm_dsa (EXL3): {s} unexpected dtype/shape", .{name});
            return error.UnexpectedTensor;
        }
        return loc;
    }

    pub fn readInto(self: *ShardReader, loc: TensorLoc, dst: []u8) !void {
        if (dst.len != loc.len) return error.UnexpectedTensor;
        try preadAll(self.fds[loc.shard], dst, loc.offset);
        self.touched[loc.shard] = true;
    }
};

fn preadAll(fd: platform.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const chunk = @min(dst.len - done, 256 * 1024 * 1024);
        const n = platform.c.pread(fd, dst.ptr + done, chunk, @intCast(offset + done));
        if (n < 0) {
            const err = std.posix.errno(n);
            if (err == .INTR) continue;
            return error.ReadShardFailed;
        }
        if (n == 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}

/// Per-layer resident EXL3 routed experts: three contiguous Metal buffers (gate, up, down) and their descriptor tables.
pub const Exl3Experts = struct {
    /// 0 = gate_proj, 1 = up_proj, 2 = down_proj (~1.50 GiB each for 256 x 4bpw experts).
    bufs: [3]mtl.Buffer,
    /// Three shared buffers of `count` exl3.ExpertDescriptor structs.
    descs: [3]mtl.Buffer,
    count: u32,
    hidden: u32,
    inter: u32,
    fast_m5: bool = false,

    pub fn gate(self: *const Exl3Experts) exl3.Experts {
        return .{ .descriptors = .{ .buffer = self.descs[0] }, .count = self.count, .k = self.hidden, .n = self.inter };
    }
    pub fn up(self: *const Exl3Experts) exl3.Experts {
        return .{ .descriptors = .{ .buffer = self.descs[1] }, .count = self.count, .k = self.hidden, .n = self.inter };
    }
    pub fn down(self: *const Exl3Experts) exl3.Experts {
        return .{ .descriptors = .{ .buffer = self.descs[2] }, .count = self.count, .k = self.inter, .n = self.hidden };
    }
    pub fn bytes(self: *const Exl3Experts) u64 {
        var total: u64 = 0;
        for (self.bufs) |b| total += b.length();
        for (self.descs) |b| total += b.length();
        return total;
    }
    pub fn useResources(self: *const Exl3Experts, e: mtl.ComputeEncoder) void {
        for (self.bufs) |b| e.useResource(b, mtl.ResourceUsage.read);
    }
    pub fn deinit(self: *Exl3Experts) void {
        for (self.bufs) |b| b.deinit();
        for (self.descs) |b| b.deinit();
    }
};

pub const LayerLoaded = struct {
    w: wt.Layer,
    experts: ?Exl3Experts = null,
};

pub const VocabLoaded = struct {
    embed_bf16: mtl.Buffer,
    k: gpu.Packed,
    groups: [1]gpu.Groups,
    norm: u64,
    part: [2]u32,
};

/// Whether `{dir}/config.json` declares `quantization_config.quant_method == "exl3"`.
pub fn isExl3Checkpoint(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fmt.allocPrint(gpa, "{s}/config.json", .{dir}) catch return false;
    defer gpa.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch return false;
    defer gpa.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const qc = parsed.value.object.get("quantization_config") orelse return false;
    if (qc != .object) return false;
    const qm = qc.object.get("quant_method") orelse return false;
    return qm == .string and std.mem.eql(u8, qm.string, "exl3");
}

fn align64(v: usize) usize {
    return std.mem.alignForward(usize, v, 64);
}

pub fn putFromReader(p: *pack.Pack, ck: *ShardReader, loc: TensorLoc) !u64 {
    const at = align64(p.bytes.items.len);
    try p.bytes.resize(p.gpa, at + loc.len);
    try ck.readInto(loc, p.bytes.items[at..][0..loc.len]);
    return at;
}

pub const CoreQuant = enum { bf16, fp8, int4 };

fn coreQuantMode() CoreQuant {
    const v = platform.c.getenv("GLM_CORE_QUANT") orelse return .int4;
    const s = std.mem.span(v);
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    if (std.mem.eql(u8, s, "fp8")) return .fp8;
    return .int4;
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact round-to-nearest-even OCP FP8 E4M3FN encoding matching `tf_e4m3` in exlr8_dense.metal / mla.metal.
inline fn f32ToE4m3(x: f32) u8 {
    const sign: u8 = if (x < 0.0) 0x80 else 0;
    const a: f32 = @abs(x);
    if (a >= 448.0) return sign | 0x7E;
    if (a < 0.015625) {
        // Subnormal: step is 2^-9 = 1/512; round to nearest even.
        const scaled = a * 512.0;
        const fl = @floor(scaled);
        const frac = scaled - fl;
        var q: u32 = @intFromFloat(fl);
        if (frac > 0.5 or (frac == 0.5 and (q & 1) == 1)) q += 1;
        return sign | @as(u8, @intCast(@min(q, 8)));
    }
    var b: u32 = @bitCast(a);
    b += 0x7FFFF + ((b >> 20) & 1);
    const exp = (b >> 23) - 120;
    const mant = (b >> 20) & 7;
    const mag: u8 = @intCast(@min((exp << 3) | mant, 0x7E));
    return sign | mag;
}

fn quantizeFp8Tiled(src: []const u16, dst_w: []u32, dst_s: []f32, out: usize, in: usize) void {
    const n_tiles = (out + 31) / 32;
    const k_tiles = in / 16;
    @memset(dst_w, 0);
    for (0..n_tiles) |nt| {
        const tile_base = nt * k_tiles * 128;
        for (0..32) |rr| {
            const r = nt * 32 + rr;
            if (r >= out) break;
            const row = src[r * in ..][0..in];
            var amax: f32 = 0.0;
            for (row) |bits| {
                const a = @abs(bf16ToF32(bits));
                if (a > amax) amax = a;
            }
            const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
            dst_s[r] = scale;
            const g = rr >> 3;
            const hy = rr & 7;
            const r_off = g * 32 + hy * 4;
            for (0..k_tiles) |kt| {
                const base = tile_base + kt * 128 + r_off;
                const col0 = kt * 16;
                for (0..4) |q| {
                    const c = col0 + q * 4;
                    const b0: u32 = f32ToE4m3(bf16ToF32(row[c + 0]) * inv);
                    const b1: u32 = f32ToE4m3(bf16ToF32(row[c + 1]) * inv);
                    const b2: u32 = f32ToE4m3(bf16ToF32(row[c + 2]) * inv);
                    const b3: u32 = f32ToE4m3(bf16ToF32(row[c + 3]) * inv);
                    dst_w[base + q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
    }
}

fn quantizeInt4Tiled(src: []const u16, dst_w: []u32, dst_s: []u16, out: usize, in: usize) void {
    const n_tiles = (out + 31) / 32;
    const k_tiles = in / 32;
    @memset(dst_w, 0x88888888);
    @memset(dst_s, 0);
    for (0..n_tiles) |nt| {
        const w_tile_base = nt * k_tiles * 128;
        const s_tile_base = nt * k_tiles * 32;
        for (0..32) |rr| {
            const r = nt * 32 + rr;
            if (r >= out) break;
            const row = src[r * in ..][0..in];
            const g = rr >> 3;
            const hy = rr & 7;
            const r_off = g * 32 + hy * 4;
            for (0..k_tiles) |kt| {
                const grp = row[kt * 32 ..][0..32];
                var amax: f32 = 0.0;
                for (grp) |bits| {
                    const a = @abs(bf16ToF32(bits));
                    if (a > amax) amax = a;
                }
                const scale_f32: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
                const scale_f16: f16 = @floatCast(scale_f32);
                const real_s: f32 = @floatCast(scale_f16);
                const inv: f32 = if (real_s > 0.0) 1.0 / real_s else 0.0;
                dst_s[s_tile_base + kt * 32 + rr] = @bitCast(scale_f16);
                const base = w_tile_base + kt * 128 + r_off;
                for (0..4) |q| {
                    var word: u32 = 0;
                    inline for (0..4) |j| {
                        const v_lo = @round(bf16ToF32(grp[q * 4 + j]) * inv);
                        const q_lo: u32 = @intCast(@as(i32, @intFromFloat(std.math.clamp(v_lo, -8.0, 7.0))) + 8);
                        word |= q_lo << @intCast(j * 4);
                        const v_hi = @round(bf16ToF32(grp[16 + q * 4 + j]) * inv);
                        const q_hi: u32 = @intCast(@as(i32, @intFromFloat(std.math.clamp(v_hi, -8.0, 7.0))) + 8);
                        word |= q_hi << @intCast(16 + j * 4);
                    }
                    dst_w[base + q] = word;
                }
            }
        }
    }
}

pub const dense_int4_tile: u32 = 14;
pub const dense_fp8_tile: u32 = 15;

fn quantizeFp8RowsRange(src: []const u16, dst_w: []u8, dst_s: []f32, in: usize, r0: usize, r1: usize) void {
    for (r0..r1) |r| {
        const row = src[r * in ..][0..in];
        var amax: f32 = 0.0;
        for (row) |bits| {
            const a = @abs(bf16ToF32(bits));
            if (a > amax) amax = a;
        }
        const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
        const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
        dst_s[r] = scale;
        const out_row = dst_w[r * in ..][0..in];
        for (row, out_row) |bits, *o| {
            o.* = f32ToE4m3(bf16ToF32(bits) * inv);
        }
    }
}

fn quantizeInt4RowsRange(src: []const u16, dst_w: []u8, dst_s: []u16, in: usize, r0: usize, r1: usize) void {
    const groups = in / 32;
    const half_in = in / 2;
    for (r0..r1) |r| {
        const row = src[r * in ..][0..in];
        const w_row = dst_w[r * half_in ..][0..half_in];
        const s_row = dst_s[r * groups ..][0..groups];
        for (0..groups) |g| {
            const grp = row[g * 32 ..][0..32];
            var amax: f32 = 0.0;
            for (grp) |bits| {
                const a = @abs(bf16ToF32(bits));
                if (a > amax) amax = a;
            }
            // tf_dense_weights decodes: float(int((q >> 4n) & 15) - 8) * s -> signed range [-8, +7]
            const scale_f32: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
            const scale_f16: f16 = @floatCast(scale_f32);
            const real_s: f32 = @floatCast(scale_f16);
            const inv: f32 = if (real_s > 0.0) 1.0 / real_s else 0.0;
            s_row[g] = @bitCast(scale_f16);
            for (0..16) |p_idx| {
                const v0 = @round(bf16ToF32(grp[2 * p_idx]) * inv);
                const v1 = @round(bf16ToF32(grp[2 * p_idx + 1]) * inv);
                const q0: u8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(v0, -8.0, 7.0))) + 8);
                const q1: u8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(v1, -8.0, 7.0))) + 8);
                w_row[g * 16 + p_idx] = q0 | (q1 << 4);
            }
        }
    }
}

fn quantizeFp8Block(src: []const u16, dst_w: []u8, dst_s: []f32, out: usize, in: usize) void {
    const ob = (out + 127) / 128;
    const ib = (in + 127) / 128;
    for (0..ob) |bo| {
        const r0 = bo * 128;
        const r1 = @min(r0 + 128, out);
        for (0..ib) |bi| {
            const c0 = bi * 128;
            const c1 = @min(c0 + 128, in);
            var amax: f32 = 0.0;
            for (r0..r1) |r| {
                const row = src[r * in + c0 .. r * in + c1];
                for (row) |bits| {
                    const a = @abs(bf16ToF32(bits));
                    if (a > amax) amax = a;
                }
            }
            const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
            dst_s[bo * ib + bi] = scale;
            for (r0..r1) |r| {
                const row = src[r * in + c0 .. r * in + c1];
                const out_row = dst_w[r * in + c0 .. r * in + c1];
                for (row, out_row) |bits, *o| {
                    o.* = f32ToE4m3(bf16ToF32(bits) * inv);
                }
            }
        }
    }
}

fn putBf16Rows(p: *pack.Pack, ck: *ShardReader, loc: TensorLoc, out: usize, in: usize, y_col: u32) !pack.Rows {
    if (!loc.is(.bf16, &.{ out, in })) return error.UnexpectedTensor;
    const w_off = try putFromReader(p, ck, loc);
    const job_idx: u32 = @intCast(p.dense_jobs.items.len);
    try p.dense_jobs.append(p.gpa, .{
        .format = @intFromEnum(ex.dense.Format.bf16),
        .out0 = 0,
        .outs = @intCast(out),
        .in0 = 0,
        .ins = @intCast(in),
        .out_total = @intCast(out),
        .in_total = @intCast(in),
        .x_col = 0,
        .y_col = y_col,
        .w = w_off,
        .s = 0,
    });
    return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
}

pub fn putQuantRows(p: *pack.Pack, ck: *ShardReader, loc: TensorLoc, out: usize, in: usize, y_col: u32, mode: CoreQuant) !pack.Rows {
    if (mode == .bf16) return putBf16Rows(p, ck, loc, out, in, y_col);
    if (!loc.is(.bf16, &.{ out, in })) return error.UnexpectedTensor;
    const raw = try p.gpa.alignedAlloc(u8, .@"16", loc.len);
    defer p.gpa.free(raw);
    try ck.readInto(loc, raw);
    const src: []const u16 = std.mem.bytesAsSlice(u16, raw);

    if (mode == .int4 and (in % 512 == 0)) {
        const n_tiles = (out + 31) / 32;
        const k_tiles = in / 32;
        const w_bytes = n_tiles * k_tiles * 512;
        const s_bytes = n_tiles * k_tiles * 64;
        const w_off = align64(p.bytes.items.len);
        const s_off = align64(w_off + w_bytes);
        try p.bytes.resize(p.gpa, s_off + s_bytes);
        const dst_w: []u32 = @alignCast(std.mem.bytesAsSlice(u32, p.bytes.items[w_off..][0..w_bytes]));
        const dst_s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, p.bytes.items[s_off..][0..s_bytes]));
        quantizeInt4Tiled(src, dst_w, dst_s, out, in);
        const job_idx: u32 = @intCast(p.dense_jobs.items.len);
        try p.dense_jobs.append(p.gpa, .{
            .format = dense_int4_tile,
            .out0 = 0,
            .outs = @intCast(out),
            .in0 = 0,
            .ins = @intCast(in),
            .out_total = @intCast(out),
            .in_total = @intCast(in),
            .x_col = 0,
            .y_col = y_col,
            .w = w_off,
            .s = s_off,
        });
        return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
    }
    if (mode == .int4 and (in % 128 == 0)) {
        const w_bytes = out * (in / 2);
        const s_bytes = out * (in / 32) * 2;
        const w_off = align64(p.bytes.items.len);
        const s_off = align64(w_off + w_bytes);
        try p.bytes.resize(p.gpa, s_off + s_bytes);
        const dst_w = p.bytes.items[w_off..][0..w_bytes];
        const dst_s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, p.bytes.items[s_off..][0..s_bytes]));
        quantizeInt4RowsRange(src, dst_w, dst_s, in, 0, out);
        const job_idx: u32 = @intCast(p.dense_jobs.items.len);
        try p.dense_jobs.append(p.gpa, .{
            .format = @intFromEnum(ex.dense.Format.int4),
            .out0 = 0,
            .outs = @intCast(out),
            .in0 = 0,
            .ins = @intCast(in),
            .out_total = @intCast(out),
            .in_total = @intCast(in),
            .x_col = 0,
            .y_col = y_col,
            .w = w_off,
            .s = s_off,
        });
        return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
    }

    if (in % 128 == 0) {
        const n_tiles = (out + 31) / 32;
        const k_tiles = in / 16;
        const w_bytes = n_tiles * k_tiles * 512;
        const s_bytes = out * 4;
        const w_off = align64(p.bytes.items.len);
        const s_off = align64(w_off + w_bytes);
        try p.bytes.resize(p.gpa, s_off + s_bytes);
        const dst_w: []u32 = @alignCast(std.mem.bytesAsSlice(u32, p.bytes.items[w_off..][0..w_bytes]));
        const dst_s: []f32 = @alignCast(std.mem.bytesAsSlice(f32, p.bytes.items[s_off..][0..s_bytes]));
        quantizeFp8Tiled(src, dst_w, dst_s, out, in);
        const job_idx: u32 = @intCast(p.dense_jobs.items.len);
        try p.dense_jobs.append(p.gpa, .{
            .format = dense_fp8_tile,
            .out0 = 0,
            .outs = @intCast(out),
            .in0 = 0,
            .ins = @intCast(in),
            .out_total = @intCast(out),
            .in_total = @intCast(in),
            .x_col = 0,
            .y_col = y_col,
            .w = w_off,
            .s = s_off,
        });
        return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
    }

    const w_bytes = out * in;
    const s_bytes = out * 4;
    const w_off = align64(p.bytes.items.len);
    const s_off = align64(w_off + w_bytes);
    try p.bytes.resize(p.gpa, s_off + s_bytes);
    const dst_w = p.bytes.items[w_off..][0..w_bytes];
    const dst_s: []f32 = @alignCast(std.mem.bytesAsSlice(f32, p.bytes.items[s_off..][0..s_bytes]));
    quantizeFp8RowsRange(src, dst_w, dst_s, in, 0, out);
    const job_idx: u32 = @intCast(p.dense_jobs.items.len);
    try p.dense_jobs.append(p.gpa, .{
        .format = @intFromEnum(ex.dense.Format.fp8_row),
        .out0 = 0,
        .outs = @intCast(out),
        .in0 = 0,
        .ins = @intCast(in),
        .out_total = @intCast(out),
        .in_total = @intCast(in),
        .x_col = 0,
        .y_col = y_col,
        .w = w_off,
        .s = s_off,
    });
    return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
}

fn getLayerTensor(ck: *const ShardReader, buf: *[256]u8, n: u32, suffix: []const u8) !TensorLoc {
    const name = try std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ n, suffix });
    return ck.get(name);
}

fn plain(ck: *ShardReader, p: *pack.Pack, n: u32, suffix: []const u8) !u64 {
    var buf: [256]u8 = undefined;
    const loc = try getLayerTensor(ck, &buf, n, suffix);
    return putFromReader(p, ck, loc);
}

fn loadBf16Linear(ck: *ShardReader, p: *pack.Pack, n: u32, suffix: []const u8, out: usize, in: usize, y_col: u32) !pack.Rows {
    var buf: [256]u8 = undefined;
    const loc = try getLayerTensor(ck, &buf, n, suffix);
    return putBf16Rows(p, ck, loc, out, in, y_col);
}

fn loadCoreLinear(ck: *ShardReader, p: *pack.Pack, n: u32, suffix: []const u8, out: usize, in: usize, y_col: u32, mode: CoreQuant) !pack.Rows {
    var buf: [256]u8 = undefined;
    const loc = try getLayerTensor(ck, &buf, n, suffix);
    return putQuantRows(p, ck, loc, out, in, y_col, mode);
}

fn loadExl3Projection(device: mtl.Device, ck: *ShardReader, n: u32, experts: u32, proj: []const u8, k: usize, out_n: usize) !struct { buf: mtl.Buffer, desc: mtl.Buffer, fast_m5: bool } {
    var name_buf: [256]u8 = undefined;
    const kt = k / 16;
    const nt = out_n / 16;

    // Pass 1: O(1) index lookups to compute total contiguous buffer size (zero disk I/O)
    var total_bytes: usize = 0;
    for (0..experts) |e| {
        const t_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.trellis", .{ n, e, proj });
        const trellis = try ck.get(t_name);
        if (trellis.dtype != .i16 or trellis.rank != 3 or trellis.shape[0] != kt or trellis.shape[1] != nt) return error.UnexpectedTensor;
        total_bytes = align64(total_bytes) + trellis.len;

        const su_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.suh", .{ n, e, proj });
        const suh = try ck.get(su_name);
        total_bytes = align64(total_bytes) + suh.len;

        const sv_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.svh", .{ n, e, proj });
        const svh = try ck.get(sv_name);
        total_bytes = align64(total_bytes) + svh.len;
    }

    const buf = try device.buffer(@max(total_bytes, 64), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const desc_buf = try device.buffer(@as(usize, experts) * @sizeOf(exl3.ExpertDescriptor), mtl.ResourceOptions.shared);
    errdefer desc_buf.deinit();

    const dst = buf.contents();
    const descs = desc_buf.slice(exl3.ExpertDescriptor, experts);

    // Pass 2: pread directly from F_NOCACHE shard fd straight into Metal buffer
    var off: usize = 0;
    var fast_m5 = true;
    for (0..experts) |e| {
        const t_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.trellis", .{ n, e, proj });
        const trellis = try ck.get(t_name);
        const words_per_tile = trellis.shape[2];
        if (words_per_tile % 8 != 0) return error.UnsupportedExl3Width;
        const halves: u8 = @intCast(words_per_tile / 8);

        off = align64(off);
        const t_off = off;
        try ck.readInto(trellis, dst[off..][0..trellis.len]);
        off += trellis.len;

        const su_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.suh", .{ n, e, proj });
        const suh = try ck.get(su_name);
        const su_packed = suh.len != k * 2;
        off = align64(off);
        const su_off = off;
        try ck.readInto(suh, dst[off..][0..suh.len]);
        off += suh.len;

        const sv_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.svh", .{ n, e, proj });
        const svh = try ck.get(sv_name);
        const sv_packed = svh.len != out_n * 2;
        off = align64(off);
        const sv_off = off;
        try ck.readInto(svh, dst[off..][0..svh.len]);
        off += svh.len;

        const codebook: exl3.format.Codebook = blk: {
            const mul1_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.mul1", .{ n, e, proj });
            if (ck.has(mul1_name)) break :blk .mul1;
            const mcg_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.{d}.{s}.mcg", .{ n, e, proj });
            if (ck.has(mcg_name)) break :blk .mcg;
            break :blk .inst3;
        };

        descs[e] = try exl3.descriptor(.{
            .trellis = .{ .buffer = buf, .offset = t_off },
            .suh = .{ .buffer = buf, .offset = su_off },
            .svh = .{ .buffer = buf, .offset = sv_off },
            .k = k,
            .n = out_n,
            .width = .{ .halves = halves },
            .codebook = codebook,
            .suh_format = if (su_packed) .packed_signs else .f16,
            .svh_format = if (sv_packed) .packed_signs else .f16,
        });
        if (halves != 8 or codebook != .mul1 or (descs[e].trellis & 3) != 0) fast_m5 = false;
    }
    return .{ .buf = buf, .desc = desc_buf, .fast_m5 = fast_m5 };
}

/// Load backbone layer `n` from an HF EXL3 GLM-5.3 checkpoint for single-Mac (`c.ranks == 1`).
pub fn loadLayer(device: mtl.Device, ck: *ShardReader, c: *const cfg.Config, n: u32, p: *pack.Pack) !LayerLoaded {
    if (c.ranks != 1) return error.BadSplit;
    const full = c.full.isSet(n);
    const nh = c.heads;
    const qh = c.qHead();
    const hid = c.hidden;

    var l: wt.Layer = .{
        .number = n,
        .full = full,
        .in_norm = try plain(ck, p, n, "input_layernorm.weight"),
        .post_norm = try plain(ck, p, n, "post_attention_layernorm.weight"),
        .attn = undefined,
        .mlp = undefined,
    };

    const mode = coreQuantMode();
    const x_lo: u32 = @intCast(p.dense_jobs.items.len);
    _ = try loadCoreLinear(ck, p, n, "self_attn.q_a_proj.weight", c.q_lora, hid, 0, mode);
    _ = try loadCoreLinear(ck, p, n, "self_attn.kv_a_proj_with_mqa.weight", c.kv_lora + c.rope, hid, wt.kv_col, mode);
    if (full) {
        _ = try loadCoreLinear(ck, p, n, "self_attn.indexer.wk.weight", c.i_dim, hid, wt.wk_col, mode);
        _ = try loadBf16Linear(ck, p, n, "self_attn.indexer.weights_proj.weight", c.i_heads, hid, wt.wp_col);
    }

    const q_b = try loadCoreLinear(ck, p, n, "self_attn.q_b_proj.weight", nh * qh, c.q_lora, 0, mode);
    const wq_b: ?pack.Rows = if (full) try loadCoreLinear(ck, p, n, "self_attn.indexer.wq_b.weight", c.i_heads * c.i_dim, c.q_lora, 0, mode) else null;

    var buf: [256]u8 = undefined;
    const kvb_t = try getLayerTensor(ck, &buf, n, "self_attn.kv_b_proj.weight");
    const kvb_rows = @as(usize, nh) * (c.nope + c.v_dim);
    if (!kvb_t.is(.bf16, &.{ kvb_rows, c.kv_lora })) return error.UnexpectedTensor;
    var kvb_w: u64 = 0;
    var kvb_s: u64 = 0;
    var kvb_bf16 = true;
    var uv_fmt: u32 = @intFromEnum(ex.dense.Format.bf16);
    if (mode == .bf16) {
        kvb_w = try putFromReader(p, ck, kvb_t);
    } else {
        const raw = try p.gpa.alignedAlloc(u8, .@"16", kvb_t.len);
        defer p.gpa.free(raw);
        try ck.readInto(kvb_t, raw);
        const src: []const u16 = std.mem.bytesAsSlice(u16, raw);
        const w_bytes = kvb_rows * c.kv_lora;
        const s_bytes = ((kvb_rows + 127) / 128) * ((c.kv_lora + 127) / 128) * 4;
        const w_off = align64(p.bytes.items.len);
        const s_off = align64(w_off + w_bytes);
        try p.bytes.resize(p.gpa, s_off + s_bytes);
        const dst_w = p.bytes.items[w_off..][0..w_bytes];
        const dst_s: []f32 = @alignCast(std.mem.bytesAsSlice(f32, p.bytes.items[s_off..][0..s_bytes]));
        quantizeFp8Block(src, dst_w, dst_s, kvb_rows, c.kv_lora);
        kvb_w = w_off;
        kvb_s = s_off;
        kvb_bf16 = false;
        uv_fmt = @intFromEnum(ex.dense.Format.fp8_block);
    }
    const uv_lo: u32 = @intCast(p.dense_jobs.items.len);
    for (0..nh) |h| {
        try p.dense_jobs.append(p.gpa, .{
            .format = uv_fmt,
            .out0 = @intCast(448 * h + c.nope),
            .outs = c.v_dim,
            .in0 = 0,
            .ins = c.kv_lora,
            .out_total = @intCast(kvb_rows),
            .in_total = c.kv_lora,
            .x_col = @intCast(h * c.kv_lora),
            .y_col = @intCast(h * c.v_dim),
            .w = kvb_w,
            .s = kvb_s,
        });
    }
    const uv_hi: u32 = @intCast(p.dense_jobs.items.len);

    const o_proj = try loadCoreLinear(ck, p, n, "self_attn.o_proj.weight", hid, nh * c.v_dim, 0, mode);

    l.attn = .{
        .x_jobs = .{ .lo = x_lo, .hi = x_lo + @as(u32, if (full) 4 else 2) },
        .q_b = .{ .rows = q_b },
        .wq_b = wq_b,
        .kvb_w = kvb_w,
        .kvb_s = kvb_s,
        .kvb_bf16 = kvb_bf16,
        .uv_jobs = .{ .lo = uv_lo, .hi = uv_hi },
        .o = .{ .rows = o_proj },
        .q_norm = try plain(ck, p, n, "self_attn.q_a_layernorm.weight"),
        .kv_norm = try plain(ck, p, n, "self_attn.kv_a_layernorm.weight"),
        .k_norm = if (full) try plain(ck, p, n, "self_attn.indexer.k_norm.weight") else 0,
        .k_bias = if (full) try plain(ck, p, n, "self_attn.indexer.k_norm.bias") else 0,
    };

    var loaded_experts: ?Exl3Experts = null;
    if (!c.isMoe(n)) {
        const gate = try loadCoreLinear(ck, p, n, "mlp.gate_proj.weight", c.dense_inter, hid, 0, mode);
        const up = try loadCoreLinear(ck, p, n, "mlp.up_proj.weight", c.dense_inter, hid, 0, mode);
        const down = try loadCoreLinear(ck, p, n, "mlp.down_proj.weight", hid, c.dense_inter, 0, mode);
        l.mlp = .{ .dense = .{
            .gate = .{ .rows = gate },
            .up = .{ .rows = up },
            .down = .{ .rows = down },
        } };
    } else {
        const router = try loadBf16Linear(ck, p, n, "mlp.gate.weight", c.experts, hid, 0);
        const bias = try plain(ck, p, n, "mlp.gate.e_score_correction_bias");
        const sg = try loadCoreLinear(ck, p, n, "mlp.shared_experts.gate_proj.weight", c.moe_inter, hid, 0, mode);
        const su = try loadCoreLinear(ck, p, n, "mlp.shared_experts.up_proj.weight", c.moe_inter, hid, 0, mode);
        const sd = try loadCoreLinear(ck, p, n, "mlp.shared_experts.down_proj.weight", hid, c.moe_inter, 0, mode);
        l.mlp = .{ .exl3_moe = .{
            .router = router,
            .bias = bias,
            .shared_gate = sg,
            .shared_up = su,
            .shared_down = sd,
        } };

        const g_ex = try loadExl3Projection(device, ck, n, c.experts, "gate_proj", hid, c.moe_inter);
        errdefer {
            g_ex.buf.deinit();
            g_ex.desc.deinit();
        }
        const u_ex = try loadExl3Projection(device, ck, n, c.experts, "up_proj", hid, c.moe_inter);
        errdefer {
            u_ex.buf.deinit();
            u_ex.desc.deinit();
        }
        const d_ex = try loadExl3Projection(device, ck, n, c.experts, "down_proj", c.moe_inter, hid);
        errdefer {
            d_ex.buf.deinit();
            d_ex.desc.deinit();
        }
        loaded_experts = .{
            .bufs = .{ g_ex.buf, u_ex.buf, d_ex.buf },
            .descs = .{ g_ex.desc, u_ex.desc, d_ex.desc },
            .count = c.experts,
            .hidden = hid,
            .inter = c.moe_inter,
            .fast_m5 = g_ex.fast_m5 and u_ex.fast_m5 and d_ex.fast_m5,
        };
    }

    return .{ .w = l, .experts = loaded_experts };
}

/// Load BF16 embed_tokens, final norm, and lm_head from an HF EXL3 GLM-5.3 checkpoint.
pub fn loadVocab(gpa: std.mem.Allocator, device: mtl.Device, ck: *ShardReader, c: *const cfg.Config) !VocabLoaded {
    const emb_t = try ck.expect("model.embed_tokens.weight", .bf16, &.{ c.vocab, c.hidden });
    const embed_bf16 = try device.buffer(emb_t.len, mtl.ResourceOptions.shared);
    errdefer embed_bf16.deinit();
    try ck.readInto(emb_t, embed_bf16.contents()[0..emb_t.len]);

    var p = pack.Pack.init(gpa);
    defer p.deinit();
    const norm_t = try ck.expect("model.norm.weight", .bf16, &.{c.hidden});
    const norm = try putFromReader(&p, ck, norm_t);
    const head_t = try ck.expect("lm_head.weight", .bf16, &.{ c.vocab, c.hidden });
    const head_mode: CoreQuant = if (coreQuantMode() == .bf16) .bf16 else .fp8;
    const head = try putQuantRows(&p, ck, head_t, c.vocab, c.hidden, 0, head_mode);

    var groups: [1]gpu.Groups = undefined;
    const k = try gpu.Packed.init(gpa, device, &p, &.{.{ .lo = head.job, .hi = head.job + 1 }}, &groups);
    return .{
        .embed_bf16 = embed_bf16,
        .k = k,
        .groups = groups,
        .norm = norm,
        .part = .{ 0, c.vocab },
    };
}
