// GPU-accelerated HuggingFace safetensors to TensorFold TFQ3 (.tffpw) converter.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const gpu = @import("gpu.zig");
const st = @import("safetensors.zig");
const kmath = @import("kernels_math.zig");
const kpack = @import("kernels_pack.zig");
const tfq3 = @import("tfq3.zig");

const is_windows = builtin.os.tag == .windows;

pub const Options = struct {
    bits: u32 = 3,
    profile: []const u8 = "",
    head_bits: u32 = 0,
    quantize_head: bool = true,
    keep_vision: bool = true,
};

pub const Stats = struct {
    tensors_tfq3: usize = 0,
    tensors_residual: usize = 0,
    shards_written: usize = 0,
    bytes_in: usize = 0,
    bytes_out: usize = 0,
    mean_snr_db: f64 = 0.0,
    elapsed_ms: f64 = 0.0,
};

const ResidualTensor = struct {
    name: []u8,
    dtype_str: []const u8,
    shape: [6]usize = @splat(0),
    rank: usize = 0,
    data: []u8,
};

const EncodeTask = struct {
    canon_name: []u8,
    t: st.Tensor,
    bits: u32,
};

const win = struct {
    const HANDLE = *anyopaque;
    const BOOL = i32;
    const DWORD = u32;
    const GENERIC_WRITE: DWORD = 0x40000000;
    const CREATE_ALWAYS: DWORD = 2;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
};

const posix = struct {
    const O_WRONLY: c_int = 1;
    const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
    const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;

    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    extern "c" fn close(fd: c_int) c_int;
};

const OutFile = struct {
    win_h: if (is_windows) win.HANDLE else void = if (is_windows) undefined else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,

    fn create(a: std.mem.Allocator, path: []const u8) !OutFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        if (comptime is_windows) {
            const h = win.CreateFileA(zpath.ptr, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileCreateFailed;
            return .{ .win_h = h };
        } else {
            const fd = posix.open(zpath.ptr, posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC, @as(c_uint, 0o644));
            if (fd < 0) return error.FileCreateFailed;
            return .{ .fd = fd };
        }
    }

    fn writeAll(self: *OutFile, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            if (comptime is_windows) {
                const chunk: u32 = @intCast(@min(bytes.len - off, 64 * 1024 * 1024));
                var written: u32 = 0;
                if (win.WriteFile(self.win_h, bytes.ptr + off, chunk, &written, null) == 0 or written == 0) {
                    return error.WriteFailed;
                }
                off += written;
            } else {
                const chunk = @min(bytes.len - off, 64 * 1024 * 1024);
                const n = posix.write(self.fd, bytes.ptr + off, chunk);
                if (n <= 0) return error.WriteFailed;
                off += @intCast(n);
            }
        }
    }

    fn close(self: *OutFile) void {
        if (comptime is_windows) {
            _ = win.CloseHandle(self.win_h);
        } else {
            _ = posix.close(self.fd);
        }
    }
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

inline fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

inline fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn readElemF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => f16BitsToF32(t.asSlice(u16)[idx]),
        .f32 => t.asSlice(f32)[idx],
        else => 0.0,
    };
}

fn dtypeName(dt: st.DType) []const u8 {
    return switch (dt) {
        .u32 => "U32",
        .bf16 => "BF16",
        .f16 => "F16",
        .f32 => "F32",
        .u8 => "U8",
        .i8 => "I8",
        .other => "U8",
    };
}

fn isZeroCenteredQwenNorm(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".input_layernorm.weight") or
        std.mem.endsWith(u8, name, ".post_attention_layernorm.weight") or
        std.mem.endsWith(u8, name, "model.norm.weight") or
        std.mem.endsWith(u8, name, ".q_norm.weight") or
        std.mem.endsWith(u8, name, ".k_norm.weight");
}

fn shouldTfq3Quantize(name: []const u8, t: st.Tensor, quantize_head: bool) bool {
    if (t.dtype != .bf16 and t.dtype != .f16 and t.dtype != .f32) return false;
    if (t.rank != 2) return false;
    if (!std.mem.endsWith(u8, name, ".weight")) return false;
    if (std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "vision_tower.")) return false;
    if (std.mem.indexOf(u8, name, "embed_tokens") != null or std.mem.indexOf(u8, name, "embeddings") != null) return false;
    if (!quantize_head and std.mem.endsWith(u8, name, "lm_head.weight")) return false;
    if (std.mem.indexOf(u8, name, "conv1d") != null or std.mem.indexOf(u8, name, "norm") != null) return false;
    if (std.mem.endsWith(u8, name, ".gate.weight")) return false;
    const r = t.shape[0];
    const c = t.shape[1];
    return r > 0 and c > 0 and (c % tfq3.fwht_size) == 0;
}

fn taskOrderKey(name: []const u8) u8 {
    if (std.mem.endsWith(u8, name, ".gate_proj")) return 10;
    if (std.mem.endsWith(u8, name, ".up_proj")) return 11;
    if (std.mem.endsWith(u8, name, ".down_proj")) return 12;
    if (std.mem.endsWith(u8, name, ".q_proj")) return 20;
    if (std.mem.endsWith(u8, name, ".k_proj")) return 21;
    if (std.mem.endsWith(u8, name, ".v_proj")) return 22;
    if (std.mem.endsWith(u8, name, ".o_proj")) return 23;
    return 50;
}

fn layerPrefixOf(name: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, name, '.')) |dot| return name[0..dot];
    return name;
}

fn copyFileIfExists(a: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8, fname: []const u8) !void {
    const src_p = try std.fs.path.join(a, &.{ src_dir, fname });
    defer a.free(src_p);
    const raw = os.mapFile(a, src_p) catch return;
    defer os.unmapFile(raw);
    const dst_p = try std.fs.path.join(a, &.{ dst_dir, fname });
    defer a.free(dst_p);
    try os.writeFile(a, dst_p, raw);
}

fn writeSafetensorsFile(a: std.mem.Allocator, path: []const u8, tensors: []const ResidualTensor) !usize {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.appendSlice(a, "{\"__metadata__\":{\"format\":\"vulkan_tf_tfq3\"}");

    var offset: usize = 0;
    for (tensors) |ot| {
        const end_off = offset + ot.data.len;
        const pre = try std.fmt.allocPrint(a, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ ot.name, ot.dtype_str });
        defer a.free(pre);
        try hdr.appendSlice(a, pre);
        for (0..ot.rank) |di| {
            if (di > 0) try hdr.append(a, ',');
            const ds = try std.fmt.allocPrint(a, "{d}", .{ot.shape[di]});
            defer a.free(ds);
            try hdr.appendSlice(a, ds);
        }
        const post = try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end_off });
        defer a.free(post);
        try hdr.appendSlice(a, post);
        offset = end_off;
    }
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');

    var f = try OutFile.create(a, path);
    defer f.close();
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(hdr.items.len), .little);
    try f.writeAll(&len_le);
    try f.writeAll(hdr.items);
    for (tensors) |ot| {
        if (ot.data.len > 0) try f.writeAll(ot.data);
    }
    return 8 + hdr.items.len + offset;
}

fn writeResiduals(a: std.mem.Allocator, dst_dir: []const u8, tensors: []const ResidualTensor) !usize {
    if (tensors.len == 0) return 0;
    var total_data: usize = 0;
    for (tensors) |t| total_data += t.data.len;

    const max_shard: usize = 4 * 1024 * 1024 * 1024;
    if (total_data <= max_shard) {
        const p = try std.fs.path.join(a, &.{ dst_dir, "model.safetensors" });
        defer a.free(p);
        return writeSafetensorsFile(a, p, tensors);
    }

    var ranges: std.ArrayList(struct { s: usize, e: usize }) = .empty;
    defer ranges.deinit(a);
    var si: usize = 0;
    while (si < tensors.len) {
        var acc: usize = 0;
        var ei = si;
        while (ei < tensors.len) {
            if (ei > si and acc + tensors[ei].data.len > max_shard) break;
            acc += tensors[ei].data.len;
            ei += 1;
        }
        try ranges.append(a, .{ .s = si, .e = ei });
        si = ei;
    }

    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(a);
    try idx_json.appendSlice(a, "{\"metadata\":{\"format\":\"vulkan_tf_tfq3\"},\"weight_map\":{");
    var first = true;
    var total_written: usize = 0;
    const n_shards = ranges.items.len;
    for (ranges.items, 0..) |rng, i| {
        const fname = try std.fmt.allocPrint(a, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ i + 1, n_shards });
        defer a.free(fname);
        const fpath = try std.fs.path.join(a, &.{ dst_dir, fname });
        defer a.free(fpath);
        total_written += try writeSafetensorsFile(a, fpath, tensors[rng.s..rng.e]);
        for (tensors[rng.s..rng.e]) |ot| {
            if (!first) try idx_json.append(a, ',');
            first = false;
            const entry = try std.fmt.allocPrint(a, "\"{s}\":\"{s}\"", .{ ot.name, fname });
            defer a.free(entry);
            try idx_json.appendSlice(a, entry);
        }
    }
    try idx_json.appendSlice(a, "}}\n");
    const idx_path = try std.fs.path.join(a, &.{ dst_dir, "model.safetensors.index.json" });
    defer a.free(idx_path);
    try os.writeFile(a, idx_path, idx_json.items);
    return total_written + idx_json.items.len;
}

fn fwht128Host(buf: *[128]f32) void {
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += stride * 2) {
            for (0..stride) |j| {
                const u = buf[i + j];
                const v = buf[i + j + stride];
                buf[i + j] = u + v;
                buf[i + j + stride] = u - v;
            }
        }
    }
    const scale: f32 = 0.08838834764831845;
    for (buf) |*v| v.* *= scale;
}

fn extractBitsHost(words: []const u32, bits: u32, idx: usize) u32 {
    const bit_pos = idx * @as(usize, bits);
    const wi = bit_pos / 32;
    const sh: u5 = @intCast(bit_pos % 32);
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    if (@as(usize, sh) + bits <= 32) {
        return (words[wi] >> sh) & mask;
    }
    const lo_bits: u5 = @intCast(32 - @as(usize, sh));
    const hi_bits: u5 = @intCast(@as(usize, bits) - @as(usize, lo_bits));
    const hi_mask: u32 = (@as(u32, 1) << hi_bits) - 1;
    return (words[wi] >> sh) | ((words[wi + 1] & hi_mask) << lo_bits);
}

fn sampleTensorSnrDb(t: st.Tensor, scales: []const u16, biases: []const u16, weights: []const u32, bits: u32) f32 {
    const rows = t.shape[0];
    const cols = t.shape[1];
    const blocks_per_row = cols / tfq3.block_size;
    const sample_rows = @min(rows, @as(usize, 16));
    const row_step = @max(@as(usize, 1), rows / sample_rows);
    const blocks_per_fwht = tfq3.fwht_size / tfq3.block_size;
    const sample_fwht = @min(cols / tfq3.fwht_size, @as(usize, 8));

    var sig: f64 = 0.0;
    var err: f64 = 0.0;
    var tmp: [128]f32 = undefined;

    var r: usize = 0;
    while (r < rows) : (r += row_step) {
        for (0..sample_fwht) |fi| {
            const k0 = fi * 128;
            for (0..128) |j| tmp[j] = readElemF32(t, r * cols + k0 + j);
            fwht128Host(&tmp);

            for (0..blocks_per_fwht) |bi| {
                const blk_idx = r * blocks_per_row + fi * blocks_per_fwht + bi;
                const sc = f16BitsToF32(scales[blk_idx]);
                const bias = f16BitsToF32(biases[blk_idx]);
                const w_slice = weights[blk_idx * bits ..][0..bits];
                for (0..32) |j| {
                    const orig = tmp[bi * 32 + j];
                    const q: f32 = @floatFromInt(extractBitsHost(w_slice, bits, j));
                    const rec = q * sc + bias;
                    const diff = @as(f64, orig) - @as(f64, rec);
                    sig += @as(f64, orig) * @as(f64, orig);
                    err += diff * diff;
                }
            }
        }
    }
    if (err <= 1e-18) return 99.0;
    return @floatCast(10.0 * @log10(sig / err));
}

fn resolveProfile(opts: Options) !tfq3.Profile {
    if (opts.profile.len > 0) {
        return tfq3.Profile.parse(opts.profile) orelse error.UnsupportedQuantConfig;
    }
    return switch (opts.bits) {
        3 => .p3b,
        4 => .p4b,
        5 => .p5b,
        else => error.UnsupportedQuantConfig,
    };
}

// Convert HuggingFace BF16/FP16/F32 safetensors to native Vulkan TFQ3 .tffpw shards on AMD GPU.
pub fn convertToTfq3(a: std.mem.Allocator, ctx: *gpu.Context, src_dir: []const u8, dst_dir: []const u8, opts: Options) !void {
    _ = try convertToTfq3WithStats(a, ctx, src_dir, dst_dir, opts);
}

pub fn convertToTfq3WithStats(a: std.mem.Allocator, ctx: *gpu.Context, src_dir: []const u8, dst_dir: []const u8, opts: Options) !Stats {
    const profile = try resolveProfile(opts);
    const t0 = os.nowMs();
    os.ensureDir(a, dst_dir);

    var ckpt = try st.Checkpoint.openDir(a, src_dir);
    defer ckpt.close();

    // Detect raw HF Qwen3.5/3.8 zero-centered RMSNorms and [C, 1, 4] conv1d layout.
    var shift_qwen_norms = false;
    {
        var it = ckpt.tensors.iterator();
        while (it.next()) |e| {
            if (std.mem.indexOf(u8, e.key_ptr.*, "conv1d.weight") != null and e.value_ptr.*.rank == 3 and e.value_ptr.*.shape[2] != 1) {
                shift_qwen_norms = true;
                break;
            }
        }
    }

    var keys: std.ArrayList([]const u8) = .empty;
    defer keys.deinit(a);
    {
        var it = ckpt.tensors.keyIterator();
        while (it.next()) |kp| try keys.append(a, kp.*);
    }
    std.mem.sort([]const u8, keys.items, {}, struct {
        fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);

    var tasks: std.ArrayList(EncodeTask) = .empty;
    defer {
        for (tasks.items) |tk| a.free(tk.canon_name);
        tasks.deinit(a);
    }
    var residuals: std.ArrayList(ResidualTensor) = .empty;
    defer {
        for (residuals.items) |r| {
            a.free(r.name);
            a.free(r.data);
        }
        residuals.deinit(a);
    }

    var stats = Stats{};
    var need_bits: [3]bool = .{ false, false, false };
    var need_cast: [2]bool = .{ false, false };

    for (keys.items) |raw_key| {
        if (std.mem.indexOf(u8, raw_key, "mtp.") != null) continue;
        if (!opts.keep_vision and (std.mem.startsWith(u8, raw_key, "model.visual.") or std.mem.startsWith(u8, raw_key, "vision_tower."))) {
            continue;
        }
        const t = ckpt.tensors.get(raw_key).?;
        stats.bytes_in += t.bytes.len;

        const norm_key = if (std.mem.startsWith(u8, raw_key, "model.language_model."))
            try std.fmt.allocPrint(a, "language_model.model.{s}", .{raw_key["model.language_model.".len..]})
        else
            try a.dupe(u8, raw_key);

        if (shouldTfq3Quantize(norm_key, t, opts.quantize_head)) {
            const canon = try a.dupe(u8, tfq3.canonicalModule(norm_key));
            a.free(norm_key);
            const bits = profile.bitsForModule(canon, opts.head_bits);
            need_bits[bits - 3] = true;
            if (t.dtype == .bf16) need_cast[0] = true else if (t.dtype == .f16) need_cast[1] = true;
            try tasks.append(a, .{
                .canon_name = canon,
                .t = t,
                .bits = bits,
            });
        } else {
            var shape = t.shape;
            if (std.mem.indexOf(u8, norm_key, "conv1d.weight") != null and t.rank == 3 and t.shape[2] != 1) {
                shape[1] = t.shape[2];
                shape[2] = t.shape[1];
            }
            if (shift_qwen_norms and isZeroCenteredQwenNorm(norm_key) and t.rank == 1) {
                const n = t.elemCount();
                const buf = try a.alloc(u8, n * 2);
                const dst = @as([*]u16, @ptrCast(@alignCast(buf.ptr)))[0..n];
                for (0..n) |i| dst[i] = f32ToBf16(readElemF32(t, i) + 1.0);
                try residuals.append(a, .{ .name = norm_key, .dtype_str = "BF16", .shape = shape, .rank = t.rank, .data = buf });
            } else {
                const buf = try a.dupe(u8, t.bytes);
                try residuals.append(a, .{ .name = norm_key, .dtype_str = dtypeName(t.dtype), .shape = shape, .rank = t.rank, .data = buf });
            }
        }
    }

    // Keep (gate_proj, up_proj) and (k_proj, v_proj) adjacent inside each shard.
    std.mem.sort(EncodeTask, tasks.items, {}, struct {
        fn lt(_: void, lhs: EncodeTask, rhs: EncodeTask) bool {
            const lp = layerPrefixOf(lhs.canon_name);
            const rp = layerPrefixOf(rhs.canon_name);
            const ord = std.mem.order(u8, lp, rp);
            if (ord != .eq) return ord == .lt;
            const lk = taskOrderKey(lhs.canon_name);
            const rk = taskOrderKey(rhs.canon_name);
            if (lk != rk) return lk < rk;
            return std.mem.order(u8, lhs.canon_name, rhs.canon_name) == .lt;
        }
    }.lt);

    if (tasks.items.len > 0) {
        const fwht_spv = try kmath.buildFwht128(a);
        defer a.free(fwht_spv);
        const pipe_fwht = try ctx.createPipeline(fwht_spv, "fwht128", false);
        defer ctx.destroyPipeline(pipe_fwht);

        var pipe_cast: [2]?gpu.Pipeline = .{ null, null };
        defer for (pipe_cast) |p_opt| if (p_opt) |p| ctx.destroyPipeline(p);
        for (0..2) |ci| {
            if (need_cast[ci]) {
                const c_spv = try kpack.buildCastToF32(a, @intCast(ci));
                defer a.free(c_spv);
                pipe_cast[ci] = try ctx.createPipeline(c_spv, if (ci == 0) "cast_bf16_f32" else "cast_f16_f32", false);
            }
        }

        var pipe_quant: [3]?gpu.Pipeline = .{ null, null, null };
        defer for (pipe_quant) |p_opt| if (p_opt) |p| ctx.destroyPipeline(p);
        for (0..3) |bi| {
            if (need_bits[bi]) {
                const bits: u32 = @intCast(bi + 3);
                const q_spv = if (bits == 3) try kpack.buildTfq3QuantizeBlock(a) else try kpack.buildTfq3QuantizeBlockBits(a, bits);
                defer a.free(q_spv);
                pipe_quant[bi] = try ctx.createPipeline(q_spv, "tfq3_quantize_block", false);
            }
        }

        // Size reusable GPU scratch buffers up to 16M elements per chunk (64 MiB F32).
        const max_chunk_elems: usize = 16 * 1024 * 1024;
        var scratch_elems: usize = 128;
        var max_bits: usize = 3;
        for (tasks.items) |tk| {
            const r = tk.t.shape[0];
            const c = tk.t.shape[1];
            const rows_per_chunk = @max(@as(usize, 1), @min(r, max_chunk_elems / c));
            const ce = rows_per_chunk * c;
            if (ce > scratch_elems) scratch_elems = ce;
            if (tk.bits > max_bits) max_bits = tk.bits;
        }
        const scratch_blocks = scratch_elems / tfq3.block_size;

        const b_raw = try ctx.allocBuffer(scratch_elems * 2);
        defer ctx.freeBuffer(b_raw);
        const b_f32 = try ctx.allocBuffer(scratch_elems * 4);
        defer ctx.freeBuffer(b_f32);
        const b_rot = try ctx.allocBuffer(scratch_elems * 4);
        defer ctx.freeBuffer(b_rot);
        const b_out_w = try ctx.allocBuffer(scratch_blocks * max_bits * 4);
        defer ctx.freeBuffer(b_out_w);
        const b_out_s = try ctx.allocBuffer(scratch_blocks * 2);
        defer ctx.freeBuffer(b_out_s);
        const b_out_bi = try ctx.allocBuffer(scratch_blocks * 2);
        defer ctx.freeBuffer(b_out_bi);

        const max_shard_bytes: usize = 3400 * 1024 * 1024;
        var cur_metas: std.ArrayList(tfq3.TfpnTensorMeta) = .empty;
        defer cur_metas.deinit(a);
        var cur_scales: std.ArrayList(u16) = .empty;
        defer cur_scales.deinit(a);
        var cur_biases: std.ArrayList(u16) = .empty;
        defer cur_biases.deinit(a);
        var cur_words: std.ArrayList(u32) = .empty;
        defer cur_words.deinit(a);

        var snr_sum: f64 = 0.0;
        var snr_cnt: usize = 0;

        for (tasks.items) |tk| {
            const R: usize = tk.t.shape[0];
            const C: usize = tk.t.shape[1];
            const bits = tk.bits;
            const sc_cnt = tfq3.expectedScaleCount(R, C);
            const wd_cnt = tfq3.expectedWordCount(R, C, bits);

            const is_second_of_pair = std.mem.endsWith(u8, tk.canon_name, ".up_proj") or std.mem.endsWith(u8, tk.canon_name, ".v_proj");
            const projected = (cur_words.items.len + wd_cnt) * 4 + (cur_scales.items.len + sc_cnt) * 4;
            if (cur_metas.items.len > 0 and !is_second_of_pair and projected > max_shard_bytes) {
                stats.shards_written += 1;
                const sname = try std.fmt.allocPrint(a, "model_tfq3-{d:0>5}.tffpw", .{stats.shards_written});
                defer a.free(sname);
                const spath = try std.fs.path.join(a, &.{ dst_dir, sname });
                defer a.free(spath);
                stats.bytes_out += try tfq3.writeTfpnV4Shard(a, spath, cur_metas.items, cur_scales.items, cur_biases.items, cur_words.items);
                cur_metas.clearRetainingCapacity();
                cur_scales.clearRetainingCapacity();
                cur_biases.clearRetainingCapacity();
                cur_words.clearRetainingCapacity();
            }

            const sc_off_base: u32 = @intCast(cur_scales.items.len);
            const wd_off_base: u64 = @intCast(cur_words.items.len);
            try cur_scales.resize(a, cur_scales.items.len + sc_cnt);
            try cur_biases.resize(a, cur_biases.items.len + sc_cnt);
            try cur_words.resize(a, cur_words.items.len + wd_cnt);

            const elem_bytes: usize = if (tk.t.dtype == .f32) 4 else 2;
            const rows_per_chunk = @max(@as(usize, 1), @min(R, scratch_elems / C));
            const p_quant = pipe_quant[bits - 3].?;

            var r0: usize = 0;
            while (r0 < R) : (r0 += rows_per_chunk) {
                const sr = @min(rows_per_chunk, R - r0);
                const elems = sr * C;
                const n_blks = elems / tfq3.block_size;
                const n_wd = n_blks * bits;
                const src_off = r0 * C * elem_bytes;
                const src_len = elems * elem_bytes;

                if (tk.t.dtype == .f32) {
                    try ctx.upload(b_f32, 0, tk.t.bytes[src_off..][0..src_len]);
                } else {
                    try ctx.upload(b_raw, 0, tk.t.bytes[src_off..][0..src_len]);
                }

                const cb = ctx.beginCommandBuffer();
                var enc = cb.beginCompute();
                if (tk.t.dtype != .f32) {
                    const p_cast = if (tk.t.dtype == .bf16) pipe_cast[0].? else pipe_cast[1].?;
                    enc.setPipeline(p_cast);
                    enc.setBuffer(b_raw, 0, 0);
                    enc.setBuffer(b_f32, 0, 1);
                    enc.setU32Pair(@intCast(elems), 0, 2);
                    enc.dispatchGroups(kpack.ceilDiv(@intCast(elems), kpack.CAST_WG_SIZE), 1, 1);
                    enc.barrier();
                }

                const fwht_blocks: u32 = @intCast(elems / tfq3.fwht_size);
                enc.setPipeline(pipe_fwht);
                enc.setBuffer(b_f32, 0, 0);
                enc.setBuffer(b_rot, 0, 1);
                enc.setU32Pair(fwht_blocks, 0, 2);
                enc.dispatchGroups(fwht_blocks, 1, 1);
                enc.barrier();

                enc.setPipeline(p_quant);
                enc.setBuffer(b_rot, 0, 0);
                enc.setBuffer(b_out_w, 0, 1);
                enc.setBuffer(b_out_s, 0, 2);
                enc.setBuffer(b_out_bi, 0, 3);
                enc.setU32Pair(@intCast(C), @intCast(sr), 4);
                enc.dispatchGroups(kpack.ceilDiv(@intCast(n_blks), kpack.TFQ3_QUANT_WG_SIZE), 1, 1);
                enc.end();
                try cb.commit();
                try ctx.waitIdle();

                const sc_chunk_off = @as(usize, sc_off_base) + r0 * (C / tfq3.block_size);
                const wd_chunk_off = @as(usize, @intCast(wd_off_base)) + r0 * (C / tfq3.block_size) * bits;
                try ctx.download(b_out_s, 0, std.mem.sliceAsBytes(cur_scales.items[sc_chunk_off..][0..n_blks]));
                try ctx.download(b_out_bi, 0, std.mem.sliceAsBytes(cur_biases.items[sc_chunk_off..][0..n_blks]));
                try ctx.download(b_out_w, 0, std.mem.sliceAsBytes(cur_words.items[wd_chunk_off..][0..n_wd]));
            }

            const snr_db = sampleTensorSnrDb(
                tk.t,
                cur_scales.items[sc_off_base..][0..sc_cnt],
                cur_biases.items[sc_off_base..][0..sc_cnt],
                cur_words.items[@intCast(wd_off_base)..][0..wd_cnt],
                bits,
            );
            snr_sum += snr_db;
            snr_cnt += 1;

            var meta = tfq3.TfpnTensorMeta{
                .R = @intCast(R),
                .C = @intCast(C),
                .b_bits = bits,
                .sc_off = sc_off_base,
                .word_off = wd_off_base,
                .word_count = @intCast(wd_cnt),
                .snr_db = snr_db,
                .flags = tfq3.flag_fwht128,
            };
            const copy_len = @min(tk.canon_name.len, meta.name.len - 1);
            @memcpy(meta.name[0..copy_len], tk.canon_name[0..copy_len]);
            try cur_metas.append(a, meta);
            stats.tensors_tfq3 += 1;
        }

        if (cur_metas.items.len > 0) {
            stats.shards_written += 1;
            const sname = if (stats.shards_written == 1)
                try a.dupe(u8, "model_tfq3.tffpw")
            else
                try std.fmt.allocPrint(a, "model_tfq3-{d:0>5}.tffpw", .{stats.shards_written});
            defer a.free(sname);
            const spath = try std.fs.path.join(a, &.{ dst_dir, sname });
            defer a.free(spath);
            stats.bytes_out += try tfq3.writeTfpnV4Shard(a, spath, cur_metas.items, cur_scales.items, cur_biases.items, cur_words.items);
        }

        stats.mean_snr_db = if (snr_cnt > 0) snr_sum / @as(f64, @floatFromInt(snr_cnt)) else 0.0;
    }

    stats.tensors_residual = residuals.items.len;
    stats.bytes_out += try writeResiduals(a, dst_dir, residuals.items);

    // Copy config.json injecting TFQ3 quantization metadata if absent.
    {
        const src_cfg = try std.fs.path.join(a, &.{ src_dir, "config.json" });
        defer a.free(src_cfg);
        if (os.mapFile(a, src_cfg)) |cfg_raw| {
            defer os.unmapFile(cfg_raw);
            const dst_cfg = try std.fs.path.join(a, &.{ dst_dir, "config.json" });
            defer a.free(dst_cfg);
            if (std.mem.indexOf(u8, cfg_raw, "\"quantization\"") == null) {
                if (std.mem.lastIndexOfScalar(u8, cfg_raw, '}')) |close_pos| {
                    var new_cfg: std.ArrayList(u8) = .empty;
                    defer new_cfg.deinit(a);
                    try new_cfg.appendSlice(a, std.mem.trimEnd(u8, cfg_raw[0..close_pos], " \t\r\n"));
                    const q_block = try std.fmt.allocPrint(a, ",\n  \"quantization\": {{\n    \"mode\": \"tfq3\",\n    \"bits\": {d},\n    \"group_size\": {d}\n  }}\n}}\n", .{
                        profile.defaultBits(), tfq3.block_size,
                    });
                    defer a.free(q_block);
                    try new_cfg.appendSlice(a, q_block);
                    try os.writeFile(a, dst_cfg, new_cfg.items);
                } else {
                    try os.writeFile(a, dst_cfg, cfg_raw);
                }
            } else {
                try os.writeFile(a, dst_cfg, cfg_raw);
            }
        } else |_| {}
    }

    const aux_files = [_][]const u8{
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    };
    for (aux_files) |f| try copyFileIfExists(a, src_dir, dst_dir, f);

    stats.elapsed_ms = os.nowMs() - t0;
    return stats;
}

test "tfq3_convert host fwht128 orthonormality and bit packing snr" {
    var x: [128]f32 = undefined;
    var orig: [128]f32 = undefined;
    for (0..128) |i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 0.8 + @cos(@as(f32, @floatFromInt(i)) * 0.13) * 0.4;
        x[i] = v;
        orig[i] = v;
    }
    fwht128Host(&x);
    fwht128Host(&x);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(orig[i], x[i], 1e-4);
    }

    // Verify 3-bit, 4-bit, and 5-bit packing and extraction round-trip match extractBitsHost.
    inline for (.{ 3, 4, 5 }) |bits| {
        const max_q: u32 = (@as(u32, 1) << bits) - 1;
        var words: [bits]u32 = @splat(0);
        for (0..32) |i| {
            const q: u32 = @intCast((i * 5 + 1) % (max_q + 1));
            const bit_pos: usize = i * bits;
            const wi = bit_pos / 32;
            const sh: u5 = @intCast(bit_pos % 32);
            if (@as(usize, sh) + bits <= 32) {
                words[wi] |= q << sh;
            } else {
                const lo_bits: u5 = @intCast(32 - @as(usize, sh));
                const lo_mask: u32 = (@as(u32, 1) << lo_bits) - 1;
                words[wi] |= (q & lo_mask) << sh;
                words[wi + 1] |= q >> lo_bits;
            }
        }
        for (0..32) |i| {
            const expected: u32 = @intCast((i * 5 + 1) % (max_q + 1));
            try std.testing.expectEqual(expected, extractBitsHost(&words, bits, i));
        }
    }
}
