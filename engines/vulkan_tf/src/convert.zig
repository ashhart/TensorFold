// Cross-platform multi-threaded CPU BF16/FP16/F32 to MLX affine 4-bit/8-bit safetensors converter.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const st = @import("safetensors.zig");

const is_windows = builtin.os.tag == .windows;

pub const ConvertOptions = struct {
    bits: usize = 4,
    group_size: usize = 64,
    keep_vision: bool = true,
};

pub const ConvertStats = struct {
    tensors_in: usize = 0,
    tensors_quantized: usize = 0,
    tensors_out: usize = 0,
    bytes_in: usize = 0,
    bytes_out: usize = 0,
    elapsed_ms: f64 = 0.0,
};

const OutTensor = struct {
    name: []u8,
    dtype_str: []const u8,
    shape: [6]usize = @splat(0),
    rank: usize = 0,
    data: []u8,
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

inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn readElemF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => f16ToF32(t.asSlice(u16)[idx]),
        .f32 => t.asSlice(f32)[idx],
        else => 0.0,
    };
}

const RowQuantJob = struct {
    t: st.Tensor,
    rows: usize,
    cols: usize,
    groups: usize,
    gs: usize,
    bits: usize,
    words_per_row: usize,
    dst_words: [*]u32,
    dst_scales: [*]u16,
    dst_biases: [*]u16,
    next_row: std.atomic.Value(usize),
};

fn quantizeOneRow(job: *const RowQuantJob, row_idx: usize) void {
    const gs = job.gs;
    const groups = job.groups;
    const cols = job.cols;
    const bits = job.bits;
    const max_q: f32 = @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);
    const chunks_per_g = gs / 32;
    const base_in = row_idx * cols;
    const dst_w = job.dst_words + row_idx * job.words_per_row;
    @memset(dst_w[0..job.words_per_row], 0);
    const dst_s = job.dst_scales + row_idx * groups;
    const dst_b = job.dst_biases + row_idx * groups;

    for (0..groups) |g| {
        const g_in = base_in + g * gs;
        var vmin: f32 = std.math.inf(f32);
        var vmax: f32 = -std.math.inf(f32);
        for (0..gs) |i| {
            const v = readElemF32(job.t, g_in + i);
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        const span = vmax - vmin;
        const scale: f32 = if (span > 1e-12) span / max_q else 0.0;
        const s_bf = f32ToBf16(scale);
        const b_bf = f32ToBf16(vmin);
        const s_f = bf16ToF32(s_bf);
        const b_f = bf16ToF32(b_bf);
        const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;

        for (0..chunks_per_g) |ci| {
            const c_idx = g * chunks_per_g + ci;
            const w_chunk = dst_w + c_idx * bits;
            for (0..32) |lane| {
                const v = readElemF32(job.t, g_in + ci * 32 + lane);
                const q: u32 = @intFromFloat(@round(std.math.clamp((v - b_f) * inv_s, 0.0, max_q)));
                const bit_off = lane * bits;
                const wi = bit_off >> 5;
                const sh: u5 = @intCast(bit_off & 31);
                w_chunk[wi] |= q << sh;
                if (@as(usize, sh) + bits > 32) {
                    const rsh: u5 = @intCast(32 - @as(usize, sh));
                    w_chunk[wi + 1] |= q >> rsh;
                }
            }
        }
        dst_s[g] = s_bf;
        dst_b[g] = b_bf;
    }
}

fn quantWorkerMain(job: *RowQuantJob) void {
    const chunk_rows: usize = 16;
    while (true) {
        const start = job.next_row.fetchAdd(chunk_rows, .monotonic);
        if (start >= job.rows) break;
        const end = @min(start + chunk_rows, job.rows);
        for (start..end) |r| quantizeOneRow(job, r);
    }
}

fn runParallelQuant(job: *RowQuantJob, max_threads: usize) void {
    const n_threads = @min(max_threads, (job.rows + 31) / 32);
    if (n_threads <= 1) {
        quantWorkerMain(job);
        return;
    }

    var threads: [31]?std.Thread = @splat(null);
    const spawn_cnt = @min(n_threads - 1, threads.len);
    for (0..spawn_cnt) |ti| {
        threads[ti] = std.Thread.spawn(.{}, quantWorkerMain, .{job}) catch null;
    }
    quantWorkerMain(job);
    for (0..spawn_cnt) |ti| {
        if (threads[ti]) |th| th.join();
    }
}

fn shouldQuantize(name: []const u8, t: st.Tensor, gs: usize) bool {
    if (t.dtype != .bf16 and t.dtype != .f16 and t.dtype != .f32) return false;
    if (t.rank < 2) return false;
    const last_dim = t.shape[t.rank - 1];
    if (last_dim == 0 or (last_dim % gs) != 0) return false;
    if (!std.mem.endsWith(u8, name, ".weight")) return false;
    if (std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "vision_tower.")) return false;
    if (std.mem.indexOf(u8, name, "conv1d") != null) return false;
    if (std.mem.indexOf(u8, name, "norm") != null) return false;
    if (std.mem.endsWith(u8, name, ".gate.weight")) return false;
    return true;
}

fn isZeroCenteredQwenNorm(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".input_layernorm.weight") or
        std.mem.endsWith(u8, name, ".post_attention_layernorm.weight") or
        std.mem.endsWith(u8, name, "model.norm.weight") or
        std.mem.endsWith(u8, name, ".q_norm.weight") or
        std.mem.endsWith(u8, name, ".k_norm.weight");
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

fn copyFileIfExists(a: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8, fname: []const u8) !void {
    const src_p = try std.fs.path.join(a, &.{ src_dir, fname });
    defer a.free(src_p);
    const bytes = os.mapFile(a, src_p) catch return;
    defer os.unmapFile(bytes);
    const dst_p = try std.fs.path.join(a, &.{ dst_dir, fname });
    defer a.free(dst_p);
    try os.writeFile(a, dst_p, bytes);
}

fn writeSafetensorsShard(a: std.mem.Allocator, path: []const u8, tensors: []const OutTensor) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.appendSlice(a, "{\"__metadata__\":{\"format\":\"mlx_tf\"}");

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
}

// Convert HuggingFace BF16/FP16/F32 safetensors to MLX-compatible affine 4-bit/8-bit safetensors.
pub fn convertToAffine(a: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8, bits: usize, group_size: usize) !void {
    _ = try convertModel(a, src_dir, dst_dir, .{ .bits = bits, .group_size = group_size });
}

pub fn convertModel(a: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8, opts: ConvertOptions) !ConvertStats {
    const valid_bits = (opts.bits == 2 or opts.bits == 3 or opts.bits == 4 or opts.bits == 5 or opts.bits == 6 or opts.bits == 8);
    const valid_gs = (opts.group_size == 32 or opts.group_size == 64 or opts.group_size == 128);
    if (!valid_bits or !valid_gs) return error.UnsupportedQuantConfig;

    const t0 = os.nowMs();
    os.ensureDir(a, dst_dir);

    var ckpt = try st.Checkpoint.openDir(a, src_dir);
    defer ckpt.close();

    // Detect raw HF Qwen3.5/3.8 format (unsanitized [C, 1, 4] conv1d and zero-centered RMSNorms).
    var shift_qwen_norms = false;
    {
        var it = ckpt.tensors.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            const t = e.value_ptr.*;
            if (std.mem.indexOf(u8, k, "conv1d.weight") != null and t.rank == 3 and t.shape[2] != 1) {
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

    var out_tensors: std.ArrayList(OutTensor) = .empty;
    defer {
        for (out_tensors.items) |ot| {
            a.free(ot.name);
            a.free(ot.data);
        }
        out_tensors.deinit(a);
    }

    const cpu_count = std.Thread.getCpuCount() catch 4;
    const max_threads = @min(@max(cpu_count, 1), 32);
    var stats = ConvertStats{};

    for (keys.items) |raw_key| {
        if (std.mem.indexOf(u8, raw_key, "mtp.") != null) continue;
        if (!opts.keep_vision and (std.mem.startsWith(u8, raw_key, "model.visual.") or std.mem.startsWith(u8, raw_key, "vision_tower."))) {
            continue;
        }

        const t = ckpt.tensors.get(raw_key).?;
        stats.tensors_in += 1;
        stats.bytes_in += t.bytes.len;

        const norm_key = if (std.mem.startsWith(u8, raw_key, "model.language_model."))
            try std.fmt.allocPrint(a, "language_model.model.{s}", .{raw_key["model.language_model.".len..]})
        else
            try a.dupe(u8, raw_key);

        if (shouldQuantize(norm_key, t, opts.group_size)) {
            defer a.free(norm_key);
            const base = norm_key[0 .. norm_key.len - ".weight".len];
            const cols = t.shape[t.rank - 1];
            const total_elems = t.elemCount();
            const rows = total_elems / cols;
            const groups = cols / opts.group_size;
            const words_per_row = (cols / 32) * opts.bits;

            const codes_buf = try a.alloc(u8, rows * words_per_row * 4);
            errdefer a.free(codes_buf);
            const scales_buf = try a.alloc(u8, rows * groups * 2);
            errdefer a.free(scales_buf);
            const biases_buf = try a.alloc(u8, rows * groups * 2);
            errdefer a.free(biases_buf);

            var job = RowQuantJob{
                .t = t,
                .rows = rows,
                .cols = cols,
                .groups = groups,
                .gs = opts.group_size,
                .bits = opts.bits,
                .words_per_row = words_per_row,
                .dst_words = @ptrCast(@alignCast(codes_buf.ptr)),
                .dst_scales = @ptrCast(@alignCast(scales_buf.ptr)),
                .dst_biases = @ptrCast(@alignCast(biases_buf.ptr)),
                .next_row = std.atomic.Value(usize).init(0),
            };
            runParallelQuant(&job, max_threads);

            var w_shape = t.shape;
            w_shape[t.rank - 1] = words_per_row;
            var sb_shape = t.shape;
            sb_shape[t.rank - 1] = groups;

            try out_tensors.append(a, .{
                .name = try std.fmt.allocPrint(a, "{s}.weight", .{base}),
                .dtype_str = "U32",
                .shape = w_shape,
                .rank = t.rank,
                .data = codes_buf,
            });
            try out_tensors.append(a, .{
                .name = try std.fmt.allocPrint(a, "{s}.scales", .{base}),
                .dtype_str = "BF16",
                .shape = sb_shape,
                .rank = t.rank,
                .data = scales_buf,
            });
            try out_tensors.append(a, .{
                .name = try std.fmt.allocPrint(a, "{s}.biases", .{base}),
                .dtype_str = "BF16",
                .shape = sb_shape,
                .rank = t.rank,
                .data = biases_buf,
            });
            stats.tensors_quantized += 1;
            stats.bytes_out += codes_buf.len + scales_buf.len + biases_buf.len;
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
                try out_tensors.append(a, .{
                    .name = norm_key,
                    .dtype_str = "BF16",
                    .shape = shape,
                    .rank = t.rank,
                    .data = buf,
                });
                stats.bytes_out += buf.len;
            } else {
                const buf = try a.dupe(u8, t.bytes);
                try out_tensors.append(a, .{
                    .name = norm_key,
                    .dtype_str = dtypeName(t.dtype),
                    .shape = shape,
                    .rank = t.rank,
                    .data = buf,
                });
                stats.bytes_out += buf.len;
            }
        }
    }
    stats.tensors_out = out_tensors.items.len;

    const max_shard_bytes: usize = 4 * 1024 * 1024 * 1024;
    if (stats.bytes_out <= max_shard_bytes) {
        const out_path = try std.fs.path.join(a, &.{ dst_dir, "model.safetensors" });
        defer a.free(out_path);
        try writeSafetensorsShard(a, out_path, out_tensors.items);
    } else {
        var shard_ranges: std.ArrayList(struct { s: usize, e: usize }) = .empty;
        defer shard_ranges.deinit(a);
        var s_idx: usize = 0;
        while (s_idx < out_tensors.items.len) {
            var cur_bytes: usize = 0;
            var e_idx = s_idx;
            while (e_idx < out_tensors.items.len) {
                const sz = out_tensors.items[e_idx].data.len;
                if (e_idx > s_idx and cur_bytes + sz > max_shard_bytes) break;
                cur_bytes += sz;
                e_idx += 1;
            }
            try shard_ranges.append(a, .{ .s = s_idx, .e = e_idx });
            s_idx = e_idx;
        }
        const n_shards = shard_ranges.items.len;
        var idx_json: std.ArrayList(u8) = .empty;
        defer idx_json.deinit(a);
        try idx_json.appendSlice(a, "{\"metadata\":{\"format\":\"mlx_tf\"},\"weight_map\":{");
        var first_entry = true;
        for (shard_ranges.items, 0..) |rng, si| {
            const fname = try std.fmt.allocPrint(a, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ si + 1, n_shards });
            defer a.free(fname);
            const fpath = try std.fs.path.join(a, &.{ dst_dir, fname });
            defer a.free(fpath);
            try writeSafetensorsShard(a, fpath, out_tensors.items[rng.s..rng.e]);
            for (out_tensors.items[rng.s..rng.e]) |ot| {
                if (!first_entry) try idx_json.append(a, ',');
                first_entry = false;
                const entry = try std.fmt.allocPrint(a, "\"{s}\":\"{s}\"", .{ ot.name, fname });
                defer a.free(entry);
                try idx_json.appendSlice(a, entry);
            }
        }
        try idx_json.appendSlice(a, "}}\n");
        const idx_path = try std.fs.path.join(a, &.{ dst_dir, "model.safetensors.index.json" });
        defer a.free(idx_path);
        try os.writeFile(a, idx_path, idx_json.items);
    }

    // Write config.json injecting affine quantization metadata when not already present.
    {
        const src_cfg_path = try std.fs.path.join(a, &.{ src_dir, "config.json" });
        defer a.free(src_cfg_path);
        if (os.mapFile(a, src_cfg_path)) |cfg_raw| {
            defer os.unmapFile(cfg_raw);
            const dst_cfg_path = try std.fs.path.join(a, &.{ dst_dir, "config.json" });
            defer a.free(dst_cfg_path);
            if (std.mem.indexOf(u8, cfg_raw, "\"quantization\"") != null) {
                try os.writeFile(a, dst_cfg_path, cfg_raw);
            } else if (std.mem.lastIndexOfScalar(u8, cfg_raw, '}')) |close_pos| {
                var new_cfg: std.ArrayList(u8) = .empty;
                defer new_cfg.deinit(a);
                try new_cfg.appendSlice(a, std.mem.trimEnd(u8, cfg_raw[0..close_pos], " \t\r\n"));
                const q_block = try std.fmt.allocPrint(a, ",\n  \"quantization\": {{\n    \"group_size\": {d},\n    \"bits\": {d},\n    \"mode\": \"affine\"\n  }}\n}}\n", .{
                    opts.group_size, opts.bits,
                });
                defer a.free(q_block);
                try new_cfg.appendSlice(a, q_block);
                try os.writeFile(a, dst_cfg_path, new_cfg.items);
            } else {
                try os.writeFile(a, dst_cfg_path, cfg_raw);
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

test "affine converter end-to-end 4-bit and 8-bit round-trip" {
    const a = std.testing.allocator;
    const src_dir = "/tmp/vktf_convert_test_src";
    const dst4 = "/tmp/vktf_convert_test_q4";
    const dst8 = "/tmp/vktf_convert_test_q8";
    os.ensureDir(a, src_dir);

    const rows: usize = 64;
    const cols: usize = 256;
    const w_f32 = try a.alloc(f32, rows * cols);
    defer a.free(w_f32);
    for (w_f32, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i)) * 0.11) * 1.5 - 0.25;
    }
    const norm_bf16 = try a.alloc(u16, cols);
    defer a.free(norm_bf16);
    for (norm_bf16) |*n| n.* = f32ToBf16(1.0);

    const src_tensors = [_]OutTensor{
        .{
            .name = try a.dupe(u8, "model.layers.0.self_attn.q_proj.weight"),
            .dtype_str = "F32",
            .shape = .{ rows, cols, 0, 0, 0, 0 },
            .rank = 2,
            .data = try a.dupe(u8, std.mem.sliceAsBytes(w_f32)),
        },
        .{
            .name = try a.dupe(u8, "model.layers.0.input_layernorm.weight"),
            .dtype_str = "BF16",
            .shape = .{ cols, 0, 0, 0, 0, 0 },
            .rank = 1,
            .data = try a.dupe(u8, std.mem.sliceAsBytes(norm_bf16)),
        },
    };
    defer for (src_tensors) |ot| {
        a.free(ot.name);
        a.free(ot.data);
    };

    const src_st_path = try std.fs.path.join(a, &.{ src_dir, "model.safetensors" });
    defer a.free(src_st_path);
    try writeSafetensorsShard(a, src_st_path, &src_tensors);

    const src_cfg = try std.fs.path.join(a, &.{ src_dir, "config.json" });
    defer a.free(src_cfg);
    try os.writeFile(a, src_cfg, "{\"model_type\":\"qwen2\",\"hidden_size\":256}\n");

    const src_tok = try std.fs.path.join(a, &.{ src_dir, "tokenizer.json" });
    defer a.free(src_tok);
    try os.writeFile(a, src_tok, "{\"version\":\"1.0\"}\n");

    try convertToAffine(a, src_dir, dst4, 4, 64);
    try convertToAffine(a, src_dir, dst8, 8, 64);

    // Verify 4-bit quantized checkpoint dequantization error and metadata.
    {
        var ck4 = try st.Checkpoint.openDir(a, dst4);
        defer ck4.close();
        const wt = try ck4.get("model.layers.0.self_attn.q_proj.weight");
        const sc = try ck4.get("model.layers.0.self_attn.q_proj.scales");
        const bi = try ck4.get("model.layers.0.self_attn.q_proj.biases");
        try std.testing.expectEqual(st.DType.u32, wt.dtype);
        try std.testing.expectEqual(@as(usize, 32), wt.shape[1]);
        try std.testing.expectEqual(@as(usize, 4), sc.shape[1]);

        const words = wt.asSlice(u32);
        const scales = sc.asSlice(u16);
        const biases = bi.asSlice(u16);
        var max_err: f32 = 0.0;
        for (0..rows) |r| {
            for (0..cols) |c| {
                const w = words[r * 32 + c / 8];
                const q: f32 = @floatFromInt((w >> @intCast((c % 8) * 4)) & 0xF);
                const g = c / 64;
                const rec = q * bf16ToF32(scales[r * 4 + g]) + bf16ToF32(biases[r * 4 + g]);
                const err = @abs(rec - w_f32[r * cols + c]);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 0.15);

        const cfg_path = try std.fs.path.join(a, &.{ dst4, "config.json" });
        defer a.free(cfg_path);
        const cfg_bytes = try os.readFileAlloc(a, cfg_path);
        defer a.free(cfg_bytes);
        try std.testing.expect(std.mem.indexOf(u8, cfg_bytes, "\"bits\": 4") != null);
        try std.testing.expect(std.mem.indexOf(u8, cfg_bytes, "\"mode\": \"affine\"") != null);
    }

    // Verify 8-bit quantized checkpoint dequantization precision.
    {
        var ck8 = try st.Checkpoint.openDir(a, dst8);
        defer ck8.close();
        const wt = try ck8.get("model.layers.0.self_attn.q_proj.weight");
        const sc = try ck8.get("model.layers.0.self_attn.q_proj.scales");
        const bi = try ck8.get("model.layers.0.self_attn.q_proj.biases");
        try std.testing.expectEqual(@as(usize, 64), wt.shape[1]);

        const words = wt.asSlice(u32);
        const scales = sc.asSlice(u16);
        const biases = bi.asSlice(u16);
        var max_err: f32 = 0.0;
        for (0..rows) |r| {
            for (0..cols) |c| {
                const w = words[r * 64 + c / 4];
                const q: f32 = @floatFromInt((w >> @intCast((c % 4) * 8)) & 0xFF);
                const g = c / 64;
                const rec = q * bf16ToF32(scales[r * 4 + g]) + bf16ToF32(biases[r * 4 + g]);
                const err = @abs(rec - w_f32[r * cols + c]);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 0.02);
    }
}
