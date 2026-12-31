//! HorizonKV Qwen4 v2 session handoff exporter (meta.json, state.npz, .kv/.idx/.sbox) and atomic file helpers.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub fn keyToHex(key: [32]u8) [64]u8 {
    return std.fmt.bytesToHex(key, .lower);
}

pub fn parseHex32(hex_str: []const u8) ![32]u8 {
    if (hex_str.len != 64) return error.InvalidHexKey;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, hex_str) catch return error.InvalidHexKey;
    return out;
}

pub fn nowSeconds(io: Io) f64 {
    const ns = Io.Clock.real.now(io).toNanoseconds();
    return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(std.time.ns_per_s));
}

fn syncFilePath(a: Allocator, path: []const u8) void {
    if (comptime builtin.os.tag == .windows) return;
    const z = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(z);
    const fd = std.c.open(z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return;
    defer _ = std.c.close(fd);
    _ = std.c.fsync(fd);
}

pub fn atomicWriteFile(io: Io, a: Allocator, dst_path: []const u8, data: []const u8, seq: *u64) !void {
    const cwd = Io.Dir.cwd();
    if (std.fs.path.dirname(dst_path)) |parent| {
        try cwd.createDirPath(io, parent);
    }
    seq.* += 1;
    const tmp_path = try std.fmt.allocPrint(a, "{s}.tmp_{d}", .{ dst_path, seq.* });
    defer a.free(tmp_path);
    errdefer cwd.deleteFile(io, tmp_path) catch {};

    try cwd.writeFile(io, .{ .sub_path = tmp_path, .data = data });
    syncFilePath(a, tmp_path);
    try cwd.rename(tmp_path, cwd, dst_path, io);
    if (std.fs.path.dirname(dst_path)) |parent| {
        syncFilePath(a, parent);
    }
}

/// Byte-exact HorizonKV Qwen4 v2 session exporter matching `SESSION_FORMAT.md` and `hkv verify-handoff`.
pub const Qwen4HandoffExporter = struct {
    const FP16_MIN_POS: f64 = 6.103515625e-5; // 2^-14 = np.finfo(np.float16).tiny

    /// Outward-rounded FP16 scale matching `_fp16_scale_ceil` in `qwen4_hkv.py` and `radix.py`.
    pub fn fp16ScaleCeil(amax: f64) f16 {
        var h: f16 = @floatCast(@max(amax / 127.0, FP16_MIN_POS));
        var iter: usize = 0;
        while (iter < 4) : (iter += 1) {
            if (@as(f64, @floatCast(h)) * 127.0 >= amax) break;
            h = nextUpF16(h);
        }
        return h;
    }

    pub fn fp16Ceil(x: f64) f16 {
        var h: f16 = @floatCast(x);
        if (@as(f64, @floatCast(h)) < x) h = nextUpF16(h);
        return h;
    }

    fn nextUpF16(h: f16) f16 {
        const bits: u16 = @bitCast(h);
        if (bits == 0x7bff) return h; // max finite fp16 = 65504
        if (bits == 0x8000) return @bitCast(@as(u16, 1)); // -0.0 -> smallest positive subnormal
        if ((bits & 0x8000) == 0) return @bitCast(bits + 1);
        return @bitCast(bits - 1);
    }

    /// Pack `(N, Di)` fp16 QSA indexer keys into `N * (Di + 4)` byte `.xq` records matching `pack_xq_int8_index`.
    pub fn packXqIndex(keys_f16: []const f16, n_keys: usize, di: usize, out_buf: []u8) !void {
        const stride = di + 4;
        if (keys_f16.len < n_keys * di or out_buf.len < n_keys * stride) return error.BufferTooSmall;
        for (0..n_keys) |i| {
            const row = keys_f16[i * di .. (i + 1) * di];
            var amax: f64 = 0.0;
            for (row) |v| {
                const a = @abs(@as(f64, @floatCast(v)));
                if (a > amax) amax = a;
            }
            const scale = fp16ScaleCeil(amax);
            const s64: f64 = @floatCast(scale);
            const dst = out_buf[i * stride .. (i + 1) * stride];
            var err_sq: f64 = 0.0;
            for (row, 0..) |v, d| {
                const vf: f64 = @floatCast(v);
                const q = std.math.clamp(@round(vf / s64), -127.0, 127.0);
                const qi: i8 = @intFromFloat(q);
                dst[d] = @bitCast(qi);
                const diff = vf - @as(f64, @floatFromInt(qi)) * s64;
                err_sq += diff * diff;
            }
            const rho = fp16Ceil(@sqrt(err_sq));
            std.mem.writeInt(u16, dst[di..][0..2], @bitCast(scale), .little);
            std.mem.writeInt(u16, dst[di + 2 ..][0..2], @bitCast(rho), .little);
        }
    }

    /// Pack one Qwen4 `.kv` block (`2*G*r*D + 4*G*r` bytes): `[k_i8 | v_i8 | ks_f16 | vs_f16]`.
    pub fn packKvBlock(
        k_f32: []const f32,
        v_f32: []const f32,
        n_kv_heads: usize,
        compress_ratio: usize,
        head_dim: usize,
        out_buf: []u8,
    ) !void {
        const gr = n_kv_heads * compress_ratio;
        const grd = gr * head_dim;
        const rec_bytes = 2 * grd + 4 * gr;
        if (k_f32.len < grd or v_f32.len < grd or out_buf.len < rec_bytes) return error.BufferTooSmall;

        const k_dst = out_buf[0..grd];
        const v_dst = out_buf[grd .. 2 * grd];
        const ks_dst = out_buf[2 * grd .. 2 * grd + 2 * gr];
        const vs_dst = out_buf[2 * grd + 2 * gr .. rec_bytes];

        for (0..gr) |t| {
            var k_amax: f64 = 0.0;
            var v_amax: f64 = 0.0;
            for (0..head_dim) |d| {
                const ka = @abs(@as(f64, k_f32[t * head_dim + d]));
                const va = @abs(@as(f64, v_f32[t * head_dim + d]));
                if (ka > k_amax) k_amax = ka;
                if (va > v_amax) v_amax = va;
            }
            const ks = fp16ScaleCeil(k_amax);
            const vs = fp16ScaleCeil(v_amax);
            const ks64: f64 = @floatCast(ks);
            const vs64: f64 = @floatCast(vs);
            std.mem.writeInt(u16, ks_dst[t * 2 ..][0..2], @bitCast(ks), .little);
            std.mem.writeInt(u16, vs_dst[t * 2 ..][0..2], @bitCast(vs), .little);
            for (0..head_dim) |d| {
                const kq: i8 = @intFromFloat(std.math.clamp(@round(@as(f64, k_f32[t * head_dim + d]) / ks64), -127.0, 127.0));
                const vq: i8 = @intFromFloat(std.math.clamp(@round(@as(f64, v_f32[t * head_dim + d]) / vs64), -127.0, 127.0));
                k_dst[t * head_dim + d] = @bitCast(kq);
                v_dst[t * head_dim + d] = @bitCast(vq);
            }
        }
    }

    /// Pack one Qwen4 `.sbox` record (`2*Di + 4` bytes): `[bmin_i8 | bmax_i8 | bscale_f16 | pad_u16(0)]`.
    pub fn packSbox(idx_f16: []const f16, sbox_size: usize, idx_dim: usize, out_buf: []u8) !void {
        if (sbox_size == 0 or idx_dim == 0) return error.InvalidGeometry;
        if (idx_f16.len < sbox_size * idx_dim or out_buf.len < 2 * idx_dim + 4) return error.BufferTooSmall;

        var amax: f64 = 0.0;
        for (0..idx_dim) |d| {
            var lo_d: f64 = std.math.inf(f64);
            var hi_d: f64 = -std.math.inf(f64);
            for (0..sbox_size) |b| {
                const val: f64 = @floatCast(idx_f16[b * idx_dim + d]);
                if (val < lo_d) lo_d = val;
                if (val > hi_d) hi_d = val;
            }
            const m = @max(@abs(lo_d), @abs(hi_d));
            if (m > amax) amax = m;
        }
        const bscale = fp16ScaleCeil(amax);
        const s64: f64 = @floatCast(bscale);
        const s32: f32 = @floatCast(bscale);

        for (0..idx_dim) |d| {
            var lo_d: f64 = std.math.inf(f64);
            var hi_d: f64 = -std.math.inf(f64);
            for (0..sbox_size) |b| {
                const val: f64 = @floatCast(idx_f16[b * idx_dim + d]);
                if (val < lo_d) lo_d = val;
                if (val > hi_d) hi_d = val;
            }
            var qmin: i16 = @intFromFloat(std.math.clamp(@floor(lo_d / s64), -127.0, 127.0));
            var qmax: i16 = @intFromFloat(std.math.clamp(@ceil(hi_d / s64), -127.0, 127.0));
            if (@as(f32, @floatFromInt(qmin)) * s32 > @as(f32, @floatCast(lo_d)) and qmin > -127) qmin -= 1;
            if (@as(f32, @floatFromInt(qmax)) * s32 < @as(f32, @floatCast(hi_d)) and qmax < 127) qmax += 1;
            out_buf[d] = @bitCast(@as(i8, @intCast(qmin)));
            out_buf[idx_dim + d] = @bitCast(@as(i8, @intCast(qmax)));
        }
        std.mem.writeInt(u16, out_buf[2 * idx_dim ..][0..2], @bitCast(bscale), .little);
        std.mem.writeInt(u16, out_buf[2 * idx_dim + 2 ..][0..2], 0, .little);
    }

    pub const NpzArray = struct {
        name: []const u8,
        descr: []const u8, // e.g. "<f4", "<f2", "<i4"
        shape: []const usize,
        raw_bytes: []const u8,
    };

    /// Build a standard uncompressed ZIP `.npz` containing NumPy `.npy` v1.0 entries.
    pub fn buildNpzBytes(a: Allocator, arrays: []const NpzArray) ![]u8 {
        var zip: std.ArrayList(u8) = .empty;
        errdefer zip.deinit(a);

        const CentralEntry = struct {
            name: []u8,
            crc32: u32,
            size: u32,
            local_off: u32,
        };
        var central: std.ArrayList(CentralEntry) = .empty;
        defer {
            for (central.items) |ce| a.free(ce.name);
            central.deinit(a);
        }

        for (arrays) |arr| {
            const npy = try encodeNpyV1(a, arr.descr, arr.shape, arr.raw_bytes);
            defer a.free(npy);
            const fname = try std.fmt.allocPrint(a, "{s}.npy", .{arr.name});
            errdefer a.free(fname);

            const crc = std.hash.Crc32.hash(npy);
            const local_off: u32 = @intCast(zip.items.len);
            const npy_len: u32 = @intCast(npy.len);
            const fn_len: u16 = @intCast(fname.len);

            // Local file header (30 bytes + filename + data).
            var lfh: [30]u8 = undefined;
            std.mem.writeInt(u32, lfh[0..4], 0x04034b50, .little);
            std.mem.writeInt(u16, lfh[4..6], 20, .little);
            std.mem.writeInt(u16, lfh[6..8], 0, .little);
            std.mem.writeInt(u16, lfh[8..10], 0, .little);
            std.mem.writeInt(u16, lfh[10..12], 0, .little);
            std.mem.writeInt(u16, lfh[12..14], 0, .little);
            std.mem.writeInt(u32, lfh[14..18], crc, .little);
            std.mem.writeInt(u32, lfh[18..22], npy_len, .little);
            std.mem.writeInt(u32, lfh[22..26], npy_len, .little);
            std.mem.writeInt(u16, lfh[26..28], fn_len, .little);
            std.mem.writeInt(u16, lfh[28..30], 0, .little);
            try zip.appendSlice(a, &lfh);
            try zip.appendSlice(a, fname);
            try zip.appendSlice(a, npy);

            try central.append(a, .{
                .name = fname,
                .crc32 = crc,
                .size = npy_len,
                .local_off = local_off,
            });
        }

        const cd_off: u32 = @intCast(zip.items.len);
        for (central.items) |ce| {
            var cdh: [46]u8 = undefined;
            std.mem.writeInt(u32, cdh[0..4], 0x02014b50, .little);
            std.mem.writeInt(u16, cdh[4..6], 20, .little);
            std.mem.writeInt(u16, cdh[6..8], 20, .little);
            std.mem.writeInt(u16, cdh[8..10], 0, .little);
            std.mem.writeInt(u16, cdh[10..12], 0, .little);
            std.mem.writeInt(u16, cdh[12..14], 0, .little);
            std.mem.writeInt(u16, cdh[14..16], 0, .little);
            std.mem.writeInt(u32, cdh[16..20], ce.crc32, .little);
            std.mem.writeInt(u32, cdh[20..24], ce.size, .little);
            std.mem.writeInt(u32, cdh[24..28], ce.size, .little);
            std.mem.writeInt(u16, cdh[28..30], @intCast(ce.name.len), .little);
            std.mem.writeInt(u16, cdh[30..32], 0, .little);
            std.mem.writeInt(u16, cdh[32..34], 0, .little);
            std.mem.writeInt(u16, cdh[34..36], 0, .little);
            std.mem.writeInt(u16, cdh[36..38], 0, .little);
            std.mem.writeInt(u32, cdh[38..42], 0, .little);
            std.mem.writeInt(u32, cdh[42..46], ce.local_off, .little);
            try zip.appendSlice(a, &cdh);
            try zip.appendSlice(a, ce.name);
        }
        const cd_size: u32 = @as(u32, @intCast(zip.items.len)) - cd_off;

        var eocd: [22]u8 = undefined;
        std.mem.writeInt(u32, eocd[0..4], 0x06054b50, .little);
        std.mem.writeInt(u16, eocd[4..6], 0, .little);
        std.mem.writeInt(u16, eocd[6..8], 0, .little);
        std.mem.writeInt(u16, eocd[8..10], @intCast(central.items.len), .little);
        std.mem.writeInt(u16, eocd[10..12], @intCast(central.items.len), .little);
        std.mem.writeInt(u32, eocd[12..16], cd_size, .little);
        std.mem.writeInt(u32, eocd[16..20], cd_off, .little);
        std.mem.writeInt(u16, eocd[20..22], 0, .little);
        try zip.appendSlice(a, &eocd);

        return zip.toOwnedSlice(a);
    }

    fn encodeNpyV1(a: Allocator, descr: []const u8, shape: []const usize, raw_bytes: []const u8) ![]u8 {
        var hdr_dict: std.ArrayList(u8) = .empty;
        defer hdr_dict.deinit(a);
        try hdr_dict.print(a, "{{'descr': '{s}', 'fortran_order': False, 'shape': (", .{descr});
        for (shape, 0..) |dim, idx| {
            if (idx > 0) try hdr_dict.appendSlice(a, ", ");
            try hdr_dict.print(a, "{d}", .{dim});
        }
        if (shape.len == 1) try hdr_dict.append(a, ',');
        try hdr_dict.appendSlice(a, "), }");

        // Pad header so (10 + header_len) is a multiple of 64 bytes and ends with '\n'.
        const total_unpadded = 10 + hdr_dict.items.len + 1;
        const pad = (64 - (total_unpadded % 64)) % 64;
        try hdr_dict.appendNTimes(a, ' ', pad);
        try hdr_dict.append(a, '\n');

        var out = try a.alloc(u8, 10 + hdr_dict.items.len + raw_bytes.len);
        @memcpy(out[0..6], "\x93NUMPY");
        out[6] = 1;
        out[7] = 0;
        std.mem.writeInt(u16, out[8..10], @intCast(hdr_dict.items.len), .little);
        @memcpy(out[10 .. 10 + hdr_dict.items.len], hdr_dict.items);
        @memcpy(out[10 + hdr_dict.items.len ..], raw_bytes);
        return out;
    }

    pub const FullAttnLayerSpec = struct {
        layer_idx: u32,
        offset: u64,
        n_kv_heads: u32,
        head_dim: u32,
        idx_dim: u32,
        compress_ratio: u32 = 4,
        sbox_size: u32 = 64,
        hot_window: u32 = 128,
        refresh_interval: u32 = 16,
        async_prefetch: bool = false,
        exact_select: bool = false,
        kv_bytes: []const u8,
        idx_bytes: []const u8,
        sbox_bytes: []const u8,
        n_blocks: u64,
        n_sboxes: u64,
    };

    pub const LayerSpec = union(enum) {
        arrays_cache: u32,
        full_attn: FullAttnLayerSpec,
    };

    pub const SessionSpec = struct {
        gen_id: []const u8 = "tf0001",
        model_hash: [32]u8,
        layers: []const LayerSpec,
        state_arrays: []const NpzArray,
    };

    /// Atomically export a HorizonKV Qwen4 v2 session directory readable by `hkv verify-handoff`.
    pub fn exportSession(gpa: Allocator, io: Io, session_dir: []const u8, spec: SessionSpec) !void {
        var seq: u64 = 0;
        const gen_dir_name = try std.fmt.allocPrint(gpa, "gen_{s}", .{spec.gen_id});
        defer gpa.free(gen_dir_name);
        const gen_dir_abs = try std.fs.path.join(gpa, &.{ session_dir, gen_dir_name });
        defer gpa.free(gen_dir_abs);
        try Io.Dir.cwd().createDirPath(io, gen_dir_abs);

        // Write gen_<id>/state.npz and compute its SHA-256.
        const npz_bytes = try buildNpzBytes(gpa, spec.state_arrays);
        defer gpa.free(npz_bytes);
        const state_rel = try std.fmt.allocPrint(gpa, "{s}/state.npz", .{gen_dir_name});
        defer gpa.free(state_rel);
        const state_abs = try std.fs.path.join(gpa, &.{ session_dir, state_rel });
        defer gpa.free(state_abs);
        try atomicWriteFile(io, gpa, state_abs, npz_bytes, &seq);

        var state_sha: [32]u8 = undefined;
        Sha256.hash(npz_bytes, &state_sha, .{});
        const state_sha_hex = keyToHex(state_sha);
        const model_hex = keyToHex(spec.model_hash);

        // Write cold .kv, .idx, .sbox files for every full-attention layer and build meta.json.
        var meta: std.ArrayList(u8) = .empty;
        defer meta.deinit(gpa);
        try meta.print(
            gpa,
            "{{\"encryption\":null,\"format\":\"horizonkv_qwen4_session\",\"format_version\":2,\"model_fingerprint\":{{\"sha256\":\"{s}\"}},\"model_hash\":\"{s}\",\"state_file\":\"{s}\",\"state_sha256\":\"{s}\",\"version\":2,\"layers\":[",
            .{ model_hex, model_hex, state_rel, state_sha_hex },
        );

        var first = true;
        for (spec.layers) |layer| {
            if (!first) try meta.append(gpa, ',');
            first = false;
            switch (layer) {
                .arrays_cache => |li| {
                    try meta.print(gpa, "{{\"layer_idx\":{d},\"type\":\"arrays_cache\"}}", .{li});
                },
                .full_attn => |fl| {
                    const rel_prefix = try std.fmt.allocPrint(gpa, "{s}/L{d:0>2}", .{ gen_dir_name, fl.layer_idx });
                    defer gpa.free(rel_prefix);

                    const kv_abs = try std.fmt.allocPrint(gpa, "{s}/{s}.kv", .{ session_dir, rel_prefix });
                    defer gpa.free(kv_abs);
                    const idx_abs = try std.fmt.allocPrint(gpa, "{s}/{s}.idx", .{ session_dir, rel_prefix });
                    defer gpa.free(idx_abs);
                    const sbox_abs = try std.fmt.allocPrint(gpa, "{s}/{s}.sbox", .{ session_dir, rel_prefix });
                    defer gpa.free(sbox_abs);

                    try atomicWriteFile(io, gpa, kv_abs, fl.kv_bytes, &seq);
                    try atomicWriteFile(io, gpa, idx_abs, fl.idx_bytes, &seq);
                    try atomicWriteFile(io, gpa, sbox_abs, fl.sbox_bytes, &seq);

                    try meta.print(
                        gpa,
                        "{{\"async_prefetch\":{s},\"compress_ratio\":{d},\"exact_select\":{s},\"flush_phase\":0,\"head_dim\":{d},\"hot_window\":{d},\"idx_dim\":{d},\"layer_idx\":{d},\"n_blocks\":{d},\"n_kv_heads\":{d},\"n_sboxes\":{d},\"offset\":{d},\"refresh_interval\":{d},\"refresh_phase\":0,\"rel_disk_prefix\":\"{s}\",\"sbox_size\":{d},\"type\":\"hkv_full_attn\"}}",
                        .{
                            if (fl.async_prefetch) "true" else "false",
                            fl.compress_ratio,
                            if (fl.exact_select) "true" else "false",
                            fl.head_dim,
                            fl.hot_window,
                            fl.idx_dim,
                            fl.layer_idx,
                            fl.n_blocks,
                            fl.n_kv_heads,
                            fl.n_sboxes,
                            fl.offset,
                            fl.refresh_interval,
                            rel_prefix,
                            fl.sbox_size,
                        },
                    );
                },
            }
        }
        try meta.appendSlice(gpa, "]}\n");

        const meta_abs = try std.fs.path.join(gpa, &.{ session_dir, "meta.json" });
        defer gpa.free(meta_abs);
        try atomicWriteFile(io, gpa, meta_abs, meta.items, &seq);
    }
};
