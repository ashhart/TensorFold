// Pure-Zig cross-platform image decoder (PNG, BMP, TGA, PPM/PGM), bilinear resizer, and VLM patch packer.
const std = @import("std");
const os = @import("os.zig");

pub const Error = error{
    InvalidDataUri,
    UnsupportedFormat,
    InvalidImage,
    InvalidPng,
    InvalidDeflate,
    InvalidBmp,
    InvalidTga,
    InvalidPnm,
    OutOfMemory,
};

pub const RgbImage = struct {
    width: u32,
    height: u32,
    pixels: []u8,

    pub fn deinit(self: RgbImage, a: std.mem.Allocator) void {
        a.free(self.pixels);
    }
};

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

inline fn compositeAlphaWhite(c: u8, alpha: u8) u8 {
    if (alpha == 255) return c;
    if (alpha == 0) return 255;
    const a32: u32 = alpha;
    const num: u32 = @as(u32, c) * a32 + 255 * (255 - a32) + 127;
    return @intCast(num / 255);
}

// Load raw image bytes from a local path, file:// URI, or data:image/...;base64,... URI.
pub fn loadImageSource(a: std.mem.Allocator, source: []const u8) ![]u8 {
    if (std.mem.startsWith(u8, source, "data:")) {
        const comma = std.mem.indexOfScalar(u8, source, ',') orelse return error.InvalidDataUri;
        const b64 = source[comma + 1 ..];
        var clean: std.ArrayList(u8) = .empty;
        defer clean.deinit(a);
        try clean.ensureTotalCapacity(a, b64.len);
        var url_safe = false;
        for (b64) |ch| {
            if (ch == '\n' or ch == '\r' or ch == ' ' or ch == '\t') continue;
            if (ch == '-' or ch == '_') url_safe = true;
            try clean.append(a, ch);
        }
        if (url_safe) {
            const dec_len = std.base64.url_safe.Decoder.calcSizeForSlice(clean.items) catch return error.InvalidDataUri;
            const out = try a.alloc(u8, dec_len);
            errdefer a.free(out);
            std.base64.url_safe.Decoder.decode(out, clean.items) catch return error.InvalidDataUri;
            return out;
        }
        const dec_len = std.base64.standard.Decoder.calcSizeForSlice(clean.items) catch return error.InvalidDataUri;
        const out = try a.alloc(u8, dec_len);
        errdefer a.free(out);
        std.base64.standard.Decoder.decode(out, clean.items) catch return error.InvalidDataUri;
        return out;
    }
    const path = if (std.mem.startsWith(u8, source, "file://")) source["file://".len..] else source;
    return try os.readFileAlloc(a, path);
}

const png_sig = [8]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };

fn isPng(bytes: []const u8) bool {
    return bytes.len >= 24 and std.mem.eql(u8, bytes[0..8], &png_sig);
}

fn isBmp(bytes: []const u8) bool {
    return bytes.len >= 26 and bytes[0] == 'B' and bytes[1] == 'M';
}

fn isPnm(bytes: []const u8) bool {
    if (bytes.len < 4 or bytes[0] != 'P') return false;
    const c = bytes[1];
    const sep = bytes[2];
    const ok_magic = (c == '2' or c == '3' or c == '5' or c == '6');
    const ok_sep = (sep == ' ' or sep == '\n' or sep == '\r' or sep == '\t' or sep == '#');
    return ok_magic and ok_sep;
}

fn isTga(bytes: []const u8) bool {
    if (bytes.len < 18) return false;
    const cmap_type = bytes[1];
    const img_type = bytes[2];
    if (cmap_type > 1) return false;
    const valid_type = (img_type == 1 or img_type == 2 or img_type == 3 or img_type == 9 or img_type == 10 or img_type == 11);
    if (!valid_type) return false;
    const w = std.mem.readInt(u16, bytes[12..14], .little);
    const h = std.mem.readInt(u16, bytes[14..16], .little);
    const bpp = bytes[16];
    const valid_bpp = (bpp == 8 or bpp == 16 or bpp == 24 or bpp == 32);
    return w > 0 and h > 0 and valid_bpp;
}

// Query original (width, height) from PNG, BMP, PPM/PGM, or TGA headers.
pub fn probeImageSize(bytes: []const u8) ![2]u32 {
    if (isPng(bytes)) {
        if (!std.mem.eql(u8, bytes[12..16], "IHDR")) return error.InvalidPng;
        const w = std.mem.readInt(u32, bytes[16..20], .big);
        const h = std.mem.readInt(u32, bytes[20..24], .big);
        if (w == 0 or h == 0) return error.InvalidPng;
        return .{ w, h };
    }
    if (isBmp(bytes)) {
        const w_i = std.mem.readInt(i32, bytes[18..22], .little);
        const h_i = std.mem.readInt(i32, bytes[22..26], .little);
        if (w_i <= 0 or h_i == 0) return error.InvalidBmp;
        const h_abs: u32 = @intCast(if (h_i < 0) -@as(i64, h_i) else @as(i64, h_i));
        return .{ @intCast(w_i), h_abs };
    }
    if (isPnm(bytes)) {
        var pos: usize = 2;
        const w = try parsePnmUint(bytes, &pos);
        const h = try parsePnmUint(bytes, &pos);
        if (w == 0 or h == 0) return error.InvalidPnm;
        return .{ w, h };
    }
    if (isTga(bytes)) {
        const w: u32 = std.mem.readInt(u16, bytes[12..14], .little);
        const h: u32 = std.mem.readInt(u16, bytes[14..16], .little);
        return .{ w, h };
    }
    return error.UnsupportedFormat;
}

// Decode PNG, BMP, PPM/PGM, or TGA bytes into packed RGB u8 image.
pub fn decode(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    if (isPng(bytes)) return decodePng(a, bytes);
    if (isBmp(bytes)) return decodeBmp(a, bytes);
    if (isPnm(bytes)) return decodePnm(a, bytes);
    if (isTga(bytes)) return decodeTga(a, bytes);
    return error.UnsupportedFormat;
}

// Decode encoded image bytes and optionally resize with bilinear interpolation (0 keeps original dim).
pub fn decodeAndResize(a: std.mem.Allocator, bytes: []const u8, target_w: u32, target_h: u32) !RgbImage {
    const raw = try decode(a, bytes);
    const w = if (target_w > 0) target_w else raw.width;
    const h = if (target_h > 0) target_h else raw.height;
    if (w == raw.width and h == raw.height) return raw;
    defer raw.deinit(a);
    return resizeBilinear(a, raw, w, h);
}

// Bilinear image resize with center-aligned pixel coordinates and box filtering for heavy downscale.
pub fn resizeBilinear(a: std.mem.Allocator, src: RgbImage, dst_w: u32, dst_h: u32) !RgbImage {
    if (dst_w == 0 or dst_h == 0 or src.width == 0 or src.height == 0) return error.InvalidImage;
    const out_len = std.math.mul(usize, @as(usize, dst_w) * dst_h, 3) catch return error.InvalidImage;
    const out = try a.alloc(u8, out_len);
    errdefer a.free(out);

    const sw_f: f64 = @floatFromInt(src.width);
    const sh_f: f64 = @floatFromInt(src.height);
    const dw_f: f64 = @floatFromInt(dst_w);
    const dh_f: f64 = @floatFromInt(dst_h);
    const scale_x = sw_f / dw_f;
    const scale_y = sh_f / dh_f;

    if (scale_x >= 2.0 and scale_y >= 2.0) {
        for (0..dst_h) |dy| {
            const y0_f = @as(f64, @floatFromInt(dy)) * scale_y;
            const y1_f = @min(sh_f, @as(f64, @floatFromInt(dy + 1)) * scale_y);
            const y0: usize = @intFromFloat(@floor(y0_f));
            const y1: usize = @max(y0 + 1, @min(@as(usize, src.height), @as(usize, @intFromFloat(@ceil(y1_f)))));
            for (0..dst_w) |dx| {
                const x0_f = @as(f64, @floatFromInt(dx)) * scale_x;
                const x1_f = @min(sw_f, @as(f64, @floatFromInt(dx + 1)) * scale_x);
                const x0: usize = @intFromFloat(@floor(x0_f));
                const x1: usize = @max(x0 + 1, @min(@as(usize, src.width), @as(usize, @intFromFloat(@ceil(x1_f)))));
                var sum = [3]f64{ 0.0, 0.0, 0.0 };
                var w_sum: f64 = 0.0;
                for (y0..y1) |sy| {
                    const wy = @min(@as(f64, @floatFromInt(sy + 1)), y1_f) - @max(@as(f64, @floatFromInt(sy)), y0_f);
                    for (x0..x1) |sx| {
                        const wx = @min(@as(f64, @floatFromInt(sx + 1)), x1_f) - @max(@as(f64, @floatFromInt(sx)), x0_f);
                        const wt = wx * wy;
                        const off = (sy * src.width + sx) * 3;
                        sum[0] += @as(f64, @floatFromInt(src.pixels[off + 0])) * wt;
                        sum[1] += @as(f64, @floatFromInt(src.pixels[off + 1])) * wt;
                        sum[2] += @as(f64, @floatFromInt(src.pixels[off + 2])) * wt;
                        w_sum += wt;
                    }
                }
                const inv_w = if (w_sum > 0.0) 1.0 / w_sum else 0.0;
                const d_off = (dy * dst_w + dx) * 3;
                for (0..3) |c| {
                    const v = std.math.clamp(@round(sum[c] * inv_w), 0.0, 255.0);
                    out[d_off + c] = @intFromFloat(v);
                }
            }
        }
        return .{ .width = dst_w, .height = dst_h, .pixels = out };
    }

    const max_sx = src.width - 1;
    const max_sy = src.height - 1;
    for (0..dst_h) |dy| {
        const sy_raw = (@as(f64, @floatFromInt(dy)) + 0.5) * scale_y - 0.5;
        const sy_c = std.math.clamp(sy_raw, 0.0, @as(f64, @floatFromInt(max_sy)));
        const y0: usize = @intFromFloat(@floor(sy_c));
        const y1: usize = @min(y0 + 1, max_sy);
        const fy: f32 = @floatCast(sy_c - @as(f64, @floatFromInt(y0)));
        const iy: f32 = 1.0 - fy;

        for (0..dst_w) |dx| {
            const sx_raw = (@as(f64, @floatFromInt(dx)) + 0.5) * scale_x - 0.5;
            const sx_c = std.math.clamp(sx_raw, 0.0, @as(f64, @floatFromInt(max_sx)));
            const x0: usize = @intFromFloat(@floor(sx_c));
            const x1: usize = @min(x0 + 1, max_sx);
            const fx: f32 = @floatCast(sx_c - @as(f64, @floatFromInt(x0)));
            const ix: f32 = 1.0 - fx;

            const w00 = ix * iy;
            const w01 = fx * iy;
            const w10 = ix * fy;
            const w11 = fx * fy;

            const o00 = (y0 * src.width + x0) * 3;
            const o01 = (y0 * src.width + x1) * 3;
            const o10 = (y1 * src.width + x0) * 3;
            const o11 = (y1 * src.width + x1) * 3;
            const d_off = (dy * dst_w + dx) * 3;

            inline for (0..3) |c| {
                const val = w00 * @as(f32, @floatFromInt(src.pixels[o00 + c])) +
                    w01 * @as(f32, @floatFromInt(src.pixels[o01 + c])) +
                    w10 * @as(f32, @floatFromInt(src.pixels[o10 + c])) +
                    w11 * @as(f32, @floatFromInt(src.pixels[o11 + c]));
                out[d_off + c] = @intFromFloat(std.math.clamp(@round(val), 0.0, 255.0));
            }
        }
    }
    return .{ .width = dst_w, .height = dst_h, .pixels = out };
}

// Qwen3.5-VL aspect-ratio-preserving smart resize to multiples of factor (patch_size * merge_size).
pub fn smartResizeQwen(orig_h: u32, orig_w: u32, factor: u32, min_pixels: u64, max_pixels: u64) [2]u32 {
    const f_f: f64 = @floatFromInt(factor);
    var h_bar: f64 = @round(@as(f64, @floatFromInt(orig_h)) / f_f) * f_f;
    var w_bar: f64 = @round(@as(f64, @floatFromInt(orig_w)) / f_f) * f_f;
    if (h_bar < f_f) h_bar = f_f;
    if (w_bar < f_f) w_bar = f_f;

    const cur_px = h_bar * w_bar;
    const max_p: f64 = @floatFromInt(max_pixels);
    const min_p: f64 = @floatFromInt(min_pixels);
    if (cur_px > max_p) {
        const beta = @sqrt(@as(f64, @floatFromInt(@as(u64, orig_h) * orig_w)) / max_p);
        h_bar = @max(f_f, @floor(@as(f64, @floatFromInt(orig_h)) / beta / f_f) * f_f);
        w_bar = @max(f_f, @floor(@as(f64, @floatFromInt(orig_w)) / beta / f_f) * f_f);
    } else if (cur_px < min_p) {
        const beta = @sqrt(min_p / @as(f64, @floatFromInt(@as(u64, orig_h) * orig_w)));
        h_bar = @ceil(@as(f64, @floatFromInt(orig_h)) * beta / f_f) * f_f;
        w_bar = @ceil(@as(f64, @floatFromInt(orig_w)) * beta / f_f) * f_f;
    }
    const u32_max_f: f64 = 4294967295.0;
    return .{ @intFromFloat(@min(h_bar, u32_max_f)), @intFromFloat(@min(w_bar, u32_max_f)) };
}

// Pack RGB image into Qwen3.5-VL BF16 patches [N, 3*P*P] in 2x2 merge-block order, mean=0.5 std=0.5.
pub fn packQwenPatches(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32, merge_size: u32) ![]u16 {
    const f32_p = try packQwenPatchesF32(a, rgb, patch_size, merge_size);
    defer a.free(f32_p);
    const out = try a.alloc(u16, f32_p.len);
    for (f32_p, 0..) |v, i| out[i] = f32ToBf16(v);
    return out;
}

// Pack RGB image into Qwen3.5-VL F32 patches [N, 3*P*P] in 2x2 merge-block order, mean=0.5 std=0.5.
pub fn packQwenPatchesF32(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32, merge_size: u32) ![]f32 {
    if (patch_size == 0 or merge_size == 0) return error.InvalidImage;
    const gh = rgb.height / patch_size;
    const gw = rgb.width / patch_size;
    const mh = gh / merge_size;
    const mw = gw / merge_size;
    const p2 = std.math.mul(usize, @as(usize, patch_size), patch_size) catch return error.InvalidImage;
    const k_dim = std.math.mul(usize, 3, p2) catch return error.InvalidImage;
    const n_patches: usize = @as(usize, gh) * gw;

    const out_len = std.math.mul(usize, n_patches, k_dim) catch return error.InvalidImage;
    const out = try a.alloc(f32, out_len);
    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..merge_size) |ih| {
                for (0..merge_size) |iw| {
                    const py = bh * merge_size + ih;
                    const px = bw * merge_size + iw;
                    const dst = out[p_idx * k_dim ..][0..k_dim];
                    for (0..patch_size) |dy| {
                        const y = py * patch_size + dy;
                        for (0..patch_size) |dx| {
                            const x = px * patch_size + dx;
                            const src_off = (y * rgb.width + x) * 3;
                            const sp = dy * patch_size + dx;
                            for (0..3) |c| {
                                dst[c * p2 + sp] = (@as(f32, @floatFromInt(rgb.pixels[src_off + c])) / 255.0 - 0.5) / 0.5;
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }
    return out;
}

// Pack RGB image into Gemma 3-VL SigLIP BF16 patches [grid*grid, 3*P*P] in raster order.
pub fn packSiglipPatches(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32) ![]u16 {
    const f32_p = try packSiglipPatchesF32(a, rgb, patch_size);
    defer a.free(f32_p);
    const out = try a.alloc(u16, f32_p.len);
    for (f32_p, 0..) |v, i| out[i] = f32ToBf16(v);
    return out;
}

// Pack RGB image into Gemma 3-VL SigLIP F32 patches [grid*grid, 3*P*P] in raster order.
pub fn packSiglipPatchesF32(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32) ![]f32 {
    if (patch_size == 0) return error.InvalidImage;
    const gh = rgb.height / patch_size;
    const gw = rgb.width / patch_size;
    const p2 = std.math.mul(usize, @as(usize, patch_size), patch_size) catch return error.InvalidImage;
    const k_dim = std.math.mul(usize, 3, p2) catch return error.InvalidImage;
    const out_len = std.math.mul(usize, @as(usize, gh) * gw, k_dim) catch return error.InvalidImage;
    const out = try a.alloc(f32, out_len);
    var p_idx: usize = 0;
    for (0..gh) |py| {
        for (0..gw) |px| {
            const dst = out[p_idx * k_dim ..][0..k_dim];
            for (0..patch_size) |dy| {
                const y = py * patch_size + dy;
                for (0..patch_size) |dx| {
                    const x = px * patch_size + dx;
                    const src_off = (y * rgb.width + x) * 3;
                    const sp = dy * patch_size + dx;
                    for (0..3) |c| {
                        dst[c * p2 + sp] = (@as(f32, @floatFromInt(rgb.pixels[src_off + c])) / 255.0 - 0.5) / 0.5;
                    }
                }
            }
            p_idx += 1;
        }
    }
    return out;
}

fn skipPnmWs(bytes: []const u8, pos: *usize) void {
    while (pos.* < bytes.len) {
        const ch = bytes[pos.*];
        if (ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r') {
            pos.* += 1;
        } else if (ch == '#') {
            while (pos.* < bytes.len and bytes[pos.*] != '\n') : (pos.* += 1) {}
        } else {
            break;
        }
    }
}

fn parsePnmUint(bytes: []const u8, pos: *usize) Error!u32 {
    skipPnmWs(bytes, pos);
    if (pos.* >= bytes.len or bytes[pos.*] < '0' or bytes[pos.*] > '9') return error.InvalidPnm;
    var val: u64 = 0;
    while (pos.* < bytes.len and bytes[pos.*] >= '0' and bytes[pos.*] <= '9') : (pos.* += 1) {
        val = val * 10 + (bytes[pos.*] - '0');
        if (val > 0xFFFF_FFFF) return error.InvalidPnm;
    }
    return @intCast(val);
}

fn decodePnm(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    const kind = bytes[1];
    var pos: usize = 2;
    const w = try parsePnmUint(bytes, &pos);
    const h = try parsePnmUint(bytes, &pos);
    const maxval = try parsePnmUint(bytes, &pos);
    if (w == 0 or h == 0 or maxval == 0 or maxval > 65535) return error.InvalidPnm;

    const npix: usize = @as(usize, w) * h;
    const rgb_len = std.math.mul(usize, npix, 3) catch return error.InvalidPnm;
    const rgb = try a.alloc(u8, rgb_len);
    errdefer a.free(rgb);

    if (kind == '5' or kind == '6') {
        if (pos >= bytes.len) return error.InvalidPnm;
        pos += 1;
        const two_byte = (maxval > 255);
        const chans: usize = if (kind == '5') 1 else 3;
        const need = std.math.mul(usize, npix, chans * (if (two_byte) @as(usize, 2) else 1)) catch return error.InvalidPnm;
        if (need > bytes.len - pos) return error.InvalidPnm;
        const data = bytes[pos..];
        if (kind == '6' and !two_byte and maxval == 255) {
            @memcpy(rgb, data[0..rgb_len]);
            return .{ .width = w, .height = h, .pixels = rgb };
        }
        var si: usize = 0;
        for (0..npix) |p| {
            if (kind == '5') {
                const raw: u32 = if (two_byte) std.mem.readInt(u16, data[si..][0..2], .big) else data[si];
                si += if (two_byte) 2 else 1;
                const g: u8 = @intCast(@min(@as(u32, 255), (raw * 255 + maxval / 2) / maxval));
                rgb[p * 3 + 0] = g;
                rgb[p * 3 + 1] = g;
                rgb[p * 3 + 2] = g;
            } else {
                for (0..3) |c| {
                    const raw: u32 = if (two_byte) std.mem.readInt(u16, data[si..][0..2], .big) else data[si];
                    si += if (two_byte) 2 else 1;
                    rgb[p * 3 + c] = @intCast(@min(@as(u32, 255), (raw * 255 + maxval / 2) / maxval));
                }
            }
        }
        return .{ .width = w, .height = h, .pixels = rgb };
    }

    for (0..npix) |p| {
        if (kind == '2') {
            const raw = try parsePnmUint(bytes, &pos);
            const g: u8 = @intCast(@min(@as(u64, 255), (@as(u64, raw) * 255 + maxval / 2) / maxval));
            rgb[p * 3 + 0] = g;
            rgb[p * 3 + 1] = g;
            rgb[p * 3 + 2] = g;
        } else {
            for (0..3) |c| {
                const raw = try parsePnmUint(bytes, &pos);
                rgb[p * 3 + c] = @intCast(@min(@as(u64, 255), (@as(u64, raw) * 255 + maxval / 2) / maxval));
            }
        }
    }
    return .{ .width = w, .height = h, .pixels = rgb };
}

fn decodeBmp(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    if (bytes.len < 54) return error.InvalidBmp;
    const data_off = std.mem.readInt(u32, bytes[10..14], .little);
    const dib_size = std.mem.readInt(u32, bytes[14..18], .little);
    const w_i = std.mem.readInt(i32, bytes[18..22], .little);
    const h_i = std.mem.readInt(i32, bytes[22..26], .little);
    const bpp = std.mem.readInt(u16, bytes[28..30], .little);
    const comp = std.mem.readInt(u32, bytes[30..34], .little);
    if (w_i <= 0 or h_i == 0 or data_off >= bytes.len) return error.InvalidBmp;
    if (comp != 0 and comp != 3) return error.InvalidBmp;

    const w: u32 = @intCast(w_i);
    const top_down = (h_i < 0);
    const h: u32 = @intCast(if (top_down) -@as(i64, h_i) else @as(i64, h_i));
    const rgb = try a.alloc(u8, @as(usize, w) * h * 3);
    errdefer a.free(rgb);

    const row_bytes: usize = ((@as(usize, w) * bpp + 31) / 32) * 4;
    if (@as(usize, data_off) + row_bytes * h > bytes.len) return error.InvalidBmp;

    const pal_off: usize = 14 + dib_size;
    for (0..h) |y| {
        const src_y = if (top_down) y else (h - 1 - y);
        const row = bytes[@as(usize, data_off) + src_y * row_bytes ..][0..row_bytes];
        for (0..w) |x| {
            const d = (y * w + x) * 3;
            switch (bpp) {
                24 => {
                    rgb[d + 0] = row[x * 3 + 2];
                    rgb[d + 1] = row[x * 3 + 1];
                    rgb[d + 2] = row[x * 3 + 0];
                },
                32 => {
                    const alpha = row[x * 4 + 3];
                    const has_alpha = (comp == 3 or alpha != 0);
                    if (has_alpha) {
                        rgb[d + 0] = compositeAlphaWhite(row[x * 4 + 2], alpha);
                        rgb[d + 1] = compositeAlphaWhite(row[x * 4 + 1], alpha);
                        rgb[d + 2] = compositeAlphaWhite(row[x * 4 + 0], alpha);
                    } else {
                        rgb[d + 0] = row[x * 4 + 2];
                        rgb[d + 1] = row[x * 4 + 1];
                        rgb[d + 2] = row[x * 4 + 0];
                    }
                },
                8 => {
                    const idx: usize = row[x];
                    if (pal_off + idx * 4 + 3 <= data_off) {
                        rgb[d + 0] = bytes[pal_off + idx * 4 + 2];
                        rgb[d + 1] = bytes[pal_off + idx * 4 + 1];
                        rgb[d + 2] = bytes[pal_off + idx * 4 + 0];
                    } else {
                        rgb[d + 0] = @intCast(idx);
                        rgb[d + 1] = @intCast(idx);
                        rgb[d + 2] = @intCast(idx);
                    }
                },
                16 => {
                    const v = std.mem.readInt(u16, row[x * 2 ..][0..2], .little);
                    const r5: u8 = @intCast((v >> 10) & 0x1F);
                    const g5: u8 = @intCast((v >> 5) & 0x1F);
                    const b5: u8 = @intCast(v & 0x1F);
                    rgb[d + 0] = (r5 << 3) | (r5 >> 2);
                    rgb[d + 1] = (g5 << 3) | (g5 >> 2);
                    rgb[d + 2] = (b5 << 3) | (b5 >> 2);
                },
                else => return error.InvalidBmp,
            }
        }
    }
    return .{ .width = w, .height = h, .pixels = rgb };
}

fn readTgaPixel(src: []const u8, bpp: u8, img_type: u8, cmap: []const u8, cmap_bpp: u8, cmap_first: u16) [3]u8 {
    if (img_type == 1 or img_type == 9) {
        const raw_idx: usize = if (bpp == 8) src[0] else std.mem.readInt(u16, src[0..2], .little);
        const rel = raw_idx -| cmap_first;
        const cbytes: usize = @max(@as(usize, 1), @as(usize, cmap_bpp) / 8);
        if (rel * cbytes + cbytes <= cmap.len) {
            return readTgaPixel(cmap[rel * cbytes ..], cmap_bpp, 2, &.{}, 0, 0);
        }
        return .{ 0, 0, 0 };
    }
    if (img_type == 3 or img_type == 11) {
        const g = src[0];
        return .{ g, g, g };
    }
    return switch (bpp) {
        16 => blk: {
            const v = std.mem.readInt(u16, src[0..2], .little);
            const r5: u8 = @intCast((v >> 10) & 0x1F);
            const g5: u8 = @intCast((v >> 5) & 0x1F);
            const b5: u8 = @intCast(v & 0x1F);
            break :blk .{ (r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2) };
        },
        24 => .{ src[2], src[1], src[0] },
        32 => .{
            compositeAlphaWhite(src[2], src[3]),
            compositeAlphaWhite(src[1], src[3]),
            compositeAlphaWhite(src[0], src[3]),
        },
        else => .{ src[0], src[0], src[0] },
    };
}

fn decodeTga(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    if (bytes.len < 18) return error.InvalidTga;
    const id_len: usize = bytes[0];
    const cmap_type = bytes[1];
    const img_type = bytes[2];
    const cmap_first = std.mem.readInt(u16, bytes[3..5], .little);
    const cmap_len: usize = std.mem.readInt(u16, bytes[5..7], .little);
    const cmap_bpp = bytes[7];
    const w: u32 = std.mem.readInt(u16, bytes[12..14], .little);
    const h: u32 = std.mem.readInt(u16, bytes[14..16], .little);
    const bpp = bytes[16];
    const desc = bytes[17];
    const top_origin = (desc & 0x20) != 0;
    const right_origin = (desc & 0x10) != 0;

    if (w == 0 or h == 0) return error.InvalidTga;
    const pix_bytes: usize = bpp / 8;
    if (pix_bytes == 0) return error.InvalidTga;

    const cmap_bytes: usize = if (cmap_type == 1) cmap_len * ((@as(usize, cmap_bpp) + 7) / 8) else 0;
    const cmap_start: usize = 18 + id_len;
    const data_start: usize = cmap_start + cmap_bytes;
    if (data_start > bytes.len) return error.InvalidTga;
    const cmap = bytes[cmap_start..data_start];

    const npix: usize = @as(usize, w) * h;
    const raw_rgb = try a.alloc(u8, npix * 3);
    errdefer a.free(raw_rgb);

    const is_rle = (img_type >= 9);
    var pos: usize = data_start;
    var p: usize = 0;

    if (!is_rle) {
        if (pos + npix * pix_bytes > bytes.len) return error.InvalidTga;
        while (p < npix) : (p += 1) {
            const c = readTgaPixel(bytes[pos .. pos + pix_bytes], bpp, img_type, cmap, cmap_bpp, cmap_first);
            raw_rgb[p * 3 + 0] = c[0];
            raw_rgb[p * 3 + 1] = c[1];
            raw_rgb[p * 3 + 2] = c[2];
            pos += pix_bytes;
        }
    } else {
        while (p < npix) {
            if (pos >= bytes.len) return error.InvalidTga;
            const hdr = bytes[pos];
            pos += 1;
            const count: usize = @as(usize, hdr & 0x7F) + 1;
            if ((hdr & 0x80) != 0) {
                if (pos + pix_bytes > bytes.len) return error.InvalidTga;
                const c = readTgaPixel(bytes[pos .. pos + pix_bytes], bpp, img_type, cmap, cmap_bpp, cmap_first);
                pos += pix_bytes;
                for (0..count) |_| {
                    if (p >= npix) break;
                    raw_rgb[p * 3 + 0] = c[0];
                    raw_rgb[p * 3 + 1] = c[1];
                    raw_rgb[p * 3 + 2] = c[2];
                    p += 1;
                }
            } else {
                if (pos + count * pix_bytes > bytes.len) return error.InvalidTga;
                for (0..count) |_| {
                    if (p >= npix) break;
                    const c = readTgaPixel(bytes[pos .. pos + pix_bytes], bpp, img_type, cmap, cmap_bpp, cmap_first);
                    pos += pix_bytes;
                    raw_rgb[p * 3 + 0] = c[0];
                    raw_rgb[p * 3 + 1] = c[1];
                    raw_rgb[p * 3 + 2] = c[2];
                    p += 1;
                }
            }
        }
    }

    if (top_origin and !right_origin) {
        return .{ .width = w, .height = h, .pixels = raw_rgb };
    }
    const out = try a.alloc(u8, npix * 3);
    defer a.free(raw_rgb);
    for (0..h) |y| {
        const dst_y = if (top_origin) y else (h - 1 - y);
        for (0..w) |x| {
            const dst_x = if (right_origin) (w - 1 - x) else x;
            const s = (y * w + x) * 3;
            const d = (dst_y * w + dst_x) * 3;
            out[d + 0] = raw_rgb[s + 0];
            out[d + 1] = raw_rgb[s + 1];
            out[d + 2] = raw_rgb[s + 2];
        }
    }
    return .{ .width = w, .height = h, .pixels = out };
}

// Pure-Zig RFC 1950 zlib + RFC 1951 DEFLATE inflate engine for PNG IDAT streams.
const BitReader = struct {
    data: []const u8,
    byte_pos: usize = 0,
    bit_buf: u64 = 0,
    bit_cnt: u6 = 0,

    fn ensure(self: *BitReader, n: u6) Error!void {
        while (self.bit_cnt < n) {
            if (self.byte_pos >= self.data.len) return error.InvalidDeflate;
            self.bit_buf |= @as(u64, self.data[self.byte_pos]) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    fn readBits(self: *BitReader, n: u5) Error!u32 {
        if (n == 0) return 0;
        try self.ensure(n);
        const mask: u64 = (@as(u64, 1) << n) - 1;
        const val: u32 = @intCast(self.bit_buf & mask);
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        return val;
    }

    fn alignByte(self: *BitReader) void {
        const drop: u6 = @intCast(self.bit_cnt & 7);
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn readAlignedBytes(self: *BitReader, n: usize) Error![]const u8 {
        self.alignByte();
        const buffered: usize = self.bit_cnt / 8;
        self.byte_pos -= buffered;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if (self.byte_pos + n > self.data.len) return error.InvalidDeflate;
        const slice = self.data[self.byte_pos .. self.byte_pos + n];
        self.byte_pos += n;
        return slice;
    }
};

const HuffTable = struct {
    const max_bits = 15;
    counts: [max_bits + 1]u16 = @splat(0),
    symbols: [320]u16 = @splat(0),

    fn build(lengths: []const u8) Error!HuffTable {
        var t = HuffTable{};
        for (lengths) |l| {
            if (l > max_bits) return error.InvalidDeflate;
            t.counts[l] += 1;
        }
        t.counts[0] = 0;
        var offs: [max_bits + 1]u16 = @splat(0);
        var total: u16 = 0;
        for (1..max_bits + 1) |bits| {
            offs[bits] = total;
            total += t.counts[bits];
        }
        if (total > t.symbols.len) return error.InvalidDeflate;
        for (lengths, 0..) |l, sym| {
            if (l != 0) {
                t.symbols[offs[l]] = @intCast(sym);
                offs[l] += 1;
            }
        }
        return t;
    }

    fn decode(self: *const HuffTable, br: *BitReader) Error!u16 {
        var code: i32 = 0;
        var first: i32 = 0;
        var idx: i32 = 0;
        for (1..max_bits + 1) |bits| {
            const bit: i32 = @intCast(try br.readBits(1));
            code |= bit;
            const count: i32 = self.counts[bits];
            if (code - count < first) {
                return self.symbols[@intCast(idx + (code - first))];
            }
            idx += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        return error.InvalidDeflate;
    }
};

const len_base = [29]u16{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
const len_extra = [29]u5{ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
const dist_base = [30]u16{ 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
const dist_extra = [30]u5{ 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13 };
const cl_order = [19]u8{ 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };

pub fn inflateZlib(a: std.mem.Allocator, zdata: []const u8, expected_hint: usize) ![]u8 {
    if (zdata.len < 6) return error.InvalidDeflate;
    const cmf = zdata[0];
    const flg = zdata[1];
    if ((cmf & 0x0F) != 8) return error.InvalidDeflate;
    if (((@as(u16, cmf) << 8) | flg) % 31 != 0) return error.InvalidDeflate;
    var start: usize = 2;
    if ((flg & 0x20) != 0) start += 4;
    if (start >= zdata.len) return error.InvalidDeflate;

    var br = BitReader{ .data = zdata[start..] };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (expected_hint > 0) try out.ensureTotalCapacity(a, expected_hint);

    var is_final = false;
    while (!is_final) {
        is_final = (try br.readBits(1)) != 0;
        const btype = try br.readBits(2);
        if (btype == 0) {
            const hdr = try br.readAlignedBytes(4);
            const len = std.mem.readInt(u16, hdr[0..2], .little);
            const nlen = std.mem.readInt(u16, hdr[2..4], .little);
            if ((len ^ nlen) != 0xFFFF) return error.InvalidDeflate;
            const raw = try br.readAlignedBytes(len);
            try out.appendSlice(a, raw);
        } else if (btype == 1 or btype == 2) {
            var lit_tab: HuffTable = undefined;
            var dist_tab: HuffTable = undefined;
            if (btype == 1) {
                var ll: [288]u8 = undefined;
                for (0..144) |i| ll[i] = 8;
                for (144..256) |i| ll[i] = 9;
                for (256..280) |i| ll[i] = 7;
                for (280..288) |i| ll[i] = 8;
                var dl: [32]u8 = @splat(5);
                lit_tab = try HuffTable.build(&ll);
                dist_tab = try HuffTable.build(&dl);
            } else {
                const hlit: usize = (try br.readBits(5)) + 257;
                const hdist: usize = (try br.readBits(5)) + 1;
                const hclen: usize = (try br.readBits(4)) + 4;
                if (hlit > 286 or hdist > 30) return error.InvalidDeflate;

                var cl_lens: [19]u8 = @splat(0);
                for (0..hclen) |i| cl_lens[cl_order[i]] = @intCast(try br.readBits(3));
                const cl_tab = try HuffTable.build(&cl_lens);

                var all_lens: [320]u8 = @splat(0);
                var idx: usize = 0;
                const total = hlit + hdist;
                while (idx < total) {
                    const sym = try cl_tab.decode(&br);
                    if (sym < 16) {
                        all_lens[idx] = @intCast(sym);
                        idx += 1;
                    } else if (sym == 16) {
                        if (idx == 0) return error.InvalidDeflate;
                        const rep: usize = (try br.readBits(2)) + 3;
                        const prev = all_lens[idx - 1];
                        if (idx + rep > total) return error.InvalidDeflate;
                        for (0..rep) |_| {
                            all_lens[idx] = prev;
                            idx += 1;
                        }
                    } else if (sym == 17) {
                        const rep: usize = (try br.readBits(3)) + 3;
                        if (idx + rep > total) return error.InvalidDeflate;
                        for (0..rep) |_| {
                            all_lens[idx] = 0;
                            idx += 1;
                        }
                    } else if (sym == 18) {
                        const rep: usize = (try br.readBits(7)) + 11;
                        if (idx + rep > total) return error.InvalidDeflate;
                        for (0..rep) |_| {
                            all_lens[idx] = 0;
                            idx += 1;
                        }
                    } else {
                        return error.InvalidDeflate;
                    }
                }
                lit_tab = try HuffTable.build(all_lens[0..hlit]);
                dist_tab = try HuffTable.build(all_lens[hlit .. hlit + hdist]);
            }

            while (true) {
                const sym = try lit_tab.decode(&br);
                if (sym < 256) {
                    try out.append(a, @intCast(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    const li: usize = sym - 257;
                    if (li >= len_base.len) return error.InvalidDeflate;
                    const copy_len: usize = @as(usize, len_base[li]) + (try br.readBits(len_extra[li]));
                    const dsym = try dist_tab.decode(&br);
                    if (dsym >= dist_base.len) return error.InvalidDeflate;
                    const dist: usize = @as(usize, dist_base[dsym]) + (try br.readBits(dist_extra[dsym]));
                    if (dist == 0 or dist > out.items.len) return error.InvalidDeflate;
                    try out.ensureUnusedCapacity(a, copy_len);
                    for (0..copy_len) |_| {
                        const b = out.items[out.items.len - dist];
                        out.appendAssumeCapacity(b);
                    }
                }
            }
        } else {
            return error.InvalidDeflate;
        }
    }

    return out.toOwnedSlice(a);
}

inline fn paethPredictor(a_b: u8, b_b: u8, c_b: u8) u8 {
    const ia: i32 = a_b;
    const ib: i32 = b_b;
    const ic: i32 = c_b;
    const p = ia + ib - ic;
    const pa = @abs(p - ia);
    const pb = @abs(p - ib);
    const pc = @abs(p - ic);
    if (pa <= pb and pa <= pc) return a_b;
    if (pb <= pc) return b_b;
    return c_b;
}

fn unfilterPngScanline(filter: u8, cur: []u8, prev: ?[]const u8, bpp: usize) Error!void {
    switch (filter) {
        0 => {},
        1 => {
            for (bpp..cur.len) |i| cur[i] +%= cur[i - bpp];
        },
        2 => {
            if (prev) |pr| {
                for (0..cur.len) |i| cur[i] +%= pr[i];
            }
        },
        3 => {
            for (0..cur.len) |i| {
                const left: u16 = if (i >= bpp) cur[i - bpp] else 0;
                const up: u16 = if (prev) |pr| pr[i] else 0;
                cur[i] +%= @intCast((left + up) >> 1);
            }
        },
        4 => {
            for (0..cur.len) |i| {
                const left: u8 = if (i >= bpp) cur[i - bpp] else 0;
                const up: u8 = if (prev) |pr| pr[i] else 0;
                const ul: u8 = if (i >= bpp and prev != null) prev.?[i - bpp] else 0;
                cur[i] +%= paethPredictor(left, up, ul);
            }
        },
        else => return error.InvalidPng,
    }
}

fn scaleSampleToU8(val: u32, bit_depth: u8) u8 {
    return switch (bit_depth) {
        1 => if (val != 0) 255 else 0,
        2 => @intCast(val * 85),
        4 => @intCast(val * 17),
        8 => @intCast(val),
        16 => @intCast(val >> 8),
        else => 0,
    };
}

fn writePngRowToRgb(
    dst_rgb: []u8,
    img_w: u32,
    row_y: u32,
    x_start: u32,
    x_step: u32,
    pass_w: u32,
    scan: []const u8,
    color_type: u8,
    bit_depth: u8,
    palette: []const u8,
    trns: []const u8,
) void {
    for (0..pass_w) |px| {
        const dx: usize = x_start + px * x_step;
        const d = (@as(usize, row_y) * img_w + dx) * 3;
        switch (color_type) {
            0 => {
                var raw: u32 = 0;
                if (bit_depth < 8) {
                    const ppb: usize = 8 / bit_depth;
                    const shift: u3 = @intCast((ppb - 1 - (px % ppb)) * bit_depth);
                    const mask: u8 = @intCast((@as(u16, 1) << @intCast(bit_depth)) - 1);
                    raw = (scan[px / ppb] >> shift) & mask;
                } else if (bit_depth == 8) {
                    raw = scan[px];
                } else {
                    raw = std.mem.readInt(u16, scan[px * 2 ..][0..2], .big);
                }
                const g = scaleSampleToU8(raw, bit_depth);
                const is_trans = (trns.len >= 2 and raw == std.mem.readInt(u16, trns[0..2], .big));
                const v: u8 = if (is_trans) 255 else g;
                dst_rgb[d + 0] = v;
                dst_rgb[d + 1] = v;
                dst_rgb[d + 2] = v;
            },
            2 => {
                if (bit_depth == 8) {
                    const r = scan[px * 3 + 0];
                    const g = scan[px * 3 + 1];
                    const b = scan[px * 3 + 2];
                    const is_trans = (trns.len >= 6 and r == trns[1] and g == trns[3] and b == trns[5]);
                    dst_rgb[d + 0] = if (is_trans) 255 else r;
                    dst_rgb[d + 1] = if (is_trans) 255 else g;
                    dst_rgb[d + 2] = if (is_trans) 255 else b;
                } else {
                    const r = scan[px * 6 + 0];
                    const g = scan[px * 6 + 2];
                    const b = scan[px * 6 + 4];
                    dst_rgb[d + 0] = r;
                    dst_rgb[d + 1] = g;
                    dst_rgb[d + 2] = b;
                }
            },
            3 => {
                const idx: usize = if (bit_depth < 8) blk: {
                    const ppb: usize = 8 / bit_depth;
                    const shift: u3 = @intCast((ppb - 1 - (px % ppb)) * bit_depth);
                    const mask: u8 = @intCast((@as(u16, 1) << @intCast(bit_depth)) - 1);
                    break :blk (scan[px / ppb] >> shift) & mask;
                } else scan[px];
                const alpha: u8 = if (idx < trns.len) trns[idx] else 255;
                if (idx * 3 + 2 < palette.len) {
                    dst_rgb[d + 0] = compositeAlphaWhite(palette[idx * 3 + 0], alpha);
                    dst_rgb[d + 1] = compositeAlphaWhite(palette[idx * 3 + 1], alpha);
                    dst_rgb[d + 2] = compositeAlphaWhite(palette[idx * 3 + 2], alpha);
                } else {
                    dst_rgb[d + 0] = 0;
                    dst_rgb[d + 1] = 0;
                    dst_rgb[d + 2] = 0;
                }
            },
            4 => {
                const g = if (bit_depth == 8) scan[px * 2 + 0] else scan[px * 4 + 0];
                const alpha = if (bit_depth == 8) scan[px * 2 + 1] else scan[px * 4 + 2];
                const v = compositeAlphaWhite(g, alpha);
                dst_rgb[d + 0] = v;
                dst_rgb[d + 1] = v;
                dst_rgb[d + 2] = v;
            },
            6 => {
                const r = if (bit_depth == 8) scan[px * 4 + 0] else scan[px * 8 + 0];
                const g = if (bit_depth == 8) scan[px * 4 + 1] else scan[px * 8 + 2];
                const b = if (bit_depth == 8) scan[px * 4 + 2] else scan[px * 8 + 4];
                const alpha = if (bit_depth == 8) scan[px * 4 + 3] else scan[px * 8 + 6];
                dst_rgb[d + 0] = compositeAlphaWhite(r, alpha);
                dst_rgb[d + 1] = compositeAlphaWhite(g, alpha);
                dst_rgb[d + 2] = compositeAlphaWhite(b, alpha);
            },
            else => {},
        }
    }
}

fn decodePng(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    if (!isPng(bytes)) return error.InvalidPng;

    var w: u32 = 0;
    var h: u32 = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var interlace: u8 = 0;
    var palette: []const u8 = &.{};
    var trns: []const u8 = &.{};

    var idat: std.ArrayList(u8) = .empty;
    defer idat.deinit(a);

    var pos: usize = 8;
    while (pos + 12 <= bytes.len) {
        const len = std.mem.readInt(u32, bytes[pos..][0..4], .big);
        const ctype = bytes[pos + 4 ..][0..4];
        const data_start = pos + 8;
        const data_end = data_start + len;
        if (data_end + 4 > bytes.len) return error.InvalidPng;
        const cdata = bytes[data_start..data_end];
        pos = data_end + 4;

        if (std.mem.eql(u8, ctype, "IHDR")) {
            if (len < 13) return error.InvalidPng;
            w = std.mem.readInt(u32, cdata[0..4], .big);
            h = std.mem.readInt(u32, cdata[4..8], .big);
            bit_depth = cdata[8];
            color_type = cdata[9];
            if (cdata[10] != 0 or cdata[11] != 0) return error.InvalidPng;
            interlace = cdata[12];
        } else if (std.mem.eql(u8, ctype, "PLTE")) {
            palette = cdata;
        } else if (std.mem.eql(u8, ctype, "tRNS")) {
            trns = cdata;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            try idat.appendSlice(a, cdata);
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            break;
        }
    }

    if (w == 0 or h == 0 or idat.items.len == 0) return error.InvalidPng;
    const channels: usize = switch (color_type) {
        0, 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        else => return error.InvalidPng,
    };
    const bits_per_pix = channels * bit_depth;
    const filter_bpp: usize = @max(@as(usize, 1), (bits_per_pix + 7) / 8);
    const full_stride: usize = (@as(usize, w) * bits_per_pix + 7) / 8;

    const raw = try inflateZlib(a, idat.items, (full_stride + 1) * h);
    defer a.free(raw);

    const rgb = try a.alloc(u8, @as(usize, w) * h * 3);
    errdefer a.free(rgb);
    @memset(rgb, 255);

    if (interlace == 0) {
        if (raw.len < (full_stride + 1) * h) return error.InvalidPng;
        const cur = try a.alloc(u8, full_stride);
        defer a.free(cur);
        const prev = try a.alloc(u8, full_stride);
        defer a.free(prev);
        var has_prev = false;

        for (0..h) |y| {
            const row_off = y * (full_stride + 1);
            const flt = raw[row_off];
            @memcpy(cur, raw[row_off + 1 ..][0..full_stride]);
            try unfilterPngScanline(flt, cur, if (has_prev) prev else null, filter_bpp);
            writePngRowToRgb(rgb, w, @intCast(y), 0, 1, w, cur, color_type, bit_depth, palette, trns);
            @memcpy(prev, cur);
            has_prev = true;
        }
        return .{ .width = w, .height = h, .pixels = rgb };
    }

    if (interlace != 1) return error.InvalidPng;
    const adam7_x0 = [7]u32{ 0, 4, 0, 2, 0, 1, 0 };
    const adam7_y0 = [7]u32{ 0, 0, 4, 0, 2, 0, 1 };
    const adam7_xs = [7]u32{ 8, 8, 4, 4, 2, 2, 1 };
    const adam7_ys = [7]u32{ 8, 8, 8, 4, 4, 2, 2 };

    const cur = try a.alloc(u8, full_stride);
    defer a.free(cur);
    const prev = try a.alloc(u8, full_stride);
    defer a.free(prev);

    var rpos: usize = 0;
    for (0..7) |pass| {
        const x0 = adam7_x0[pass];
        const y0 = adam7_y0[pass];
        const xs = adam7_xs[pass];
        const ys = adam7_ys[pass];
        if (x0 >= w or y0 >= h) continue;
        const pw: u32 = (w - x0 + xs - 1) / xs;
        const ph: u32 = (h - y0 + ys - 1) / ys;
        const pstride: usize = (@as(usize, pw) * bits_per_pix + 7) / 8;
        var has_prev = false;
        for (0..ph) |py| {
            if (rpos + 1 + pstride > raw.len) return error.InvalidPng;
            const flt = raw[rpos];
            rpos += 1;
            @memcpy(cur[0..pstride], raw[rpos .. rpos + pstride]);
            rpos += pstride;
            try unfilterPngScanline(flt, cur[0..pstride], if (has_prev) prev[0..pstride] else null, filter_bpp);
            writePngRowToRgb(rgb, w, y0 + @as(u32, @intCast(py)) * ys, x0, xs, pw, cur[0..pstride], color_type, bit_depth, palette, trns);
            @memcpy(prev[0..pstride], cur[0..pstride]);
            has_prev = true;
        }
    }
    return .{ .width = w, .height = h, .pixels = rgb };
}

fn appendPngChunk(out: *std.ArrayList(u8), a: std.mem.Allocator, ctype: *const [4]u8, data: []const u8) !void {
    var len_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_be, @intCast(data.len), .big);
    try out.appendSlice(a, &len_be);
    try out.appendSlice(a, ctype);
    try out.appendSlice(a, data);
    var crc = std.hash.Crc32.init();
    crc.update(ctype);
    crc.update(data);
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc.final(), .big);
    try out.appendSlice(a, &crc_be);
}

fn buildStoredZlib(a: std.mem.Allocator, payload: []const u8) ![]u8 {
    var z: std.ArrayList(u8) = .empty;
    errdefer z.deinit(a);
    try z.appendSlice(a, &.{ 0x78, 0x01 });
    try z.append(a, 0x01);
    const len16: u16 = @intCast(payload.len);
    var hdr: [4]u8 = undefined;
    std.mem.writeInt(u16, hdr[0..2], len16, .little);
    std.mem.writeInt(u16, hdr[2..4], ~len16, .little);
    try z.appendSlice(a, &hdr);
    try z.appendSlice(a, payload);
    var ad_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &ad_be, std.hash.Adler32.hash(payload), .big);
    try z.appendSlice(a, &ad_be);
    return z.toOwnedSlice(a);
}

test "pnm bmp tga png base64 resize and patch packing" {
    const a = std.testing.allocator;

    // 1. P6 PPM decode + probe.
    const ppm = "P6\n2 2\n255\n\xFF\x00\x00\x00\xFF\x00\x00\x00\xFF\x80\x80\x80";
    const ppm_sz = try probeImageSize(ppm);
    try std.testing.expectEqual([2]u32{ 2, 2 }, ppm_sz);
    const ppm_img = try decode(a, ppm);
    defer ppm_img.deinit(a);
    try std.testing.expectEqual(@as(u8, 255), ppm_img.pixels[0]);
    try std.testing.expectEqual(@as(u8, 255), ppm_img.pixels[4]);
    try std.testing.expectEqual(@as(u8, 255), ppm_img.pixels[8]);

    // 2. BMP 24-bit bottom-up decode.
    var bmp: [54 + 16]u8 = @splat(0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    std.mem.writeInt(u32, bmp[10..14], 54, .little);
    std.mem.writeInt(u32, bmp[14..18], 40, .little);
    std.mem.writeInt(i32, bmp[18..22], 2, .little);
    std.mem.writeInt(i32, bmp[22..26], 2, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little);
    std.mem.writeInt(u16, bmp[28..30], 24, .little);
    // Bottom row (y=1): blue, white; top row (y=0): red, green (BGR order, 8-byte stride).
    bmp[54 + 0] = 255;
    bmp[54 + 3] = 255;
    bmp[54 + 4] = 255;
    bmp[54 + 5] = 255;
    bmp[54 + 8 + 2] = 255;
    bmp[54 + 8 + 4] = 255;
    const bmp_img = try decode(a, &bmp);
    defer bmp_img.deinit(a);
    try std.testing.expectEqual(@as(u8, 255), bmp_img.pixels[0]);
    try std.testing.expectEqual(@as(u8, 255), bmp_img.pixels[4]);
    try std.testing.expectEqual(@as(u8, 255), bmp_img.pixels[8]);

    // 3. TGA RLE 24-bit top-left decode.
    const tga = [_]u8{
        0,    0,  10, 0,  0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 24, 0x20,
        0x81, 10, 20, 30,
    };
    const tga_img = try decode(a, &tga);
    defer tga_img.deinit(a);
    try std.testing.expectEqual([2]u32{ 2, 1 }, .{ tga_img.width, tga_img.height });
    try std.testing.expectEqualSlices(u8, &.{ 30, 20, 10, 30, 20, 10 }, tga_img.pixels);

    // 4. PNG with all 5 filters (None, Sub, Up, Average, Paeth) on a 2x5 RGB image + base64 URI.
    const expected_rgb = [_]u8{
        10, 20, 30, 40, 50, 60,
        15, 25, 35, 50, 60, 70,
        20, 30, 40, 60, 70, 80,
        25, 35, 45, 70, 80, 90,
        30, 40, 50, 80, 90, 100,
    };
    var scanlines: [5 * 7]u8 = undefined;
    for (0..5) |y| {
        const flt: u8 = @intCast(y);
        scanlines[y * 7] = flt;
        const row = expected_rgb[y * 6 ..][0..6];
        const prev: ?[]const u8 = if (y > 0) expected_rgb[(y - 1) * 6 ..][0..6] else null;
        for (0..6) |i| {
            const left: u8 = if (i >= 3) row[i - 3] else 0;
            const up: u8 = if (prev) |pr| pr[i] else 0;
            const ul: u8 = if (i >= 3 and prev != null) prev.?[i - 3] else 0;
            const pred: u8 = switch (flt) {
                0 => 0,
                1 => left,
                2 => up,
                3 => @intCast((@as(u16, left) + @as(u16, up)) >> 1),
                4 => paethPredictor(left, up, ul),
                else => 0,
            };
            scanlines[y * 7 + 1 + i] = row[i] -% pred;
        }
    }
    const zbuf = try buildStoredZlib(a, &scanlines);
    defer a.free(zbuf);
    var png_buf: std.ArrayList(u8) = .empty;
    defer png_buf.deinit(a);
    try png_buf.appendSlice(a, &png_sig);
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], 2, .big);
    std.mem.writeInt(u32, ihdr[4..8], 5, .big);
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendPngChunk(&png_buf, a, "IHDR", &ihdr);
    try appendPngChunk(&png_buf, a, "IDAT", zbuf);
    try appendPngChunk(&png_buf, a, "IEND", &.{});

    const b64_len = std.base64.standard.Encoder.calcSize(png_buf.items.len);
    const uri = try a.alloc(u8, "data:image/png;base64,".len + b64_len);
    defer a.free(uri);
    @memcpy(uri[0.."data:image/png;base64,".len], "data:image/png;base64,");
    _ = std.base64.standard.Encoder.encode(uri["data:image/png;base64,".len..], png_buf.items);

    const decoded_uri = try loadImageSource(a, uri);
    defer a.free(decoded_uri);
    const png_img = try decode(a, decoded_uri);
    defer png_img.deinit(a);
    try std.testing.expectEqualSlices(u8, &expected_rgb, png_img.pixels);

    // 5. Fixed-Huffman and dynamic-Huffman deflate stream tests.
    const fixed_zlib = [_]u8{
        0x78, 0x9C, 0xF3, 0x48, 0xCD, 0xC9, 0xC9, 0xF7, 0x00, 0x11, 0x00, 0x14, 0xDC, 0x03, 0xE9,
    };
    const inf = try inflateZlib(a, &fixed_zlib, 16);
    defer a.free(inf);
    try std.testing.expectEqualStrings("HelloHello", inf);

    const dyn_zlib = [_]u8{
        0x78, 0xDA, 0xED, 0xCF, 0xD5, 0x51, 0xC3, 0x00, 0x00, 0x00, 0xD0, 0x55, 0xE0, 0x90, 0x43, 0x8A,
        0x14, 0x6D, 0x8B, 0xC6, 0xDD, 0x3D, 0x1C, 0x12, 0x77, 0xF7, 0x20, 0xB3, 0xB3, 0x06, 0x1F, 0xBC,
        0x0D, 0x1E, 0x00, 0x00, 0x20, 0x08, 0x42, 0x10, 0x04, 0xC3, 0x30, 0x82, 0x20, 0x28, 0x8A, 0x62,
        0x18, 0x86, 0xE3, 0x38, 0x41, 0x10, 0x24, 0x49, 0x52, 0x14, 0x45, 0xD3, 0x34, 0xC3, 0x30, 0x2C,
        0xCB, 0x72, 0x1C, 0xC7, 0xF3, 0xBC, 0x20, 0x08, 0xA2, 0x28, 0x4A, 0x92, 0x24, 0xCB, 0xB2, 0xA2,
        0x28, 0xAA, 0xAA, 0x6A, 0x9A, 0xA6, 0xEB, 0xBA, 0x61, 0x18, 0xA6, 0x69, 0x5A, 0x96, 0x65, 0xDB,
        0xB6, 0xE3, 0x38, 0xAE, 0xEB, 0x7A, 0x9E, 0xE7, 0xFB, 0x7E, 0x10, 0x04, 0x61, 0x18, 0x46, 0x51,
        0x14, 0xC7, 0x71, 0x92, 0x24, 0x69, 0x9A, 0x66, 0x59, 0x96, 0xE7, 0x79, 0x51, 0x14, 0x65, 0x59,
        0x56, 0x55, 0x55, 0xD7, 0x75, 0xD3, 0x34, 0x6D, 0xDB, 0x76, 0x5D, 0xD7, 0xF7, 0xFD, 0x30, 0x0C,
        0xE3, 0x38, 0x4E, 0xD3, 0x34, 0xCF, 0xF3, 0xF9, 0xF2, 0xE2, 0xF2, 0xEA, 0xFA, 0xE6, 0x76, 0xB5,
        0xDE, 0x7E, 0xDE, 0xD9, 0xDD, 0x7B, 0xDB, 0x3F, 0x3A, 0x38, 0x7C, 0x3F, 0x3E, 0x79, 0x78, 0x79,
        0xFD, 0xFC, 0xFE, 0xBA, 0xDB, 0x2C, 0x4E, 0xEF, 0x1F, 0x9F, 0xCE, 0x7E, 0x3E, 0xB6, 0x80, 0xFF,
        0xC3, 0x9F, 0x38, 0xFC, 0x02, 0xBF, 0x7C, 0xC7, 0xF9,
    };
    const dyn_inf = try inflateZlib(a, &dyn_zlib, 588);
    defer a.free(dyn_inf);
    try std.testing.expectEqual(@as(usize, 588), dyn_inf.len);
    try std.testing.expect(std.mem.startsWith(u8, dyn_inf, "AAABBBCCCDDDEEEFFFGGG"));
    try std.testing.expect(std.mem.endsWith(u8, dyn_inf, "|;:,.<>?/~` "));

    // 6. Bilinear resize and Qwen/SigLIP patch packing.
    const resized = try resizeBilinear(a, png_img, 32, 32);
    defer resized.deinit(a);
    try std.testing.expectEqual([2]u32{ 32, 32 }, .{ resized.width, resized.height });

    const q_patches = try packQwenPatchesF32(a, resized, 16, 2);
    defer a.free(q_patches);
    try std.testing.expectEqual(@as(usize, 4 * 3 * 16 * 16), q_patches.len);

    const s_patches = try packSiglipPatches(a, resized, 16);
    defer a.free(s_patches);
    try std.testing.expectEqual(@as(usize, 4 * 3 * 16 * 16), s_patches.len);

    const hw = smartResizeQwen(500, 800, 32, 65536, 1_048_576);
    try std.testing.expect(hw[0] % 32 == 0 and hw[1] % 32 == 0);
}

test "crafted pnm headers and patch dims refuse instead of panicking" {
    const a = std.testing.allocator;

    // u32 dims whose pixel count overflows npix * 3 refuse cleanly.
    try std.testing.expectError(error.InvalidPnm, decode(a, "P6\n3000000000 3000000000\n255\nx"));
    try std.testing.expectError(error.InvalidPnm, decode(a, "P5\n3000000000 3000000000\n65535\nx"));
    // ASCII channel values wider than the u32 scale factor refuse or decode.
    var asc = try decode(a, "P3\n1 1\n255\n4294967295 0 0\n");
    defer asc.deinit(a);

    // A well-formed tiny P6 still decodes.
    var ok = try decode(a, "P6\n2 1\n255\n\xFF\x00\x00\x00\xFF\x00");
    defer ok.deinit(a);
    try std.testing.expectEqual(@as(u32, 2), ok.width);

    // smart_resize clamps targets outside u32 instead of panicking.
    const big = smartResizeQwen(64, 64, 28, std.math.maxInt(u64), std.math.maxInt(u64));
    try std.testing.expectEqual(std.math.maxInt(u32), big[0]);

    // Zero and oversized patch geometry refuse.
    var tiny_px: [48]u8 = @splat(0);
    const tiny = RgbImage{ .width = 4, .height = 4, .pixels = &tiny_px };
    try std.testing.expectError(error.InvalidImage, packQwenPatchesF32(a, tiny, 0, 2));
    try std.testing.expectError(error.InvalidImage, packQwenPatchesF32(a, tiny, 16, 0));
    try std.testing.expectError(error.InvalidImage, packQwenPatchesF32(a, tiny, std.math.maxInt(u32), 1));
    try std.testing.expectError(error.InvalidImage, packSiglipPatchesF32(a, tiny, 0));

    // Resize targets that overflow the output buffer size refuse.
    try std.testing.expectError(error.InvalidImage, resizeBilinear(a, tiny, 3000000000, 3000000000));
}
