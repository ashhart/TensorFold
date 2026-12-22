//! Unified Myelin Day-0 weight-codec registry: admission, byte sizing, tile dispatch, and exact dequant.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const fitq = @import("../fitq.zig");
const exlr8 = @import("../exlr8.zig");
const exl3 = @import("../exl3_format.zig");

/// Every weight format admitted by Myelin Day-0's unified codec layer.
pub const CodecKind = enum(u8) {
    bf16 = 0,
    fp8 = 1,
    nvfp4 = 2,
    mxfp4 = 3,
    mlx_affine = 4,
    exl3 = 5,
    exlr8 = 6,
    fitq = 7,

    pub fn label(self: CodecKind) []const u8 {
        return switch (self) {
            .bf16 => "BF16",
            .fp8 => "FP8",
            .nvfp4 => "NVFP4",
            .mxfp4 => "MXFP4",
            .mlx_affine => "MLX-affine",
            .exl3 => "EXL3",
            .exlr8 => "EXLR8",
            .fitq => "FITQ-1.0",
        };
    }
};

pub const DequantStage = enum(u8) {
    direct_bf16 = 0,
    block_scale_fp8 = 1,
    lut_e2m1_nvfp4 = 2,
    lut_e2m1_mxfp4 = 3,
    affine_u32 = 4,
    trellis_exl3 = 5,
    trellis_exlr8 = 6,
    fitq_tile = 7,
};

pub const ExactnessContract = struct {
    zero_ulp_required: bool = true,
    fma_order_locked: bool = true,
    lossless_default: bool = true,
};

pub const TileDispatchMeta = struct {
    kind: CodecKind,
    stage: DequantStage,
    tile_m: u16,
    tile_n: u16,
    tile_k: u16,
    bits: u8,
    group_size: u16,
    contract: ExactnessContract = .{},
    kernel_tag: []const u8,
};

/// Unified descriptor for one weight tensor or checkpoint quantization scheme.
pub const Spec = struct {
    kind: CodecKind = .bf16,
    bits: u8 = 16,
    group_size: u16 = 0,
    block_rows: u16 = 0,
    block_cols: u16 = 0,
    halves: u16 = 0,
    exl3_codebook: exl3.Codebook = .mcg,
    fitq_code: fitq.Code = .t4,
    has_overrides: bool = false,

    pub const bf16: Spec = .{ .kind = .bf16, .bits = 16 };

    /// Validates codec parameters and matrix `(rows, cols)` geometry; fails closed with a named reason.
    pub fn validateShape(self: Spec, a: Allocator, rows: usize, cols: usize, why: *[]const u8) !bool {
        if (rows == 0 or cols == 0) {
            why.* = "weight matrix dimensions must be positive";
            return false;
        }
        switch (self.kind) {
            .bf16 => {
                if (self.bits != 16) {
                    why.* = "BF16 codec requires 16-bit elements";
                    return false;
                }
            },
            .fp8 => {
                if (self.bits != 8) {
                    why.* = "FP8 codec requires 8-bit E4M3 weights";
                    return false;
                }
                const br = if (self.block_rows == 0) @as(u16, 128) else self.block_rows;
                const bc = if (self.block_cols == 0) @as(u16, 128) else self.block_cols;
                if (!isPowerOfTwoU16(br) or br < 16 or br > 256 or !isPowerOfTwoU16(bc) or bc < 16 or bc > 256) {
                    why.* = try std.fmt.allocPrint(a, "FP8 weight_block_size [{d}, {d}] must be powers of two in 16..256", .{ br, bc });
                    return false;
                }
            },
            .nvfp4 => {
                if (self.bits != 4 or self.group_size != 16) {
                    why.* = try std.fmt.allocPrint(a, "NVFP4 requires 4-bit weights and group_size 16 (got {d}-bit g{d})", .{ self.bits, self.group_size });
                    return false;
                }
                if (cols % 16 != 0) {
                    why.* = try std.fmt.allocPrint(a, "NVFP4 cols {d} must be a multiple of 16", .{cols});
                    return false;
                }
            },
            .mxfp4 => {
                if (self.bits != 4 or self.group_size != 32) {
                    why.* = try std.fmt.allocPrint(a, "MXFP4 requires 4-bit weights and group_size 32 (got {d}-bit g{d})", .{ self.bits, self.group_size });
                    return false;
                }
                if (cols % 32 != 0) {
                    why.* = try std.fmt.allocPrint(a, "MXFP4 cols {d} must be a multiple of 32", .{cols});
                    return false;
                }
            },
            .mlx_affine => {
                if (!validMlxBits(self.bits)) {
                    why.* = try std.fmt.allocPrint(a, "MLX affine bits must be 2, 3, 4, 6 or 8 (got {d})", .{self.bits});
                    return false;
                }
                if (!validMlxGroup(self.group_size)) {
                    why.* = try std.fmt.allocPrint(a, "MLX affine group_size must be 32, 64 or 128 (got {d})", .{self.group_size});
                    return false;
                }
                if (cols % self.group_size != 0) {
                    why.* = try std.fmt.allocPrint(a, "MLX affine cols {d} must be divisible by group_size {d}", .{ cols, self.group_size });
                    return false;
                }
            },
            .exl3 => {
                const h: u16 = if (self.halves > 0) self.halves else @as(u16, self.bits) * 2;
                if (h < 2 or h > 16) {
                    why.* = try std.fmt.allocPrint(a, "EXL3 half-bit width must be in 2..16 (1.0..8.0 bpw), got {d}", .{h});
                    return false;
                }
                if (h % 2 == 1 and self.exl3_codebook == .inst3) {
                    why.* = "EXL3 half-bit widths require mcg or mul1 codebook";
                    return false;
                }
                if (rows % exl3.hadamard_dim != 0 or cols % exl3.hadamard_dim != 0) {
                    why.* = try std.fmt.allocPrint(a, "EXL3 shape ({d}, {d}) must be multiples of 128", .{ rows, cols });
                    return false;
                }
            },
            .exlr8 => {
                if (self.bits < 1 or self.bits > 8) {
                    why.* = try std.fmt.allocPrint(a, "EXLR8 trellis width must be in 1..8 bits (got {d})", .{self.bits});
                    return false;
                }
                if (rows % 128 != 0 or cols % 128 != 0) {
                    why.* = try std.fmt.allocPrint(a, "EXLR8 shape ({d}, {d}) must be multiples of 128", .{ rows, cols });
                    return false;
                }
            },
            .fitq => {
                if (rows % 16 != 0 or cols % 16 != 0) {
                    why.* = try std.fmt.allocPrint(a, "FITQ 1.0 packed shape ({d}, {d}) must be multiples of 16", .{ rows, cols });
                    return false;
                }
            },
        }
        return true;
    }

    /// Exact packed weight payload bytes (overflow-checked) reusing existing core codec sizing.
    pub fn weightBytes(self: Spec, rows: usize, cols: usize) error{ InvalidLayout, Overflow }!usize {
        if (rows == 0 or cols == 0) return error.InvalidLayout;
        return switch (self.kind) {
            .bf16 => mulChecked(try mulChecked(rows, cols), 2),
            .fp8 => mulChecked(rows, cols),
            .nvfp4 => blk: {
                if (self.bits != 4 or self.group_size != 16 or cols % 16 != 0) return error.InvalidLayout;
                break :blk mulChecked(rows, cols / 2);
            },
            .mxfp4 => blk: {
                if (self.bits != 4 or self.group_size != 32 or cols % 32 != 0) return error.InvalidLayout;
                break :blk mulChecked(rows, cols / 2);
            },
            .mlx_affine => blk: {
                if (!validMlxBits(self.bits) or !validMlxGroup(self.group_size) or cols % self.group_size != 0) return error.InvalidLayout;
                const row_bits = try mulChecked(cols, self.bits);
                if (row_bits % 32 != 0) return error.InvalidLayout;
                break :blk mulChecked(rows, (row_bits / 32) * 4);
            },
            .exl3 => blk: {
                const h: u16 = if (self.halves > 0) self.halves else @as(u16, self.bits) * 2;
                if (h < 2 or h > 16 or rows % 128 != 0 or cols % 128 != 0) return error.InvalidLayout;
                const w: exl3.Width = .{ .halves = h };
                const tiles = try mulChecked(rows / 16, cols / 16);
                break :blk mulChecked(tiles, w.tileWords() * 2);
            },
            .exlr8 => blk: {
                if (self.bits < 1 or self.bits > 8 or rows % 128 != 0 or cols % 128 != 0) return error.InvalidLayout;
                const tiles = try mulChecked(rows / 16, cols / 16);
                break :blk mulChecked(tiles, exlr8.codec.tileBytes(self.bits));
            },
            .fitq => blk: {
                if (rows % 16 != 0 or cols % 16 != 0) return error.InvalidLayout;
                const tiles = try mulChecked(rows / 16, cols / 16);
                break :blk mulChecked(tiles, @as(usize, self.fitq_code.spec().W) * 4);
            },
        };
    }

    /// Exact scale/metadata bytes paired with `weightBytes(rows, cols)`.
    pub fn scaleBytes(self: Spec, rows: usize, cols: usize) error{ InvalidLayout, Overflow }!usize {
        if (rows == 0 or cols == 0) return error.InvalidLayout;
        return switch (self.kind) {
            .bf16 => 0,
            .fp8 => blk: {
                const br: usize = if (self.block_rows == 0) 128 else self.block_rows;
                const bc: usize = if (self.block_cols == 0) 128 else self.block_cols;
                if (br < 16 or br > 256 or bc < 16 or bc > 256 or !isPowerOfTwoU16(@intCast(br)) or !isPowerOfTwoU16(@intCast(bc))) {
                    return error.InvalidLayout;
                }
                const sr = (rows - 1) / br + 1;
                const sc = (cols - 1) / bc + 1;
                break :blk mulChecked(try mulChecked(sr, sc), 4); // FP32 weight_scale_inv
            },
            .nvfp4 => blk: {
                if (cols % 16 != 0) return error.InvalidLayout;
                // 1 byte E4M3 group scale per 16 elements + 4 bytes per-tensor FP32 scale.
                const g = try mulChecked(rows, cols / 16);
                break :blk std.math.add(usize, g, 4) catch return error.Overflow;
            },
            .mxfp4 => blk: {
                if (cols % 32 != 0) return error.InvalidLayout;
                break :blk mulChecked(rows, cols / 32); // 1 byte E8M0 exponent per 32 elements
            },
            .mlx_affine => blk: {
                if (!validMlxGroup(self.group_size) or cols % self.group_size != 0) return error.InvalidLayout;
                // BF16 scales + BF16 biases: 4 bytes per group.
                break :blk mulChecked(try mulChecked(rows, cols / self.group_size), 4);
            },
            .exl3, .exlr8 => blk: {
                if (rows % 128 != 0 or cols % 128 != 0) return error.InvalidLayout;
                // suh (cols) + svh (rows) FP16/BF16 sign vectors: 2 bytes each.
                const sum = std.math.add(usize, rows, cols) catch return error.Overflow;
                break :blk mulChecked(sum, 2);
            },
            .fitq => mulChecked(rows, 2), // FP16 per-row s_row scales
        };
    }

    /// Tile-dequant dispatch metadata and exactness contract for Myelin Metal/CUDA codegen.
    pub fn dispatchMeta(self: Spec) TileDispatchMeta {
        return switch (self.kind) {
            .bf16 => .{ .kind = .bf16, .stage = .direct_bf16, .tile_m = 32, .tile_n = 64, .tile_k = 32, .bits = 16, .group_size = 0, .kernel_tag = "day0_gemv_bf16" },
            .fp8 => .{ .kind = .fp8, .stage = .block_scale_fp8, .tile_m = 32, .tile_n = 64, .tile_k = 64, .bits = 8, .group_size = if (self.block_cols > 0) self.block_cols else 128, .kernel_tag = "day0_fp8_block" },
            .nvfp4 => .{ .kind = .nvfp4, .stage = .lut_e2m1_nvfp4, .tile_m = 32, .tile_n = 64, .tile_k = 64, .bits = 4, .group_size = 16, .kernel_tag = "day0_nvfp4_e2m1" },
            .mxfp4 => .{ .kind = .mxfp4, .stage = .lut_e2m1_mxfp4, .tile_m = 32, .tile_n = 64, .tile_k = 64, .bits = 4, .group_size = 32, .kernel_tag = "day0_mxfp4_e8m0" },
            .mlx_affine => .{ .kind = .mlx_affine, .stage = .affine_u32, .tile_m = 8, .tile_n = 32, .tile_k = 32, .bits = self.bits, .group_size = self.group_size, .kernel_tag = "day0_qmv_affine" },
            .exl3 => .{ .kind = .exl3, .stage = .trellis_exl3, .tile_m = 16, .tile_n = 16, .tile_k = 128, .bits = self.bits, .group_size = 128, .kernel_tag = "day0_exl3_trellis" },
            .exlr8 => .{ .kind = .exlr8, .stage = .trellis_exlr8, .tile_m = 16, .tile_n = 16, .tile_k = 128, .bits = self.bits, .group_size = 128, .kernel_tag = "day0_exlr8_trellis" },
            .fitq => .{ .kind = .fitq, .stage = .fitq_tile, .tile_m = 16, .tile_n = 16, .tile_k = 16, .bits = self.fitq_code.spec().half_bits / 2, .group_size = 16, .kernel_tag = "day0_fitq_tile" },
        };
    }
};

/// Reuses `core/fitq.File.open` directly (zero duplicated container parser) to validate a FITQ 1.0 file.
pub fn validateFitqContainer(gpa: Allocator, io: Io, path: []const u8, why: *fitq.Why) !usize {
    var f = try fitq.File.open(gpa, io, path, .{ .why = why, .every = true });
    defer f.close(io);
    return f.records().len;
}

/// Reuses `core/exlr8.manifest.Manifest.parse` directly (zero duplicated parser) to validate an EXLR8 manifest.
pub fn validateExlr8Manifest(gpa: Allocator, raw: []const u8) !usize {
    var m = try exlr8.manifest.Manifest.parse(gpa, raw);
    defer m.deinit();
    var count: usize = 0;
    for (m.layers) |l| if (l != null) {
        count += 1;
    };
    return count;
}

/// Unified `quantization` / `quantization_config` JSON parser admitting all 8 codecs and failing closed.
pub fn parseConfigQuant(a: Allocator, key: []const u8, q: std.json.Value, why: *[]const u8) !?Spec {
    if (q != .object) {
        why.* = try std.fmt.allocPrint(a, "Day-0 implements {s} object only", .{key});
        return null;
    }
    const obj = q.object;
    const qm = getStr(obj, "quant_method");
    const mode = getStr(obj, "mode");
    const tag = qm orelse mode;

    if (tag) |m| {
        if (std.mem.eql(u8, m, "fp8")) return parseFp8(a, obj, why);
        if (std.mem.eql(u8, m, "nvfp4") or std.mem.eql(u8, m, "modelopt")) return parseNvfp4(a, obj, why);
        if (std.mem.eql(u8, m, "mxfp4")) return parseMxfp4(a, obj, why);
        if (std.mem.eql(u8, m, "exl3")) return parseExl3(a, obj, why);
        if (std.mem.eql(u8, m, "exlr8")) return parseExlr8(a, obj, why);
        if (std.mem.eql(u8, m, "fitq") or std.mem.eql(u8, m, "tfq")) return parseFitq(a, obj, why);
        if (!std.mem.eql(u8, m, "affine")) {
            why.* = try std.fmt.allocPrint(
                a,
                "Day-0 implements quantization quant_method \"affine\", \"fp8\", \"nvfp4\", \"mxfp4\", \"exl3\", \"exlr8\" or \"fitq\" only (got \"{s}\")",
                .{m},
            );
            return null;
        }
    }
    return parseMlxAffine(a, key, obj, why);
}

fn parseFp8(a: Allocator, obj: std.json.ObjectMap, why: *[]const u8) !?Spec {
    var br: u16 = 128;
    var bc: u16 = 128;
    if (obj.get("weight_block_size")) |v| if (v != .null) {
        if (v != .array or v.array.items.len != 2 or v.array.items[0] != .integer or v.array.items[1] != .integer) {
            why.* = "Day-0 FP8 weight_block_size must be a 2-element positive integer array";
            return null;
        }
        const r = v.array.items[0].integer;
        const c = v.array.items[1].integer;
        if (r < 16 or r > 256 or c < 16 or c > 256 or !isPowerOfTwoU16(@intCast(r)) or !isPowerOfTwoU16(@intCast(c))) {
            why.* = try std.fmt.allocPrint(a, "Day-0 FP8 weight_block_size [{d}, {d}] must be powers of two in 16..256", .{ r, c });
            return null;
        }
        br = @intCast(r);
        bc = @intCast(c);
    };
    return .{ .kind = .fp8, .bits = 8, .group_size = bc, .block_rows = br, .block_cols = bc };
}

fn parseNvfp4(a: Allocator, obj: std.json.ObjectMap, why: *[]const u8) !?Spec {
    if (obj.get("bits")) |v| {
        if (v != .integer or v.integer != 4) return refuse(a, "NVFP4 bits", "4", why);
    }
    if (obj.get("group_size")) |v| {
        if (v != .integer or v.integer != 16) return refuse(a, "NVFP4 group_size", "16", why);
    }
    return .{ .kind = .nvfp4, .bits = 4, .group_size = 16 };
}

fn parseMxfp4(a: Allocator, obj: std.json.ObjectMap, why: *[]const u8) !?Spec {
    if (obj.get("bits")) |v| {
        if (v != .integer or v.integer != 4) return refuse(a, "MXFP4 bits", "4", why);
    }
    if (obj.get("group_size")) |v| {
        if (v != .integer or v.integer != 32) return refuse(a, "MXFP4 group_size", "32", why);
    }
    return .{ .kind = .mxfp4, .bits = 4, .group_size = 32 };
}

fn parseExl3(a: Allocator, obj: std.json.ObjectMap, why: *[]const u8) !?Spec {
    var halves: u16 = 8;
    if (obj.get("bits")) |v| {
        if (v == .integer and v.integer >= 1 and v.integer <= 8) {
            halves = @intCast(v.integer * 2);
        } else if (v == .float and v.float >= 1.0 and v.float <= 8.0 and @floor(v.float * 2.0) == v.float * 2.0) {
            halves = @intFromFloat(v.float * 2.0);
        } else return refuse(a, "EXL3 bits", "1.0 to 8.0 in 0.5 steps", why);
    }
    var cb: exl3.Codebook = .mcg;
    if (getStr(obj, "codebook")) |s| {
        cb = std.meta.stringToEnum(exl3.Codebook, s) orelse return refuse(a, "EXL3 codebook", "inst3, mcg or mul1", why);
    }
    if (halves % 2 == 1 and cb == .inst3) return refuse(a, "EXL3 half-bit codebook", "mcg or mul1", why);
    return .{ .kind = .exl3, .bits = @intCast(halves / 2), .group_size = 128, .halves = halves, .exl3_codebook = cb };
}

fn parseExlr8(a: Allocator, obj: std.json.ObjectMap, why: *[]const u8) !?Spec {
    const bits: u32 = if (obj.get("bits")) |v| (if (v == .integer and v.integer >= 1 and v.integer <= 8) @intCast(v.integer) else return refuse(a, "EXLR8 bits", "1 to 8", why)) else 4;
    return .{ .kind = .exlr8, .bits = @intCast(bits), .group_size = 128 };
}

fn parseFitq(a: Allocator, obj: std.json.ObjectMap, why: *[]const u8) !?Spec {
    var code: fitq.Code = .t4;
    if (getStr(obj, "code")) |s| {
        code = fitq.Code.parse(s) orelse return refuse(a, "FITQ code", "t2, t2p5, t3, t3p5, t4, t5 or t6", why);
    }
    const spec = code.spec();
    return .{ .kind = .fitq, .bits = spec.half_bits / 2, .group_size = 16, .halves = spec.half_bits, .fitq_code = code };
}

fn parseMlxAffine(a: Allocator, key: []const u8, obj: std.json.ObjectMap, why: *[]const u8) !?Spec {
    const bits = needPosInt(a, obj, "bits", why) orelse return named(a, key, why);
    const group = needPosInt(a, obj, "group_size", why) orelse return named(a, key, why);
    if (!validMlxBits(bits)) return refuse(a, "quantization bits", "2, 3, 4, 6 or 8", why);
    if (!validMlxGroup(group)) return refuse(a, "quantization group_size", "32, 64 or 128", why);
    var has_overrides = false;
    var it = obj.iterator();
    while (it.next()) |e| {
        if (oneOf(e.key_ptr.*, &.{ "bits", "group_size", "mode", "quant_method" })) continue;
        const v = e.value_ptr.*;
        if (v == .bool and !v.bool) {
            has_overrides = true;
            continue;
        }
        if (v == .object) {
            if (getStr(v.object, "mode")) |m| if (!std.mem.eql(u8, m, "affine")) return refuse(a, "quantization mode", "\"affine\"", why);
            if (v.object.get("bits") != null) {
                const ob = needPosInt(a, v.object, "bits", why) orelse return named(a, e.key_ptr.*, why);
                if (!validMlxBits(ob)) return refuse(a, "quantization bits", "2, 3, 4, 6 or 8", why);
            }
            if (v.object.get("group_size") != null) {
                const og = needPosInt(a, v.object, "group_size", why) orelse return named(a, e.key_ptr.*, why);
                if (!validMlxGroup(og)) return refuse(a, "quantization group_size", "32, 64 or 128", why);
            }
            has_overrides = true;
            continue;
        }
        why.* = try std.fmt.allocPrint(a, "Day-0 does not implement {s} key \"{s}\"", .{ key, e.key_ptr.* });
        return null;
    }
    return .{ .kind = .mlx_affine, .bits = @intCast(bits), .group_size = @intCast(group), .has_overrides = has_overrides };
}

// ---------- Host-verified exact tile-dequant reference evaluators (all 8 codecs) ----------

/// Exact OCP FP4 E2M1 magnitude lookup table indexed by 3-bit unsigned code (sign bit handled separately).
pub const fp4_e2m1_mag = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

pub fn e2m1Value(nibble: u4) f32 {
    const v = fp4_e2m1_mag[nibble & 7];
    return if ((nibble & 8) != 0) -v else v;
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn dequantBf16(src: []const u16, out: []f32) void {
    std.debug.assert(src.len == out.len);
    for (src, out) |b, *o| o.* = bf16ToF32(b);
}

/// Exact blockwise OCP FP8 E4M3 dequantization using `weight_scale_inv` (DeepSeek-V3/V4.1/V4.2 layout).
pub fn dequantFp8Block(codes: []const u8, scale_inv: []const f32, rows: usize, cols: usize, block_r: usize, block_c: usize, out: []f32) void {
    std.debug.assert(rows > 0 and cols > 0 and block_r > 0 and block_c > 0);
    const sr = (rows - 1) / block_r + 1;
    const sc = (cols - 1) / block_c + 1;
    std.debug.assert(codes.len >= rows * cols and out.len >= rows * cols and scale_inv.len >= sr * sc);
    for (0..rows) |r| {
        const sr_idx = r / block_r;
        for (0..cols) |c| {
            const s = scale_inv[sr_idx * sc + (c / block_c)];
            out[r * cols + c] = exlr8.codec.e4m3Value(codes[r * cols + c]) * s;
        }
    }
}

/// Exact NVFP4 E2M1 row dequantization: E2M1 nibble * E4M3 group-16 scale * FP32 per-tensor scale.
pub fn dequantNvfp4Row(packed_u8: []const u8, group_scales_e4m3: []const u8, tensor_scale: f32, cols: usize, out: []f32) void {
    std.debug.assert(cols % 16 == 0 and packed_u8.len == cols / 2 and group_scales_e4m3.len == cols / 16);
    for (0..cols) |c| {
        const byte = packed_u8[c >> 1];
        const nib: u4 = @truncate(if ((c & 1) == 0) byte & 0x0F else (byte >> 4));
        const gs = exlr8.codec.e4m3Value(group_scales_e4m3[c / 16]);
        out[c] = e2m1Value(nib) * gs * tensor_scale;
    }
}

/// Exact MXFP4 E2M1 row dequantization: E2M1 nibble scaled by OCP E8M0 exponent per 32 elements.
pub fn dequantMxfp4Row(packed_u8: []const u8, group_scales_e8m0: []const u8, cols: usize, out: []f32) void {
    std.debug.assert(cols % 32 == 0 and packed_u8.len == cols / 2 and group_scales_e8m0.len == cols / 32);
    for (0..cols) |c| {
        const byte = packed_u8[c >> 1];
        const nib: u4 = @truncate(if ((c & 1) == 0) byte & 0x0F else (byte >> 4));
        out[c] = exlr8.codec.scaleQuantized(e2m1Value(nib), group_scales_e8m0[c / 32]);
    }
}

/// Exact MLX affine 2/3/4/6/8-bit packed u32 row dequantization (`q * scale + bias`).
pub fn dequantMlxAffineRow(packed_u32: []const u32, scales_bf16: []const u16, biases_bf16: []const u16, cols: usize, bits: u8, group: usize, out: []f32) void {
    std.debug.assert(bits >= 1 and bits <= 8 and group > 0 and cols % group == 0);
    const groups = cols / group;
    const need_words = (cols * @as(usize, bits) + 31) / 32;
    std.debug.assert(packed_u32.len >= need_words and scales_bf16.len >= groups and biases_bf16.len >= groups and out.len >= cols);
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    for (0..cols) |c| {
        const bit_pos = c * @as(usize, bits);
        const w_idx = bit_pos / 32;
        const shift: u5 = @intCast(bit_pos % 32);
        var q: u32 = (packed_u32[w_idx] >> shift) & mask;
        if (@as(usize, shift) + @as(usize, bits) > 32) {
            const hi_shift: u5 = @intCast(32 - @as(usize, shift));
            q |= (packed_u32[w_idx + 1] << hi_shift) & mask;
        }
        const g = c / group;
        out[c] = @as(f32, @floatFromInt(q)) * bf16ToF32(scales_bf16[g]) + bf16ToF32(biases_bf16[g]);
    }
}

/// Exact EXL3 16x16 tile dequantization delegating directly to `core/exl3_format.zig`.
pub fn dequantExl3Tile(w: exl3.Width, cb: exl3.Codebook, tile: []const i16, out: *[256]f32) void {
    var states: [256]u32 = undefined;
    var place: [256]exl3.Placement = undefined;
    exl3.tileStates(w, tile, &states);
    exl3.tilePlacement(&place);
    for (0..256) |p| {
        const v: f32 = @floatCast(exl3.codebookValue(cb, @intCast(states[p])));
        out[@as(usize, place[p].row) * 16 + place[p].col] = v;
    }
}

/// Exact EXLR8 16x16 tile dequantization delegating directly to `core/exlr8_codec.zig`.
pub fn dequantExlr8Tile(book: *const exlr8.codec.Codebook, k: u8, tile: []const u8, e8m0_row_scales: *const [16]u8, out: *[256]f32) void {
    var codes: [256]u8 = undefined;
    exlr8.codec.decodeTile(book, k, tile, &codes, 16);
    for (0..16) |r| {
        for (0..16) |c| {
            const idx = r * 16 + c;
            out[idx] = exlr8.codec.scaleQuantized(exlr8.codec.e4m3Value(codes[idx]), e8m0_row_scales[r]);
        }
    }
}

/// Exact FITQ 1.0 tile-row dequantization delegating directly to `core/fitq_decode.zig`.
pub fn dequantFitqRecord(r: *const fitq.Record, lo: usize, hi: usize, q_scratch: []u8, out_f32: []f32) void {
    fitq.decode.rows(r, lo, hi, q_scratch, out_f32);
}

fn mulChecked(a: usize, b: usize) error{Overflow}!usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

fn isPowerOfTwoU16(v: u16) bool {
    return v != 0 and (v & (v - 1)) == 0;
}

pub fn validMlxBits(b: u32) bool {
    return b == 2 or b == 3 or b == 4 or b == 6 or b == 8;
}

pub fn validMlxGroup(g: u32) bool {
    return g == 32 or g == 64 or g == 128;
}

fn oneOf(key: []const u8, names: []const []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, key, n)) return true;
    return false;
}

fn getStr(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn needPosInt(a: Allocator, o: std.json.ObjectMap, key: []const u8, why: *[]const u8) ?u32 {
    const v = o.get(key) orelse {
        why.* = std.fmt.allocPrint(a, "config.json has no {s}, and Day-0 assumes no default", .{key}) catch "missing key";
        return null;
    };
    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) {
        why.* = std.fmt.allocPrint(a, "Day-0 implements {s} a positive integer only", .{key}) catch "invalid int";
        return null;
    }
    return @intCast(v.integer);
}

fn named(a: Allocator, key: []const u8, why: *[]const u8) ?Spec {
    why.* = std.fmt.allocPrint(a, "{s}: {s}", .{ key, why.* }) catch why.*;
    return null;
}

fn refuse(a: Allocator, key: []const u8, want: []const u8, why: *[]const u8) ?Spec {
    why.* = std.fmt.allocPrint(a, "Day-0 implements {s} {s} only", .{ key, want }) catch "refused";
    return null;
}
