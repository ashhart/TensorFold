//! Declarative CUDA launch geometry (`// MYELIN_BLOCK:` / `// MYELIN_SMEM:`) parser and fail-closed validator.
const std = @import("std");
const abi = @import("../abi.zig");

pub const LaunchSpec = struct {
    has_block: bool = false,
    bx: u32 = 0,
    by: u32 = 1,
    bz: u32 = 1,
    smem_bytes: u32 = 0,

    pub fn resolveBlock(s: LaunchSpec, def_x: u32, def_y: u32, def_z: u32) abi.Dim3 {
        if (!s.has_block or s.bx == 0) return .{ .x = def_x, .y = def_y, .z = def_z };
        return .{ .x = s.bx, .y = @max(s.by, 1), .z = @max(s.bz, 1) };
    }

    pub fn totalThreads(s: LaunchSpec) ?u64 {
        if (!s.has_block) return 0;
        const xy = std.math.mul(u64, s.bx, @max(s.by, 1)) catch return null;
        return std.math.mul(u64, xy, @max(s.bz, 1)) catch return null;
    }
};

/// Parses `// MYELIN_BLOCK: X[,Y[,Z]]` (or `// MYELIN_TG:`) and `// MYELIN_SMEM: BYTES` (or `// MYELIN_TGEM:`).
pub fn parseLaunchSpec(src: []const u8) LaunchSpec {
    var out: LaunchSpec = .{};
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        const blk_tag: ?[]const u8 = if (std.mem.indexOf(u8, line, "MYELIN_BLOCK:") != null)
            "MYELIN_BLOCK:"
        else if (std.mem.indexOf(u8, line, "MYELIN_TG:") != null)
            "MYELIN_TG:"
        else
            null;
        if (blk_tag) |tag| {
            const pos = std.mem.indexOf(u8, line, tag).?;
            const rest = std.mem.trim(u8, line[pos + tag.len ..], " \t");
            var parts = std.mem.splitScalar(u8, rest, ',');
            var dims = [3]u32{ 0, 1, 1 };
            var i: usize = 0;
            while (parts.next()) |p| : (i += 1) {
                if (i >= 3) break;
                dims[i] = std.fmt.parseInt(u32, std.mem.trim(u8, p, " \t;"), 10) catch 0;
            }
            if (!out.has_block and dims[0] > 0) {
                out.has_block = true;
                out.bx = dims[0];
                out.by = @max(dims[1], 1);
                out.bz = @max(dims[2], 1);
            }
        }
        const sm_tag: ?[]const u8 = if (std.mem.indexOf(u8, line, "MYELIN_SMEM:") != null)
            "MYELIN_SMEM:"
        else if (std.mem.indexOf(u8, line, "MYELIN_TGEM:") != null)
            "MYELIN_TGEM:"
        else
            null;
        if (sm_tag) |tag| {
            const pos = std.mem.indexOf(u8, line, tag).?;
            const rest = std.mem.trim(u8, line[pos + tag.len ..], " \t;");
            const end = std.mem.indexOfAny(u8, rest, " \t;") orelse rest.len;
            if (std.fmt.parseInt(u32, rest[0..end], 10)) |v| out.smem_bytes = v else |_| {}
        }
    }
    return out;
}

/// Fail-closed validation against kernel max threads per block and device opt-in shared memory cap.
pub fn validateLaunchSpec(spec: LaunchSpec, max_threads: u32, max_smem_bytes: u32) ?[]const u8 {
    if (spec.has_block) {
        const cap: u64 = @min(@as(u64, max_threads), 1024);
        const y: u64 = @max(spec.by, 1);
        const z: u64 = @max(spec.bz, 1);
        if (spec.bx == 0) return "MYELIN_BLOCK must specify positive dimensions";
        if (spec.bx > cap or y > cap or z > cap) return "MYELIN_BLOCK exceeds kernel maxThreadsPerBlock";
        const tot = spec.totalThreads() orelse return "MYELIN_BLOCK exceeds kernel maxThreadsPerBlock";
        if (tot == 0) return "MYELIN_BLOCK must specify positive dimensions";
        if (tot > cap) return "MYELIN_BLOCK exceeds kernel maxThreadsPerBlock";
    }
    if (spec.smem_bytes > max_smem_bytes) return "MYELIN_SMEM exceeds device maxSharedMemoryPerBlockOptin";
    if (spec.smem_bytes % 16 != 0) return "MYELIN_SMEM must be a multiple of 16 bytes";
    return null;
}

/// Static safety check ensuring candidate source defines the expected `extern "C" __global__` entry point.
pub fn validateCudaSource(src: []const u8, entry: []const u8) ?[]const u8 {
    if (src.len == 0 or src.len > 128 * 1024) return "CUDA source empty or exceeds 128 KiB limit";
    if (std.mem.indexOf(u8, src, entry) == null) return "CUDA source missing required entry symbol";
    if (std.mem.indexOf(u8, src, "__global__") == null) return "CUDA source missing __global__ kernel qualifier";
    if (std.mem.indexOf(u8, src, "#include") != null) return "CUDA Myelin sandbox disallows #include directives (self-contained source only)";
    return null;
}

test "cuda launch spec parser and fail-closed validator" {
    const s = parseLaunchSpec("// MYELIN_BLOCK: 256, 1, 1\n// MYELIN_SMEM: 8192\nextern \"C\" __global__ void k() {}");
    try std.testing.expect(s.has_block);
    try std.testing.expectEqual(@as(u32, 256), s.bx);
    try std.testing.expectEqual(@as(u32, 8192), s.smem_bytes);
    try std.testing.expectEqual(@as(?[]const u8, null), validateLaunchSpec(s, 1024, 98304));
    try std.testing.expect(validateLaunchSpec(s, 128, 98304) != null);
    try std.testing.expect(validateLaunchSpec(s, 1024, 4096) != null);
    try std.testing.expectEqual(@as(?[]const u8, null), validateCudaSource("extern \"C\" __global__ void cuda_silu_mul() {}", "cuda_silu_mul"));
    try std.testing.expect(validateCudaSource("#include <stdio.h>\n__global__ void cuda_silu_mul() {}", "cuda_silu_mul") != null);
    const ovf: LaunchSpec = .{ .has_block = true, .bx = 0xffff_ffff, .by = 0xffff_ffff, .bz = 0xffff_ffff };
    try std.testing.expectEqual(@as(?u64, null), ovf.totalThreads());
    try std.testing.expect(validateLaunchSpec(ovf, 1024, 98304) != null);
    try std.testing.expect(validateLaunchSpec(.{ .has_block = true, .bx = 1, .by = 1025, .bz = 1 }, 1024, 98304) != null);
}
