//! Synthetic TFPN bytes and a counting CUDA allocator for TFQ3 family-admission tests.
const std = @import("std");
const f = @import("tfq3_format");

pub fn table(marked: bool) [16384]u8 {
    var b: [16384]u8 = @splat(0);
    std.mem.writeInt(u32, b[0..4], f.magic_tables, .little);
    std.mem.writeInt(u32, b[4..8], 3, .little);
    if (marked) {
        std.mem.writeInt(u32, b[32..36], 0x31535254, .little);
        std.mem.writeInt(u32, b[36..40], 1, .little);
    }
    return b;
}

pub fn shard(a: std.mem.Allocator, r: u32, c: u32, name: []const u8) ![]u8 {
    const count = @as(u64, r) * c / 8;
    const b = try a.alloc(u8, std.mem.alignForward(usize, 32768 + @as(usize, @intCast(count)) * 4, 16384));
    @memset(b, 0);
    const h: f.NonMoeHeader = .{ .magic = f.magic_nonmoe, .version = 3, .num_tensors = 1, .pad0 = 0, .off_meta = 64, .off_scales = 16384, .off_weights = 32768, .total_scale_halfs = (r / 128) * (c / 128), .total_weight_words = count, .pad1 = 0 };
    @memcpy(b[0..64], std.mem.asBytes(&h));
    @memcpy(b[64..][0..name.len], name);
    std.mem.writeInt(u32, b[144..148], r, .little);
    std.mem.writeInt(u32, b[148..152], c, .little);
    std.mem.writeInt(u32, b[152..156], 4, .little);
    std.mem.writeInt(u64, b[168..176], count, .little);
    return b;
}
