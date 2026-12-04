//! Weight panels for Xe2 DPAS. Each tile spans 16 output columns.
const std = @import("std");
const core = @import("core");
const store_mod = @import("xpu_store.zig");
const host_pool = @import("host_pool.zig");
const Dev = store_mod.Dev;

pub const Projection = struct {
    w: ?*anyopaque = null,
    s: ?*anyopaque = null,
    b: ?*anyopaque = null,
    n: usize = 0,
    k: usize = 0,
};

pub const PackJob = struct {
    w_in: []const u8,
    s_in: []const u8,
    b_in: []const u8,
    w_out: []u32,
    s_out: []u16,
    b_out: []u16,
    n: usize,
    groups: usize,
    nb_total: usize,
    per: usize,

    pub fn packRange(j: *const PackJob, nb_lo: usize, nb_hi: usize) void {
        const groups = j.groups;
        const words = groups * 4;
        for (nb_lo..nb_hi) |nb| for (0..groups) |g| {
            const tg = nb * groups + g;
            const wp = j.w_out[tg * 64 ..][0..64];
            const sp = j.s_out[tg * 16 ..][0..16];
            const bp = j.b_out[tg * 16 ..][0..16];
            for (0..16) |lane| {
                const col = nb * 16 + lane;
                if (col < j.n) {
                    const wbase = (col * words + g * 4) * 4;
                    wp[0 + lane] = std.mem.readInt(u32, j.w_in[wbase + 0 ..][0..4], .little);
                    wp[16 + lane] = std.mem.readInt(u32, j.w_in[wbase + 4 ..][0..4], .little);
                    wp[32 + lane] = std.mem.readInt(u32, j.w_in[wbase + 8 ..][0..4], .little);
                    wp[48 + lane] = std.mem.readInt(u32, j.w_in[wbase + 12 ..][0..4], .little);
                    const sb_off = (col * groups + g) * 2;
                    sp[lane] = std.mem.readInt(u16, j.s_in[sb_off..][0..2], .little);
                    bp[lane] = std.mem.readInt(u16, j.b_in[sb_off..][0..2], .little);
                } else {
                    wp[0 + lane] = 0;
                    wp[16 + lane] = 0;
                    wp[32 + lane] = 0;
                    wp[48 + lane] = 0;
                    sp[lane] = 0;
                    bp[lane] = 0;
                }
            }
        };
    }

    fn part(ctx: *const anyopaque, idx: usize) anyerror!void {
        const j: *const PackJob = @ptrCast(@alignCast(ctx));
        const lo = @min(j.nb_total, idx * j.per);
        j.packRange(lo, @min(j.nb_total, lo + j.per));
    }
};

/// Pack row-major `[n, k]` Projection weights into `[ceil(n/16), k/32, 4, 16]` coalesced Xe2 DPAS tile layout and upload.
pub fn packAndUploadQ4(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, w_raw: []const u8, s_raw: []const u8, b_raw: []const u8, n: usize, k: usize) !Projection {
    if (k == 0 or k % 32 != 0) return error.UnexpectedTensor;
    const groups = k / 32;
    const nb_total = (n + 15) / 16;
    const w_out = try gpa.alloc(u32, nb_total * groups * 64);
    defer gpa.free(w_out);
    const s_out = try gpa.alloc(u16, nb_total * groups * 16);
    defer gpa.free(s_out);
    const b_out = try gpa.alloc(u16, nb_total * groups * 16);
    defer gpa.free(b_out);
    const n_parts = if (pool != null and nb_total >= 128) @min(@as(usize, 32), nb_total / 32) else 1;
    const job: PackJob = .{ .w_in = w_raw, .s_in = s_raw, .b_in = b_raw, .w_out = w_out, .s_out = s_out, .b_out = b_out, .n = n, .groups = groups, .nb_total = nb_total, .per = (nb_total + n_parts - 1) / n_parts };
    if (n_parts > 1) try pool.?.run(n_parts, .{ .ctx = &job, .run = PackJob.part }) else job.packRange(0, nb_total);
    return .{ .w = try d.upload(std.mem.sliceAsBytes(w_out)), .s = try d.upload(std.mem.sliceAsBytes(s_out)), .b = try d.upload(std.mem.sliceAsBytes(b_out)), .n = n, .k = k };
}

pub fn packTiles(comptime bytes_per_value: usize, source: []const u8, output: []u8, n: usize, k: usize) void {
    const groups = k / 32;
    const words = 32 * bytes_per_value / 4;
    for (0..(n + 15) / 16) |nb| for (0..groups) |group| {
        const tile = output[((nb * groups + group) * words * 16 * 4)..];
        for (0..words) |word| for (0..16) |lane| {
            const col = 16 * nb + lane;
            const dst = tile[(16 * word + lane) * 4 ..][0..4];
            if (col < n) {
                const src = (col * k + group * 32) * bytes_per_value + word * 4;
                @memcpy(dst, source[src..][0..4]);
            } else @memset(dst, 0);
        };
    };
}

pub fn dense(gpa: std.mem.Allocator, d: *store_mod.Dev, source: []const u8, n: usize, k: usize) !Projection {
    if (n == 0 or k == 0 or k % 32 != 0 or source.len != n * k * 2) return error.UnexpectedTensor;
    const packed_weights = try gpa.alloc(u8, ((n + 15) / 16) * 16 * k * 2);
    defer gpa.free(packed_weights);
    packTiles(2, source, packed_weights, n, k);
    return .{ .w = try d.upload(packed_weights), .n = n, .k = k };
}

pub fn rows(store: *store_mod.Store, prefix: []const u8, n: usize, k: usize) ![]const u8 {
    var buf: [256]u8 = undefined;
    const t = try store.hold(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}));
    if (!t.is(.bf16, &.{ n, k }) or t.bytes.len != n * k * 2) {
        std.log.err("{s}.weight: expected BF16 [{d}, {d}], got {t} {any}", .{ prefix, n, k, t.dtype, t.shape[0..t.rank] });
        return error.UnexpectedTensor;
    }
    return t.bytes;
}

pub fn experts(gpa: std.mem.Allocator, d: *store_mod.Dev, store: *store_mod.Store, mlp: []const u8, projection: []const u8, n: usize, k: usize, first: usize, count: usize) !Projection {
    if (n == 0 or k == 0 or n % 128 != 0 or k % 128 != 0) return error.UnexpectedTensor;
    const bytes_per_expert = n * k;
    const scales_per_expert = (n / 128) * (k / 128);
    const packed_weights = try gpa.alloc(u8, count * bytes_per_expert);
    defer gpa.free(packed_weights);
    const scales = try gpa.alloc(f32, count * scales_per_expert);
    defer gpa.free(scales);
    var buf: [256]u8 = undefined;
    for (0..count) |i| {
        const key = try std.fmt.bufPrint(&buf, "{s}.experts.{d}.{s}", .{ mlp, first + i, projection });
        const t = try core.quant.fp8.read(store, key, n, k, .f32, null);
        packTiles(1, t.weight.bytes, packed_weights[i * bytes_per_expert ..][0..bytes_per_expert], n, k);
        try core.quant.fp8.widen(t.scale_inv, scales[i * scales_per_expert ..][0..scales_per_expert], true);
    }
    return .{ .w = try d.upload(packed_weights), .s = try d.upload(std.mem.sliceAsBytes(scales)), .n = n, .k = k };
}

test "Xe2 compact tiles retain code bytes, packed pairs and the tail column" {
    var source: [17 * 64]u8 = undefined;
    for (&source, 0..) |*value, i| value.* = @truncate(i * 19 + i / 32);
    var tiled: [32 * 64]u8 = undefined;
    inline for (.{ 1, 2 }) |bytes_per_value| {
        packTiles(bytes_per_value, &source, &tiled, 17, 64 / bytes_per_value);
        const words = 32 * bytes_per_value / 4;
        for (0..17) |row| for (0..16) |word| {
            const offset = ((row / 16) * 16 * 16 + (word / words) * words * 16 + (word % words) * 16 + row % 16) * 4;
            try std.testing.expectEqualSlices(u8, source[row * 64 + word * 4 ..][0..4], tiled[offset..][0..4]);
        };
        try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, tiled[16 * 64 + 4 ..][0..4]);
    }
}
