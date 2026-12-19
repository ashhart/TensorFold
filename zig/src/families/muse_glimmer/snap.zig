//! Muse Glimmer 1.5 prompt-cache states: sliding-window rings + full-attention paged KV up to position `at`.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const mdl = @import("model.zig");
const kern = @import("kernels.zig");

pub const Saved = struct {
    id: u64 = 0,
    at: u32,
    buf: cuda.DeviceBuffer,
};

pub fn tail(at: usize) usize {
    return @min(at, c.sliding_window - 1);
}

pub fn bytesFor(at: usize, kv_w: usize) u64 {
    const rb: u64 = kv_w * 2;
    const sliding_b: u64 = @as(u64, mdl.sliding_layers) * 2 * tail(at) * rb;
    const full_b: u64 = @as(u64, mdl.full_layers) * 2 * at * rb;
    return sliding_b + full_b;
}

pub fn bytes(at: usize) u64 {
    return bytesFor(at, mdl.kv_width);
}

pub fn each(m: *const mdl.Model, slot: usize, at: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), dev: u64, off: usize, len: usize) anyerror!void) !void {
    if (at > m.caps[slot]) return error.PastPages;
    const rb: usize = m.w.kv_width * 2;
    var off: usize = 0;
    // 1. Sliding rings: last tail(at) positions per layer, K then V
    const t = tail(at);
    for (0..mdl.sliding_layers) |l| {
        for ([_]bool{ false, true }) |val| {
            const base = m.ringOf(l, val) + slot * mdl.ring * rb;
            var p = at - t;
            while (p < at) {
                const row = p % mdl.ring;
                const run = @min(at - p, mdl.ring - row);
                try f(ctx, base + row * rb, off, run * rb);
                off += run * rb;
                p += run;
            }
        }
    }
    // 2. Full layers: positions [0, at) through slot page table
    const page_bytes = m.pageElems() * 2;
    const per = m.perSlot();
    for (0..mdl.full_layers) |fl| {
        for ([_]bool{ false, true }) |val| {
            const layer_off = (2 * fl + @intFromBool(val)) * kern.page * rb;
            var p: usize = 0;
            while (p < at) {
                const pg = m.ids[slot * per + p / kern.page];
                const into = p % kern.page;
                const run = @min(at - p, kern.page - into);
                const dev = m.arena + @as(u64, pg) * page_bytes + layer_off + into * rb;
                try f(ctx, dev, off, run * rb);
                off += run * rb;
                p += run;
            }
        }
    }
}

const Copy = struct { d: *const cuda.Driver, s: cuda.Stream, buf: u64, out: bool };

fn copyRun(cp: Copy, dev: u64, off: usize, len: usize) anyerror!void {
    const src = if (cp.out) dev else cp.buf + off;
    const dst = if (cp.out) cp.buf + off else dev;
    try cp.d.check(cp.d.api.cuMemcpyDtoDAsync_v2(dst, src, len, cp.s.handle), "cuMemcpyDtoDAsync");
}

pub fn save(gpa: std.mem.Allocator, m: *const mdl.Model, s: cuda.Stream, slot: usize, at: u32) !*Saved {
    const n: usize = @intCast(bytesFor(at, m.w.kv_width));
    var buf = try cuda.DeviceBuffer.alloc(m.d, @max(n, 256));
    errdefer buf.free();
    if (n > 0) try each(m, slot, at, Copy{ .d = m.d, .s = s, .buf = buf.ptr, .out = true }, copyRun);
    try s.synchronize();
    const saved = try gpa.create(Saved);
    saved.* = .{ .at = at, .buf = buf };
    return saved;
}

pub fn restore(m: *const mdl.Model, s: cuda.Stream, slot: usize, saved: *const Saved) !void {
    if (saved.at == 0) return;
    try each(m, slot, saved.at, Copy{ .d = m.d, .s = s, .buf = saved.buf.ptr, .out = false }, copyRun);
}

pub fn drop(gpa: std.mem.Allocator, saved: *Saved) void {
    var s = saved;
    s.buf.free();
    gpa.destroy(s);
}

test "snapshot byte size matches run total" {
    const at: usize = 2500;
    try std.testing.expectEqual(@as(u64, 39 * 2 * 2047 * 512 + 13 * 2 * 2500 * 512), bytes(at));
}
