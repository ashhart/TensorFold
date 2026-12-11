//! A stream's state after its first `at` positions on the host (a kept prompt prefix), and back into a new stream.
const std = @import("std");
const cuda = @import("cuda");
const model = @import("model.zig");
const state = @import("state.zig");
const hca = @import("hca.zig");
const Paging = @import("pages.zig").Paging;

/// The rows a later row reads, copied out: every layer's in `runs` order.
pub const Saved = struct { at: usize, bytes: []u8, id: u64 = 0 }; // id: the other rank's copy (backend.save), 0 alone

/// A device run of a stream's state.
const Run = struct { ptr: u64, len: usize };

/// Each layer's runs: HCA's blocks, last 127 keys and open block's compressor rows; DSA's latent rows and index keys.
fn runs(m: *const model.Model, st: *const model.Stream, at: usize, out: *std.ArrayList(Run), gpa: std.mem.Allocator) !void {
    const c = &m.w.config;
    const key: usize = @as(usize, c.hca.head_dim) * 2;
    const comp: usize = 2 * @as(usize, c.hca.head_dim) * 4;
    const row: usize = (@as(usize, c.mla.kv_lora) + c.mla.rope) * 2;
    const s = m.store;
    for (st.layers) |l| switch (l) {
        .hca => |h| {
            try out.append(gpa, .{ .ptr = h.store, .len = at / hca.ratio * key });
            const w0 = at - @min(at, hca.window - 1);
            for (state.pieces(w0, at - w0, s.windowRing())) |p| if (p.n > 0) {
                try out.append(gpa, .{ .ptr = h.store + (s.compressed() + p.at) * key, .len = p.n * key });
            };
            const b0 = at / hca.ratio * hca.ratio;
            for (state.pieces(b0, at - b0, s.stRing())) |p| if (p.n > 0) {
                try out.append(gpa, .{ .ptr = h.st + p.at * comp, .len = p.n * comp });
            };
        },
        .dsa => |x| {
            if (st.table == 0) {
                try out.append(gpa, .{ .ptr = x.cache, .len = at * row });
            } else for (st.lease.ids.items[0..Paging.pages(at)], 0..) |id, i| {
                const n = @min(Paging.rows, at - i * Paging.rows);
                try out.append(gpa, .{ .ptr = x.cache + @as(usize, id) * m.paging.?.step() * row, .len = n * row });
            }
            try out.append(gpa, .{ .ptr = x.ixk, .len = at * @as(usize, c.index.dim) * 2 });
        },
    };
}

/// The bytes `save` copies at `at`: `runs`' lengths, without a stream.
pub fn bytes(m: *const model.Model, at: usize) u64 {
    const c = &m.w.config;
    const key: usize = @as(usize, c.hca.head_dim) * 2;
    const comp: usize = 2 * @as(usize, c.hca.head_dim) * 4;
    const row: usize = (@as(usize, c.mla.kv_lora) + c.mla.rope) * 2;
    var n: usize = 0;
    for (m.plan.layers[0..c.layers]) |l| n += switch (l.attention) {
        .hca => (at / hca.ratio + @min(at, hca.window - 1)) * key + at % hca.ratio * comp,
        .dsa => at * (row + @as(usize, c.index.dim) * 2),
    };
    return n;
}

/// `st`'s first `at` positions (all it holds) on the host, after its work.
pub fn save(gpa: std.mem.Allocator, m: *model.Model, st: *const model.Stream, at: usize) !*Saved {
    if (at == 0 or at != st.len) return error.SnapPosition;
    var list: std.ArrayList(Run) = .empty;
    defer list.deinit(gpa);
    try runs(m, st, at, &list, gpa);
    var total: usize = 0;
    for (list.items) |r| total += r.len;
    if (total != bytes(m, at)) return error.SnapShape;
    const k = try gpa.create(Saved);
    errdefer gpa.destroy(k);
    k.* = .{ .at = at, .bytes = try gpa.alloc(u8, total) };
    errdefer gpa.free(k.bytes);
    try m.s.synchronize();
    var off: usize = 0;
    for (list.items) |r| {
        const b: cuda.DeviceBuffer = .{ .d = m.d, .ptr = r.ptr, .len = r.len, .borrowed = true };
        try b.download(0, k.bytes[off..][0..r.len]);
        off += r.len;
    }
    return k;
}

/// A new stream (none of its positions fed) at `k`'s positions, as the stream it was saved from.
pub fn restore(gpa: std.mem.Allocator, m: *model.Model, st: *model.Stream, k: *const Saved) !void {
    if (st.len != 0 or k.at > st.cap) return error.SnapPosition;
    var list: std.ArrayList(Run) = .empty;
    defer list.deinit(gpa);
    try runs(m, st, k.at, &list, gpa);
    var off: usize = 0;
    for (list.items) |r| off += r.len;
    if (off != k.bytes.len) return error.SnapShape;
    try m.s.synchronize();
    off = 0;
    for (list.items) |r| {
        const b: cuda.DeviceBuffer = .{ .d = m.d, .ptr = r.ptr, .len = r.len, .borrowed = true };
        try b.upload(0, k.bytes[off..][0..r.len]);
        off += r.len;
    }
    st.len = k.at;
}

pub fn drop(gpa: std.mem.Allocator, k: *Saved) void {
    gpa.free(k.bytes);
    gpa.destroy(k);
}
