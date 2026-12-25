//! A saved cut back into the paged store: pages it still holds are used, others uploaded, then all of it shows.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const radix = @import("prompt_radix.zig");
const manifest = @import("page_disk_manifest.zig");
const Codec = @import("prompt_page_disk.zig").Codec;

/// `src` has the cut's `at`, its manifest `state()`, and `pages()` payloads: `size(i)` and checked `page(i)`.
pub fn into(s: *radix.Store, codec: Codec, q: radix.Query, src: anytype) !void {
    const tree = &s.tree;
    const state = src.state();
    const n = src.at / s.rules.page * tree.per;
    if (state.len < @sizeOf(manifest.Header)) return error.Corrupt;
    const header = std.mem.bytesToValue(manifest.Header, state[0..@sizeOf(manifest.Header)]);
    const saved_pages = header.saved / codec.page_bytes + @intFromBool(header.saved % codec.page_bytes != 0);
    if (saved_pages > src.pages()) return error.Corrupt;
    const data_pages = src.pages() - @as(usize, @intCast(saved_pages));
    const view = try manifest.parse(tree.gpa, state, n, s.decl.specs.len, s.legacy, data_pages, tree.pages.bytes);
    defer tree.gpa.free(view.descriptors);
    for (0..data_pages) |i| if (src.size(i) != codec.page_bytes) return error.Corrupt;
    for (view.descriptors, s.decl.specs, 0..) |d, spec, g| {
        if (spec.make == .copied) {
            const expected = s.decl.hooks.?.vtable.bytes(s.decl.hooks.?.ptr, @intCast(g), src.at);
            if (d.base != 0 or d.bytes != expected) return error.Corrupt;
        } else if (d.bytes != 0 or spec.rows == 0 or @as(u64, d.base) * spec.rows > src.at) return error.Corrupt;
    }
    if (if (s.find(q)) |f| f.at() >= src.at else false) return;
    const k: radix.Key = .{ .tokens = q.key, .images = q.images, .ns = .{ .namespace = q.namespace, .salt = q.salt, .frame = q.frame } };
    var prefix: std.ArrayList(u32) = .empty;
    defer prefix.deinit(tree.gpa);
    if (tree.deepestPage(k, src.at, s.resumableForDisk(q))) |hit| try tree.takeTo(hit, &prefix);
    const reused = prefix.items.len;
    defer for (prefix.items[0..reused]) |id| tree.pages.vtable.release(tree.pages.ptr, id);
    if (!s.diskRoom(q)) return error.Budget;
    const fresh = try tree.gpa.alloc(u32, data_pages - reused);
    defer tree.gpa.free(fresh);
    if (!tree.pages.vtable.hold.?(tree.pages.ptr, fresh)) return error.Budget;
    var adopted_parts = false;
    defer for (fresh, 0..) |id, i| {
        if (!adopted_parts or i < n - reused) tree.pages.vtable.release(tree.pages.ptr, id);
    };
    for (fresh, reused..) |id, i| try codec.write_page(codec.ctx, id, try src.page(i));
    try prefix.appendSlice(tree.gpa, fresh[0 .. n - reused]);
    var saved: ?pc.Saved = if (s.legacy) try codec.state_blank.?(codec.ctx, src.at, header.saved) else null;
    errdefer if (saved) |v| tree.family.vtable.drop(tree.family.ptr, v);
    if (saved) |sv| {
        var off: u64 = 0;
        for (data_pages..src.pages()) |i| {
            if (src.size(i) != @min(codec.page_bytes, header.saved - off)) return error.Corrupt;
            try codec.write_state.?(codec.ctx, sv, off, try src.page(i));
            off += src.size(i);
        }
        try codec.state_finish.?(codec.ctx, sv);
    }
    const last = try tree.gpa.dupe(u32, q.key);
    errdefer tree.gpa.free(last);
    const ps = try tree.gpa.alloc(radix.Parts.Part, view.descriptors.len);
    errdefer tree.gpa.free(ps);
    var done: usize = 0;
    errdefer for (ps[0..done]) |part| tree.gpa.free(part.ids);
    var index: usize = n;
    for (ps, view.descriptors) |*p, d| {
        p.* = .{ .base = d.base, .ids = try tree.gpa.dupe(u32, fresh[index - reused ..][0..d.count]), .bytes = d.bytes };
        index += d.count;
        done += 1;
    }
    try tree.holds.reserve(tree.gpa, index - n);
    const path = try tree.gpa.alloc(u32, n);
    defer tree.gpa.free(path);
    var key = k;
    key.tokens = q.key[0 .. src.at + s.rules.lookahead];
    const node = try tree.insert(key, prefix.items, path);
    if (node.entry != null) return error.PageDiskExisting;
    if (s.page_only) {
        tree.gpa.free(last);
        tree.gpa.free(ps);
        return;
    }
    for (fresh[n - reused ..]) |id| tree.holds.adoptHeldAssumeCapacity(id);
    node.entry = .{ .saved = saved, .parts = ps, .bytes = if (s.legacy) tree.family.vtable.bytes(tree.family.ptr, src.at) else 0, .born = q.prompt_len, .used = tree.clock, .last = last, .shared = view.header.shared != 0 };
    saved = null;
    adopted_parts = true;
    tree.snaps += 1;
}
