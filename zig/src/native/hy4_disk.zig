//! Hy4 kept states through the established native Metal row store.
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const rows = api.prompt_cache.rows;
const hy4 = tf.hy4_flash;
const snapshot = hy4.snapshot;
const disk_identity = @import("disk_identity.zig");
const Allocator = std.mem.Allocator;

pub const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };

fn metal(ptr: *anyopaque) *hy4.Metal {
    return @ptrCast(@alignCast(ptr));
}

fn state(saved: api.prompt_cache.Saved) *snapshot.State {
    return @ptrCast(@alignCast(saved));
}

fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
    return snapshot.appendParts(metal(ptr), at, out, a);
}

const kept_disk = @import("kept_disk.zig");

fn gather(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
    _ = ptr;
    const st = state(saved);
    try kept_disk.checkRanges(st.bytes, ranges, out.len, error.BadKeptRange);
    kept_disk.copyOut(st.buf.contents()[0..st.bytes], ranges, out);
}

fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    return @ptrCast(try snapshot.blank(metal(ptr), at));
}

fn scatter(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    const self = metal(ptr);
    const st = state(saved);
    try kept_disk.checkRanges(st.bytes, ranges, in.len, error.SnapshotSize);
    const bytes = st.buf.contents()[0..st.bytes];
    const hdr_size = @sizeOf(hy4.snapshot_layout.Header);
    if (st.bytes < hdr_size) return error.SnapshotSize;
    // Validate any incoming header bytes (even across split ranges) before writing into st.buf.
    var hdr_bytes: [hdr_size]u8 = bytes[0..hdr_size].*;
    var hdr_touched = false;
    var at: usize = 0;
    for (ranges) |r| {
        const n: usize = @intCast(r.len);
        if (r.off < hdr_size and n > 0) {
            const dst: usize = @intCast(r.off);
            const take = @min(n, hdr_size - dst);
            @memcpy(hdr_bytes[dst..][0..take], in[at..][0..take]);
            hdr_touched = true;
        }
        at += n;
    }
    if (hdr_touched) _ = try snapshot.decodeHeaderBytes(self, &hdr_bytes, st);
    kept_disk.copyIn(bytes, ranges, in);
}

/// Checkpoint, kernel sources, device, layout and resolved serving profile partition every persisted image.
pub fn identity(self: *hy4.Metal, io: std.Io, a: Allocator, dir: []const u8) !u64 {
    var h = std.hash.Wyhash.init(0x687934);
    try @import("sys").file_identity.current(&h, a, io);
    try disk_identity.checkpoint(&h, a, io, dir);
    const kernel_hash = snapshot.sourceHash();
    const words = [_]u64{
        kernel_hash,
        hy4.key_width,
        hy4.window,
        hy4.prompt_rows,
        hy4.max_window,
        hy4.draft_stride,
        self.capacity,
        self.vocab,
        self.sliding.len,
        self.draft.width,
        @intFromBool(self.device.tensorUnits()),
        @intFromBool(self.model.common.rows != null),
    };
    h.update(std.mem.sliceAsBytes(&words));
    var sparse: u32 = 0;
    for (self.sliding) |slide| sparse += @intFromBool(!slide);
    h.update(std.mem.asBytes(&sparse));
    disk_identity.machine(&h, std.mem.span(self.device.name()));
    disk_identity.profile(&h, .{ .family = "hy_v4_flash", .backend = "metal" });
    return h.final();
}

pub fn attach(self: *hy4.Metal, io: std.Io, a: Allocator, o: api.Open, root: []const u8, store: *api.prompt_cache.Store, longest: u32) !void {
    const id = try identity(self, io, a, o.dir);
    var opts = kept_disk.openOptions(o, root, id, store.rules, longest);
    opts.max_age_s = 0;
    opts.reclaim_others = false;
    const r = try rows.attach(self.gpa, store, opts);
    std.log.info("hy4: conversation states on disk in {s} ({d} states, {d} MiB)", .{ r.dir, r.states.items.len, r.held() >> 20 });
}
