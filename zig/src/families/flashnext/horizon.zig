//! `--horizon-kv`: attention keys and values past the newest window on SSD, read back bit for bit.
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const page = @import("horizon_page.zig");
const folder = @import("horizon_folder.zig");
const Engine = @import("engine.zig").Engine;
const Session = @import("session.zig").Session;
const shape_mod = @import("flashnext_memory").shape;
const Buf = fz.Buf;

pub const File = page.store.File;
const Rows = page.store.Rows;
/// Threads a gather or a move copies on.
const WORKERS = 6;

/// What a paged engine owns: the folder its conversations' files are made in and the threads that copy.
pub const Home = struct {
    gpa: std.mem.Allocator,
    dir: c_int,
    pool: *page.host_pool.Pool,

    /// Refuses a link, a folder others may write in, or one that can't keep, clone and delete a file.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !*Home {
        if (comptime !folder.posix) return error.HorizonUnsupported;
        const name = try gpa.dupeSentinel(u8, bare(path), 0);
        defer gpa.free(name);
        const dir = std.c.open(name, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true, .NOFOLLOW = true }, @as(std.c.mode_t, 0));
        if (dir < 0) return error.HorizonOpen;
        errdefer _ = std.c.close(dir);
        if (!folder.apfs(dir)) return error.HorizonClone;
        if (!folder.private(dir)) return error.HorizonFolder;
        try probe(dir);
        folder.sweep(gpa, io, dir); // last: a folder that is refused stays as it was
        const pool = try page.host_pool.Pool.create(gpa, io);
        errdefer pool.destroy();
        const h = try gpa.create(Home);
        h.* = .{ .gpa = gpa, .dir = dir, .pool = pool };
        return h;
    }

    /// `path` without the slashes and dots at its end, which would follow a link that is its last part.
    fn bare(path: []const u8) []const u8 {
        var p = path;
        while (true) {
            const t = std.mem.trimEnd(u8, p, "/");
            if (t.len == 0) return p[0..@min(p.len, 1)];
            if (!std.mem.endsWith(u8, t, "/.")) return t;
            p = t[0 .. t.len - 1];
        }
    }

    /// One block written, cloned and read back from the clone.
    fn probe(dir: c_int) !void {
        const f = try File.create(dir, .{ .layers = 1, .heads = 1, .row = 16, .cap = 4 });
        defer f.close();
        var bytes: [128]u8 = undefined;
        for (&bytes, 0..) |*b, i| b.* = @truncate(i * 37 + 11);
        try f.write(0, 0, 1, .{ .keys = &bytes, .vals = bytes[64..], .stride = 4 }, 0);
        const g = try f.clone();
        defer g.close();
        var back: [128]u8 = @splat(0);
        try g.read(0, 0, 1, .{ .keys = &back, .vals = back[64..], .stride = 4 }, 0);
        if (!std.mem.eql(u8, &bytes, &back)) return error.HorizonRead;
    }

    pub fn deinit(h: *Home) void {
        h.pool.destroy();
        if (comptime folder.posix) _ = std.c.close(h.dir);
        h.gpa.destroy(h);
    }
};

/// One conversation's file and stage: one layer's keys and values over the context, where a gather puts rows.
pub const Paged = struct {
    page: page.Page,
    keys: Buf,
    vals: Buf,
    shape: mtl.Buffer, // Kc_shape over the stage

    pub fn init(gpa: std.mem.Allocator, e: *Engine, s: *Session, home: *Home) !*Paged {
        const sh = e.r.shape;
        const cap = s.m.cap;
        if (s.m.has_mtp or e.r.fsr == null or e.r.sel == null) return error.HorizonUnsupported;
        const bytes = sh.kv_heads * cap * sh.head_dim * 2;
        const keys = try s.buffer(gpa, e, bytes);
        const vals = try s.buffer(gpa, e, bytes);
        const dims = try s.buffer(gpa, e, 16);
        @memcpy(dims.b.slice(i32, 4), &[4]i32{ 1, @intCast(sh.kv_heads), @intCast(cap), @intCast(sh.head_dim) });
        const file = try File.create(home.dir, .{ .layers = sh.attentionLayerCount(false), .heads = sh.kv_heads, .row = sh.head_dim * 2, .cap = cap });
        errdefer file.close();
        const p = try gpa.create(Paged);
        errdefer gpa.destroy(p);
        p.* = .{ .page = try .init(gpa, file, e.r.window.physical(), home.pool, WORKERS), .keys = keys, .vals = vals, .shape = dims.b };
        return p;
    }

    /// The stage is its session's (`owned`); the file and the marks go here.
    pub fn deinit(p: *Paged, gpa: std.mem.Allocator) void {
        p.page.deinit(gpa);
        gpa.destroy(p);
    }

    /// An idle slot keeps no spilled rows: end or cancel its conversation; saved snapshots keep their clones.
    pub fn release(p: *Paged) void {
        p.page.release();
    }

    /// Attention layer `i`'s selected rows below `end` into the stage, once the GPU has written ids and window.
    pub fn gather(p: *Paged, m: *const fz.Model, i: usize, sel: *const fz.Select, end: usize, rows: usize) !void {
        const ids: page.Ids = .{ .ids = ints(sel.keys), .counts = ints(sel.counts), .rows = rows, .stride = fz.KW, .whole = fz.KW / 4 * 4 };
        try p.page.gather(i / m.r.shape.full_interval, ids, end, live(&m.layers[i], p.page.window), .{ .keys = bytesOf(p.keys), .vals = bytesOf(p.vals), .stride = p.page.file.shape.cap });
    }

    /// A saved conversation's file in place of this one's, as a clone: the saved one stays as it was.
    pub fn adopt(p: *Paged, from: usize, saved: ?File) !void {
        if (from > 0) {
            const f = try (saved orelse return error.HorizonOutOfStep).clone();
            p.page.file.close();
            p.page.file = f;
        }
        p.page.from = from;
    }
};

/// What layer `i`'s attention reads: the window at its own stride, or the stage once rows lie before the window.
pub const View = struct {
    keys: Buf,
    vals: Buf,
    cap: usize,
    shape: ?mtl.Buffer = null, // Kc_shape when it isn't the bound session's

    pub fn of(m: *const fz.Model, i: usize) View {
        if (m.kvFrom() == 0) return .{ .keys = m.layers[i].keys, .vals = m.layers[i].vals, .cap = m.kvCap() };
        const p = m.horizon.?;
        return .{ .keys = p.keys, .vals = p.vals, .cap = p.page.file.shape.cap, .shape = p.shape };
    }
};

/// A prompt chunk's stage for layer `i`, between its selection and its attention, once rows lie before the window.
pub fn stage(m: *const fz.Model, i: usize, sel: ?*const fz.Select, end: usize, rows: usize) !void {
    if (m.kvFrom() == 0) return;
    try m.r.fsr.?.pause(m.r);
    try m.horizon.?.gather(m, i, sel orelse return error.HorizonOutOfStep, end, rows);
}

/// Makes room for `rows` more tokens: the window's whole blocks go to the file first, with no GPU work running.
pub fn room(m: *fz.Model, rows: usize) !void {
    const p = m.horizon orelse return;
    if (!p.page.full(m.pos, rows)) return;
    var layers: [fz.LAYERS]Rows = undefined;
    var n: usize = 0;
    for (m.activeLayers()) |*l| if (!l.linear) {
        layers[n] = live(l, p.page.window);
        n += 1;
    };
    try p.page.absorb(m.pos, layers[0..n]);
    if (p.page.full(m.pos, rows)) return error.ContextFull;
}

/// `Backend.ready`: a stream's room before its round, so a failed write ends that stream alone.
pub fn Ready(comptime B: type) type {
    return struct {
        pub fn ready(ptr: *anyopaque, w: @import("lanes").backend.Window) anyerror!void {
            const b = B.self(ptr);
            if (b.e.r.horizon == null) return;
            const s = try b.session(w.stream);
            if (s.round.pending) try s.keep(s.round.rows); // first: the move counts every row below `pos`
            try room(&s.m, w.rows());
        }
    };
}

fn live(l: *const fz.Layer, stride: usize) Rows {
    return .{ .keys = bytesOf(l.keys), .vals = bytesOf(l.vals), .stride = stride };
}

fn bytesOf(b: Buf) [*]u8 {
    return b.b.contents() + b.off;
}

fn ints(b: Buf) [*]const i32 {
    return @ptrCast(@alignCast(bytesOf(b)));
}

/// Memory a conversation's stage takes beside its window: one attention layer over the whole context.
pub fn stageBytes(sh: shape_mod.Shape, capacity: usize) u64 {
    return 2 * @as(u64, sh.kv_heads) * capacity * sh.head_dim * 2 + 64;
}

/// Bytes an attention window leaves out of memory over `capacity` tokens, every layer.
pub fn savedBytes(sh: shape_mod.Shape, capacity: usize, physical: usize) u64 {
    return @as(u64, sh.attentionLayerCount(false)) * (capacity - physical) * 2 * sh.kv_heads * sh.head_dim * 2;
}

/// Session.bytesFor under `settings`: with an attention window that window, the index and one stage.
pub fn sessionBytes(sh: shape_mod.Shape, has_mtp: bool, settings: fz.WindowSettings, capacity: usize) u64 {
    const all = Session.bytesFor(sh, has_mtp, capacity);
    if (settings.paged() == null) return all;
    return all - savedBytes(sh, capacity, settings.physical()) + stageBytes(sh, capacity);
}

test "horizon: a folder that keeps clones opens, and a missing one or a link is refused by name" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.symLink(io, ".", "link", .{ .is_directory = true });
    for ([_][]const u8{ "", "/", "/.", "//./" }) |end| {
        const same = try std.mem.concat(gpa, u8, &.{ path, end });
        defer gpa.free(same);
        (try Home.open(gpa, io, same)).deinit();
        const link = try std.mem.concat(gpa, u8, &.{ path, "/link", end });
        defer gpa.free(link);
        try std.testing.expectError(error.HorizonOpen, Home.open(gpa, io, link));
    }
    for ([_][]const u8{ "", "/nonexistent/horizon" }) |none| try std.testing.expectError(error.HorizonOpen, Home.open(gpa, io, none));
    try std.testing.expectError(error.HorizonClone, Home.open(gpa, io, "/dev")); // not APFS
    if (std.c.geteuid() != 0) try std.testing.expectError(error.HorizonFolder, Home.open(gpa, io, "/")); // root's
}

test "horizon: only a folder of this user's own that lets go of a name opens, and only then is it cleared" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const level = folder.quiet();
    defer std.testing.log_level = level;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    const left = "horizon-99999999-0.kv"; // past any pid
    const other = "horizon-99999999-1.kv"; // without a mark: somebody's own
    try folder.plant(tmp.dir, left, "rows", .left);
    try folder.plant(tmp.dir, other, "rows", .own);
    try std.testing.expectEqual(@as(c_int, 0), std.c.fchmod(tmp.dir.handle, 0o777));
    try std.testing.expectError(error.HorizonFolder, Home.open(std.testing.allocator, io, path));
    try std.testing.expectEqual(@as(c_int, 0), std.c.fchmod(tmp.dir.handle, 0o700));
    {
        try folder.keepNames(tmp.dir.handle, true);
        defer folder.keepNames(tmp.dir.handle, false) catch {};
        try std.testing.expectError(error.HorizonUnlink, Home.open(std.testing.allocator, io, path));
    }
    {
        const full = try folder.Full.at(1); // no block fits: a folder that is refused isn't cleared
        defer full.lift();
        try std.testing.expectError(error.HorizonOpen, Home.open(std.testing.allocator, io, path));
    }
    var text: [8]u8 = undefined;
    for ([_][]const u8{ left, other }) |name| try std.testing.expectEqualStrings("rows", try tmp.dir.readFile(io, name, &text));
    const h = try Home.open(std.testing.allocator, io, path);
    defer h.deinit();
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, left, .{}));
    try std.testing.expectEqualStrings("rows", try tmp.dir.readFile(io, other, &text));
}

test "horizon: a paged conversation's memory: the window, one stage and the index, against every row" {
    const sh = shape_mod.qwen4_35b;
    try std.testing.expectEqual(@as(u64, 10 * (200_000 - 32_768) * 2048), savedBytes(sh, 200_000, 32_768));
    try std.testing.expectEqual(@as(u64, 200_000 * 2048 + 64), stageBytes(sh, 200_000));
    try std.testing.expectEqual(@as(u64, 0), savedBytes(sh, 200_000, 200_000));
}
