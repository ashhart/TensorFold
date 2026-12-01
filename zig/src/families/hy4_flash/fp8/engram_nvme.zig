//! Self-contained NVMe/file reader with per-layer LRU row cache for packed 100-byte Hy4-flash FP8 Engram tables.
const std = @import("std");
const ep = @import("../engram_fp8.zig");

const Io = std.Io;

pub const OpenSpec = struct {
    path: []const u8,
    base_offset: u64 = ep.header_bytes,
    lo: u64,
    len: u64,
    row_bytes: u32,
};

const Entry = struct { slot: usize, prev: ?usize, next: ?usize, row_id: u64 };

const Table = struct {
    file: Io.File,
    base_offset: u64,
    lo: u64,
    len: u64,
    rb: usize,
    cap: usize,
    buf: []u8,
    entries: []Entry,
    map: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    head: ?usize = null,
    tail: ?usize = null,
    used: usize = 0,

    fn open(gpa: std.mem.Allocator, io: Io, spec: OpenSpec, cache_rows: u32) !Table {
        const rb: usize = @intCast(spec.row_bytes);
        if (rb == 0 or spec.len == 0) return error.BadEngramRows;
        const file = try Io.Dir.cwd().openFile(io, spec.path, .{});
        errdefer file.close(io);
        const cap: usize = @intCast(@max(cache_rows, 1));
        const buf = try gpa.alloc(u8, try std.math.mul(usize, cap, rb));
        errdefer gpa.free(buf);
        const entries = try gpa.alloc(Entry, cap);
        errdefer gpa.free(entries);
        return .{ .file = file, .base_offset = spec.base_offset, .lo = spec.lo, .len = spec.len, .rb = rb, .cap = cap, .buf = buf, .entries = entries };
    }

    fn deinit(t: *Table, gpa: std.mem.Allocator, io: Io) void {
        t.map.deinit(gpa);
        gpa.free(t.entries);
        gpa.free(t.buf);
        t.file.close(io);
        t.* = undefined;
    }

    fn touch(t: *Table, idx: usize) void {
        if (t.head == idx) return;
        const e = &t.entries[idx];
        if (e.prev) |p| t.entries[p].next = e.next;
        if (e.next) |n| t.entries[n].prev = e.prev else t.tail = e.prev;
        e.prev = null;
        e.next = t.head;
        if (t.head) |h| t.entries[h].prev = idx else t.tail = idx;
        t.head = idx;
    }

    fn fetchOne(t: *Table, gpa: std.mem.Allocator, io: Io, row_id: u64, dst: []u8) !void {
        if (row_id < t.lo or row_id - t.lo >= t.len) return error.BadEngramRows;
        if (t.map.get(row_id)) |slot| {
            t.touch(slot);
            @memcpy(dst, t.buf[slot * t.rb ..][0..t.rb]);
            return;
        }
        const slot: usize = if (t.used < t.cap) blk: {
            const s = t.used;
            t.used += 1;
            t.entries[s] = .{ .slot = s, .prev = null, .next = t.head, .row_id = row_id };
            if (t.head) |h| t.entries[h].prev = s else t.tail = s;
            t.head = s;
            break :blk s;
        } else blk: {
            const victim = t.tail.?;
            _ = t.map.remove(t.entries[victim].row_id);
            t.entries[victim].row_id = row_id;
            t.touch(victim);
            break :blk victim;
        };
        const off = t.base_offset + row_id * @as(u64, t.rb);
        const rec = t.buf[slot * t.rb ..][0..t.rb];
        if (try t.file.readPositionalAll(io, rec, off) != t.rb) return error.ShortRead;
        try t.map.put(gpa, row_id, slot);
        @memcpy(dst, rec);
    }
};

pub const Rows = struct {
    gpa: std.mem.Allocator,
    io: Io,
    tables: []Table,

    pub fn open(gpa: std.mem.Allocator, io: Io, specs: []const OpenSpec, cache_rows: u32) !*Rows {
        const tables = try gpa.alloc(Table, specs.len);
        var made: usize = 0;
        errdefer {
            for (tables[0..made]) |*t| t.deinit(gpa, io);
            gpa.free(tables);
        }
        for (specs, 0..) |sp, i| {
            tables[i] = try Table.open(gpa, io, sp, cache_rows);
            made += 1;
        }
        const self = try gpa.create(Rows);
        self.* = .{ .gpa = gpa, .io = io, .tables = tables };
        return self;
    }

    pub fn close(r: *Rows) void {
        for (r.tables) |*t| t.deinit(r.gpa, r.io);
        r.gpa.free(r.tables);
        r.gpa.destroy(r);
    }

    pub fn issue(_: *Rows, _: usize, _: []const i64) !void {}

    pub fn rawRows(r: *Rows, li: usize, idx: []const i64, out: []u8) !void {
        if (li >= r.tables.len) return error.BadEngramRows;
        const t = &r.tables[li];
        if (out.len != try std.math.mul(usize, idx.len, t.rb)) return error.BadEngramRows;
        for (idx, 0..) |id, i| {
            if (id < 0) return error.BadEngramRows;
            try t.fetchOne(r.gpa, r.io, @intCast(id), out[i * t.rb ..][0..t.rb]);
        }
    }
};
