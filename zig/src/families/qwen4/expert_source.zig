//! Reads a cataloged NVFP4 expert from the checkpoint's own files, past the OS file cache (Darwin).
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const fsr = core.fsr;
const catalog = @import("expert_catalog.zig");

/// A reader for `fsr.arena`: the shards in the catalog's order, then one virtual file of its split runs.
pub const Source = struct {
    files: []const fsr.file.File,
    splits: []const catalog.Split,

    /// Up to `fsr.reader.batch_width` requests arrive a call, and `queue` of them are read at once.
    pub const rolling_reads = true;
    const queue = 64;
    /// Experts the read-ahead worker takes at a time.
    pub const ahead_batch = 4;

    /// Its own descriptors of `shards`; refused unless each path is still the checkpoint's file at its opened length.
    pub fn open(a: std.mem.Allocator, shards: []const core.safetensors.File, splits: []const catalog.Split) !Source {
        const files = try a.alloc(fsr.file.File, shards.len);
        errdefer a.free(files);
        var opened: usize = 0;
        errdefer for (files[0..opened]) |f| f.close();
        for (shards, files) |*shard, *f| {
            f.* = try .open(shard.path);
            opened += 1;
            const size = if (shard.lazy) |lazy| lazy.size else shard.map.memory.len;
            if (f.size != size or !try sameFile(shard.file.handle, f.fd)) return error.CheckpointChanged;
        }
        return .{ .files = files, .splits = splits };
    }
    pub fn close(s: Source, a: std.mem.Allocator) void {
        for (s.files) |f| f.close();
        a.free(s.files);
    }

    pub fn fileSize(s: Source, which: usize) !u64 {
        if (which == s.files.len) {
            // no shard has this size, so the check a whole run's shard gets is made here on every shard
            for (s.files) |f| _ = try f.fileSize(0);
            return @as(u64, s.splits.len) << catalog.split_shift;
        }
        if (which > s.files.len) return error.NoFile;
        return s.files[which].fileSize(0);
    }

    pub fn readAt(s: Source, which: usize, out: []u8, offset: u64) !usize {
        if (which >= s.files.len) return error.NoFile;
        return s.files[which].readAt(0, out, offset);
    }

    pub fn readMany(s: Source, requests: []const fsr.reader.Request, stats: *fsr.reader.Stats) !void {
        var reads: [catalog.projections.len * fsr.reader.batch_width]fsr.reader.Request = undefined;
        var n: usize = 0;
        if (requests.len > fsr.reader.batch_width) return error.InvalidExpertComponents;
        for (requests) |r| {
            if (r.span.file != s.files.len) {
                reads[n] = r;
                n += 1;
                continue;
            }
            // the reader may cut a long run, so a request can start inside its split
            const index = r.span.offset >> catalog.split_shift;
            if (index >= s.splits.len) return error.InvalidTensorSpan;
            const from: usize = @intCast(r.span.offset & ((1 << catalog.split_shift) - 1));
            const end = try std.math.add(usize, from, r.destination.len);
            var covered: usize = 0;
            for (s.splits[index].pieces[0..s.splits[index].count]) |piece| {
                const lo = @max(from, piece.slot_offset);
                const hi = @min(end, piece.slot_offset + piece.length);
                if (lo >= hi) continue;
                reads[n] = .{ .span = .{ .file = piece.file, .offset = piece.offset + (lo - piece.slot_offset), .length = hi - lo }, .destination = r.destination[lo - from .. hi - from] };
                n += 1;
                covered += hi - lo;
            }
            if (covered != r.destination.len) return error.InvalidTensorSpan;
        }
        var at: usize = 0;
        while (at < n) : (at += queue) try fsr.io_macos.readManyWide(queue, s.files, reads[at..@min(n, at + queue)], stats);
    }
};

fn sameFile(x: std.c.fd_t, y: std.c.fd_t) !bool {
    if (comptime !builtin.os.tag.isDarwin()) return error.FsrNeedsMacOS;
    var of: [2]std.c.Stat = undefined;
    for (&of, [_]std.c.fd_t{ x, y }) |*stat, fd| if (std.c.fstat(fd, stat) != 0) return error.StatFailed;
    return of[0].dev == of[1].dev and of[0].ino == of[1].ino;
}
