//! Reads a cataloged NVFP4 expert from the checkpoint's own files, past the OS file cache (Darwin, Linux and Android).
const std = @import("std");
const core = @import("core");
const fsr = if (@hasDecl(core, "fsr")) core.fsr else @import("fsr");
const catalog = @import("expert_catalog.zig");
const Key = core.digest_cache.Key;

/// A reader for `fsr.arena`: the shards in the catalog's order, then one virtual file of its split runs.
pub const Source = struct {
    files: []const fsr.file.File,
    splits: []const catalog.Split,

    /// Up to `fsr.reader.batch_width` requests arrive a call, and `queue` of them are read at once.
    pub const rolling_reads = true;
    const queue = 64;
    /// Experts the read-ahead worker takes at a time.
    pub const ahead_batch = 4;

    /// Its own descriptors of `shards`; refused unless each path is the checkpoint's file at its opened length.
    pub fn open(a: std.mem.Allocator, shards: []const core.safetensors.File, splits: []const catalog.Split) !Source {
        if (comptime !fsr.file.supported) return error.FsrNeedsMacOS;
        const files = try a.alloc(fsr.file.File, shards.len);
        errdefer a.free(files);
        var opened: usize = 0;
        errdefer for (files[0..opened]) |f| f.close();
        for (shards, files) |*shard, *f| {
            const before = try Key.ofHandle(shard.file.handle);
            f.* = try .open(shard.path);
            opened += 1;
            const size = if (shard.lazy) |lazy| lazy.size else shard.map.memory.len;
            try requireSame(before, size, f.*);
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

/// Refuses `f` unless it is `size` bytes long and the file `before` was taken from, not written since.
pub fn requireSame(before: Key, size: u64, f: fsr.file.File) !void {
    if (f.size != size or !before.equal(try Key.ofHandle(f.fd))) return error.CheckpointChanged;
}
