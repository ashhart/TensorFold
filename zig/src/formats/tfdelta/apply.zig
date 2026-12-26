//! Rebuilds a checkpoint from its source folder and a pack: the exact target appears whole, or not at all.
const std = @import("std");
const codec = @import("codec.zig");
const files = @import("files.zig");
const format = @import("format.zig");
const manifest = @import("manifest.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Digest = manifest.Digest;

pub const Report = struct {
    files: usize,
    bytes: u64,
    /// Whether the final rename reached the disk too. The checkpoint is complete and verified either way.
    durable: bool,
};

/// Makes the target as the new folder `name`. `want` is its digest, from a trusted place; `wrong`, see `blame`.
pub fn apply(gpa: Allocator, io: Io, pack: *const format.Pack, want: Digest, source: Io.Dir, parent: Io.Dir, name: []const u8, wrong: ?*[]const u8) !Report {
    if (!std.mem.eql(u8, &pack.header.target, &want)) return error.WrongTarget;
    const staging = try files.stagingName(gpa, name);
    defer gpa.free(staging);
    try files.vacant(io, parent, staging, name);
    if (try badSource(gpa, io, pack.contents, source)) |path| return manifest.blame(wrong, path, error.WrongBase);
    parent.createDir(io, staging, .default_dir) catch |err| switch (err) {
        error.PathAlreadyExists => return error.StagingExists,
        else => return err,
    };
    errdefer parent.deleteTree(io, staging) catch {};
    try rebuild(gpa, io, pack, source, parent, staging, wrong);
    const durable = try files.publish(io, parent, staging, name);
    return .{ .files = pack.contents.target.files.len, .bytes = pack.contents.target.bytes(), .durable = durable };
}

/// The first missing or resized source file, found before anything is written. Bytes are checked as ops read them.
fn badSource(gpa: Allocator, io: Io, contents: format.Contents, source: Io.Dir) !?[]const u8 {
    const seen = try gpa.alloc(bool, contents.source.files.len);
    defer gpa.free(seen);
    @memset(seen, false);
    for (contents.ops) |op| {
        const span = op.source orelse continue;
        if (op.kind == .drop_tensor or seen[span.file]) continue;
        seen[span.file] = true;
        const file = contents.source.files[span.file];
        const stat = source.statFile(io, file.path, .{}) catch |err| switch (err) {
            error.FileNotFound, error.NotDir => return file.path,
            else => return err,
        };
        if (stat.kind != .file or stat.size != file.size) return file.path;
    }
    return null;
}

fn rebuild(gpa: Allocator, io: Io, pack: *const format.Pack, source: Io.Dir, parent: Io.Dir, staging: []const u8, wrong: ?*[]const u8) !void {
    var stage = try parent.openDir(io, staging, .{ .iterate = true });
    defer stage.close(io);
    const work = try gpa.create(Work);
    defer gpa.destroy(work);
    var worker: Worker = .{
        .io = io,
        .pack = pack.file,
        .work = work,
        .source = .{ .io = io, .dir = source, .files = pack.contents.source.files },
    };
    defer worker.source.close();
    var ops = pack.contents.ops;
    for (pack.contents.target.files) |file| {
        if (std.fs.path.dirname(file.path)) |folder| try stage.createDirPath(io, folder);
        const out = try stage.createFile(io, file.path, .{ .read = true, .exclusive = true });
        defer out.close(io);
        // `parse` checked that the ops tile the files exactly.
        var at: u64 = 0;
        while (at < file.size) : (ops = ops[1..]) {
            worker.run(ops[0], out, at) catch |err| {
                if (err != error.WrongBase) return err;
                return manifest.blame(wrong, pack.contents.source.files[ops[0].source.?.file].path, error.WrongBase);
            };
            at += ops[0].len;
        }
        try out.sync(io);
        // The file is judged by what it holds now, not by what was meant to be written.
        if (try out.length(io) != file.size) return error.TargetMismatch;
        const got = try manifest.digestRange(io, out, 0, file.size, &work.block, null);
        if (!std.mem.eql(u8, &got, &file.sha256)) return error.TargetMismatch;
    }
    try files.syncTree(io, stage);
}

const Work = struct {
    decoder: codec.Decoder,
    body: [codec.block_bytes]u8,
    block: [codec.block_bytes]u8,
    base: [codec.block_bytes]u8,
};

const Worker = struct {
    io: Io,
    pack: Io.File,
    work: *Work,
    source: files.Opener,

    /// Writes one op's bytes at `at`, a block at a time, and checks every digest the op names.
    fn run(self: *Worker, op: format.Op, out: Io.File, at: u64) !void {
        if (op.payload) |payload| return self.decode(op, payload, out, at);
        return self.copy(op, op.source.?, out, at);
    }

    fn copy(self: *Worker, op: format.Op, span: format.Span, out: Io.File, at: u64) !void {
        var hash = Sha256.init(.{});
        var done: u64 = 0;
        while (done < op.len) {
            const x = self.work.block[0..@intCast(@min(codec.block_bytes, op.len - done))];
            try self.readBase(span, done, x);
            hash.update(x);
            try out.writePositionalAll(self.io, x, at + done);
            done += x.len;
        }
        if (!matches(&hash, op.sha256)) return error.WrongBase;
    }

    fn decode(self: *Worker, op: format.Op, payload: format.Payload, out: Io.File, at: u64) !void {
        var payload_hash = Sha256.init(.{});
        var base_hash = Sha256.init(.{});
        var target_hash = Sha256.init(.{});
        var used: u64 = 0;
        var done: u64 = 0;
        while (done < op.len) {
            const x = self.work.block[0..@intCast(@min(codec.block_bytes, op.len - done))];
            var word: [codec.frame_bytes]u8 = undefined;
            try self.readPayload(payload, used, &word);
            const frame = try codec.Frame.read(word, x.len);
            const body = self.work.body[0..frame.len];
            try self.readPayload(payload, used + word.len, body);
            used += word.len + body.len;
            payload_hash.update(&word);
            payload_hash.update(body);
            try self.work.decoder.decode(frame.mode, body, op.stride, x);
            if (op.source) |span| if (done < span.len) {
                const base = self.work.base[0..@intCast(@min(x.len, span.len - done))];
                try self.readBase(span, done, base);
                base_hash.update(base);
                codec.mix(x, base);
            };
            target_hash.update(x);
            try out.writePositionalAll(self.io, x, at + done);
            done += x.len;
        }
        if (used != payload.len or !matches(&payload_hash, payload.sha256)) return error.CorruptPack;
        if (op.source) |span| if (!matches(&base_hash, span.sha256)) return error.WrongBase;
        if (!matches(&target_hash, op.sha256)) return error.TargetMismatch;
    }

    fn readPayload(self: *Worker, payload: format.Payload, skip: u64, buffer: []u8) !void {
        if (buffer.len > payload.len - skip) return error.CorruptPack;
        const at = format.header_bytes + payload.at + skip;
        if (try self.pack.readPositionalAll(self.io, buffer, at) != buffer.len) return error.CorruptPack;
    }

    fn readBase(self: *Worker, span: format.Span, skip: u64, buffer: []u8) !void {
        self.source.read(span.file, buffer, span.at + skip) catch |err| switch (err) {
            error.FileNotFound, error.CheckpointChanged => return error.WrongBase,
            else => return err,
        };
    }
};

fn matches(hash: *Sha256, want: Digest) bool {
    const got = hash.finalResult();
    return std.mem.eql(u8, &got, &want);
}
