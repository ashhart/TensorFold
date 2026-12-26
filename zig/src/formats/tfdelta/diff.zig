//! Builds a pack: each target part is copied when the source holds its bytes, and otherwise patched or added.
const std = @import("std");
const codec = @import("codec.zig");
const files = @import("files.zig");
const format = @import("format.zig");
const layout = @import("layout.zig");
const manifest = @import("manifest.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Digest = manifest.Digest;
const Span = format.Span;

pub const Summary = struct {
    /// SHA-256 of the pack's header, enough to check a download against.
    id: Digest,
    source: Digest,
    /// The manifest digest `apply` is told to produce.
    target: Digest,
    target_bytes: u64,
    pack_bytes: u64,
    copied: format.Tally,
    patched: format.Tally,
    added: format.Tally,
    dropped: format.Tally,
    /// Weight files of either checkpoint whose tensor table did not read, so only whole-file ops cover them.
    unreadable: usize,
    /// Whether the final rename reached the disk too. The pack is complete and checked either way.
    durable: bool = false,
};

/// Writes the pack `name` into `out`. The same two checkpoints always give the same bytes.
pub fn diff(gpa: Allocator, io: Io, source: Io.Dir, target: Io.Dir, out: Io.Dir, name: []const u8) !Summary {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const staging = try files.stagingName(arena, name);
    try files.vacant(io, out, staging, name);
    const old = try layout.scan(gpa, arena, io, source);
    const new = try layout.scan(gpa, arena, io, target);
    const file = out.createFile(io, staging, .{ .exclusive = true }) catch |err| switch (err) {
        error.PathAlreadyExists => return error.StagingExists,
        else => return err,
    };
    errdefer out.deleteFile(io, staging) catch {};
    {
        defer file.close(io);
        const work = try gpa.create(Work);
        defer gpa.destroy(work);
        var packer: Packer = .{
            .arena = arena,
            .io = io,
            .file = file,
            .work = work,
            .source = .{ .io = io, .dir = source, .files = old.files.files },
            .target = .{ .io = io, .dir = target, .files = new.files.files },
        };
        defer packer.source.close();
        defer packer.target.close();
        try packer.run(old, new);
        try file.sync(io);
    }
    var summary: Summary = made: {
        // Nothing is published that this version could not read back whole.
        var pack = try format.Pack.open(gpa, io, out, staging);
        defer pack.close(io);
        try pack.checkPayloads(gpa, io);
        break :made .{
            .id = pack.id,
            .source = pack.header.source,
            .target = pack.header.target,
            .target_bytes = new.files.bytes(),
            .pack_bytes = format.header_bytes + pack.header.payload_bytes + pack.header.index_bytes,
            .copied = pack.tally(.copy_exact),
            .patched = pack.tally(.xor_rle_patch),
            .added = pack.tally(.add_tensor),
            .dropped = pack.tally(.drop_tensor),
            .unreadable = old.unreadable + new.unreadable,
        };
    };
    summary.durable = try files.publish(io, out, staging, name);
    return summary;
}

const Base = struct { span: Span, stride: u8, role: format.Role };

/// What the source offers: exact bytes by digest, and bases to patch by tensor name or file path.
const Known = struct {
    content: std.AutoHashMapUnmanaged(Digest, Span) = .empty,
    tensors: std.StringHashMapUnmanaged(Base) = .empty,
    /// Each file's first part when that is no tensor: a tensor table, or a file kept whole.
    fronts: std.StringHashMapUnmanaged(Base) = .empty,

    fn init(arena: Allocator, old: layout.Checkpoint) !Known {
        var self: Known = .{};
        for (old.files.files, old.parts, 0..) |file, parts, i| {
            const index = std.math.cast(u32, i) orelse return error.TooManyFiles;
            if (file.size > 0) try self.offer(arena, .{ .file = index, .at = 0, .len = file.size, .sha256 = file.sha256 });
            for (parts) |part| {
                const span: Span = .{ .file = index, .at = part.at, .len = part.len, .sha256 = part.sha256 };
                try self.offer(arena, span);
                const slot = if (part.role == .tensor)
                    try self.tensors.getOrPut(arena, part.name)
                else if (part.at == 0)
                    try self.fronts.getOrPut(arena, file.path)
                else
                    continue;
                if (!slot.found_existing) slot.value_ptr.* = .{ .span = span, .stride = part.stride, .role = part.role };
            }
        }
        return self;
    }

    fn offer(self: *Known, arena: Allocator, span: Span) !void {
        const slot = try self.content.getOrPut(arena, span.sha256);
        if (!slot.found_existing) slot.value_ptr.* = span;
    }

    fn base(self: Known, path: []const u8, part: layout.Part) ?Span {
        const found = if (part.role == .tensor) self.tensors.get(part.name) else if (part.at == 0) self.fronts.get(path) else null;
        const candidate = found orelse return null;
        return if (candidate.role == part.role and candidate.stride == part.stride) candidate.span else null;
    }
};

const Work = struct {
    encoder: codec.Encoder,
    block: [codec.block_bytes]u8,
    base: [codec.block_bytes]u8,
};

const Coded = struct { payload: format.Payload, base: Digest };

const Packer = struct {
    arena: Allocator,
    io: Io,
    file: Io.File,
    work: *Work,
    source: files.Opener,
    target: files.Opener,
    ops: std.ArrayList(format.Op) = .empty,
    payload_bytes: u64 = 0,

    fn run(self: *Packer, old: layout.Checkpoint, new: layout.Checkpoint) !void {
        const known = try Known.init(self.arena, old);
        var kept: std.StringHashMapUnmanaged(void) = .empty;
        for (new.files.files, new.parts, 0..) |file, parts, index| {
            for (parts) |part| if (part.role == .tensor) try kept.put(self.arena, part.name, {});
            if (known.content.get(file.sha256)) |span| {
                try self.push(.{ .kind = .copy_exact, .role = .file, .len = span.len, .sha256 = span.sha256, .source = span });
                continue;
            }
            for (parts) |part| {
                if (known.content.get(part.sha256)) |span| {
                    try self.push(.{ .kind = .copy_exact, .role = part.role, .name = part.name, .len = span.len, .sha256 = span.sha256, .source = span });
                } else try self.store(index, part, known.base(file.path, part));
            }
        }
        for (old.parts, 0..) |parts, index| {
            for (parts) |part| {
                if (part.role != .tensor or kept.contains(part.name)) continue;
                const span: Span = .{ .file = @intCast(index), .at = part.at, .len = part.len, .sha256 = part.sha256 };
                try self.push(.{ .kind = .drop_tensor, .role = .tensor, .name = part.name, .len = part.len, .sha256 = part.sha256, .source = span });
            }
        }
        try self.finish(.{ .source = old.files, .target = new.files, .ops = self.ops.items });
    }

    /// A patch where one comes out smaller than the part itself, else the part alone.
    fn store(self: *Packer, index: usize, part: layout.Part, base: ?Span) !void {
        var op: format.Op = .{ .kind = .add_tensor, .role = part.role, .stride = part.stride, .name = part.name, .len = part.len, .sha256 = part.sha256 };
        if (base) |whole| {
            var span = whole;
            span.len = @min(whole.len, part.len);
            const coded = try self.code(index, part, span);
            if (span.len == whole.len and !std.mem.eql(u8, &coded.base, &whole.sha256)) return error.CheckpointChanged;
            if (coded.payload.len < part.len) {
                span.sha256 = coded.base;
                op.kind = .xor_rle_patch;
                op.source = span;
                op.payload = coded.payload;
                return self.push(op);
            }
        }
        op.payload = (try self.code(index, part, null)).payload;
        try self.push(op);
    }

    /// Codes one target part after the payloads already pushed. Until its op is pushed, the next call replaces it.
    fn code(self: *Packer, index: usize, part: layout.Part, base: ?Span) !Coded {
        var payload_hash = Sha256.init(.{});
        var base_hash = Sha256.init(.{});
        var part_hash = Sha256.init(.{});
        var written: u64 = 0;
        var done: u64 = 0;
        while (done < part.len) {
            const x = self.work.block[0..@intCast(@min(codec.block_bytes, part.len - done))];
            try self.target.read(index, x, part.at + done);
            part_hash.update(x);
            if (base) |span| if (done < span.len) {
                const old = self.work.base[0..@intCast(@min(x.len, span.len - done))];
                try self.source.read(span.file, old, span.at + done);
                base_hash.update(old);
                codec.mix(x, old);
            };
            const block = self.work.encoder.encode(x, part.stride);
            const frame = block.frame();
            for ([_][]const u8{ &frame, block.body }) |bytes| {
                if (bytes.len == 0) continue;
                try self.file.writePositionalAll(self.io, bytes, format.header_bytes + self.payload_bytes + written);
                payload_hash.update(bytes);
                written += bytes.len;
            }
            done += x.len;
        }
        const got = part_hash.finalResult();
        if (!std.mem.eql(u8, &got, &part.sha256)) return error.CheckpointChanged;
        return .{
            .payload = .{ .at = self.payload_bytes, .len = written, .sha256 = payload_hash.finalResult() },
            .base = base_hash.finalResult(),
        };
    }

    fn push(self: *Packer, op: format.Op) !void {
        if (op.payload) |payload| self.payload_bytes += payload.len;
        try self.ops.append(self.arena, op);
    }

    fn finish(self: *Packer, contents: format.Contents) !void {
        const index = try format.writeIndex(self.arena, contents);
        var header: format.Header = .{
            .payload_bytes = self.payload_bytes,
            .index_bytes = index.len,
            .source = contents.source.digest(),
            .target = contents.target.digest(),
            .index = undefined,
        };
        Sha256.hash(index, &header.index, .{});
        const index_at = format.header_bytes + self.payload_bytes;
        try self.file.writePositionalAll(self.io, index, index_at);
        try self.file.writePositionalAll(self.io, &header.write(), 0);
        // A patch that lost to its plain bytes can have written past the end.
        try self.file.setLength(self.io, index_at + index.len);
    }
};
