const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_file_size = 256 * 1024 * 1024;
pub const HookPoint = enum { residual_stream_post_layer, hc_fold_pre_engram };
pub const Error = error{
    InvalidHeader,
    InvalidMetadata,
    InvalidAlignment,
    InvalidTensor,
    DuplicateLayer,
    OverlappingTensors,
    InvalidDirection,
    InvalidAlpha,
    ContentMismatch,
    NotRegularFile,
    FileTooLarge,
    FileChanged,
};

pub const Layer = struct {
    index: u32,
    direction: []const f32 = &.{},
    offset: usize,
    width: usize,
};

pub const Steering = struct {
    allocator: Allocator,
    spec_version: u32,
    hook_point: HookPoint,
    alpha: f32,
    content_verified: bool,
    layers: []Layer,
    values: []f32,

    pub fn deinit(self: *Steering) void {
        self.allocator.free(self.values);
        self.allocator.free(self.layers);
        self.* = undefined;
    }
};

const Reader = struct {
    bytes: []const u8,
    at: usize = 0,

    fn take(r: *Reader, n: usize) Error![]const u8 {
        if (n > r.bytes.len - r.at) return error.InvalidHeader;
        const out = r.bytes[r.at..][0..n];
        r.at += n;
        return out;
    }

    fn uint(r: *Reader, comptime T: type) Error!T {
        return std.mem.readInt(T, (try r.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn size(r: *Reader) Error!usize {
        return std.math.cast(usize, try r.uint(u64)) orelse error.InvalidHeader;
    }

    fn string(r: *Reader) Error![]const u8 {
        return r.take(try r.size());
    }

    fn skip(r: *Reader, kind: u32) Error!void {
        const n: usize = switch (kind) {
            0, 1 => 1,
            2, 3 => 2,
            4, 5, 6 => 4,
            10, 11, 12 => 8,
            7 => {
                if (try r.uint(u8) > 1) return error.InvalidMetadata;
                return;
            },
            8 => {
                _ = try r.string();
                return;
            },
            9 => {
                const element = try r.uint(u32);
                const count = try r.size();
                if (element > 12 or element == 9 or count > r.bytes.len - r.at)
                    return error.InvalidMetadata;
                for (0..count) |_| try r.skip(element);
                return;
            },
            else => return error.InvalidMetadata,
        };
        _ = try r.take(n);
    }
};

const Metadata = struct {
    spec: ?u32 = null,
    mode: ?[]const u8 = null,
    rank: ?u32 = null,
    hook: ?[]const u8 = null,
    alpha: ?f32 = null,
    sha: ?[]const u8 = null,
    alignment: usize = 32,

    fn read(m: *Metadata, r: *Reader, key: []const u8, kind: u32) Error!void {
        if (std.mem.eql(u8, key, "general.alignment")) {
            if (kind != 4) return error.InvalidMetadata;
            m.alignment = try r.uint(u32);
        } else if (std.mem.eql(u8, key, "glp_steer.spec_version")) {
            if (kind != 4) return error.InvalidMetadata;
            m.spec = try r.uint(u32);
        } else if (std.mem.eql(u8, key, "glp_steer.rank")) {
            if (kind != 4) return error.InvalidMetadata;
            m.rank = try r.uint(u32);
        } else if (std.mem.eql(u8, key, "glp_steer.alpha")) {
            if (kind != 6) return error.InvalidMetadata;
            m.alpha = @bitCast(try r.uint(u32));
        } else if (std.mem.eql(u8, key, "glp_steer.mode")) {
            if (kind != 8) return error.InvalidMetadata;
            m.mode = try r.string();
        } else if (std.mem.eql(u8, key, "glp_steer.hook_point")) {
            if (kind != 8) return error.InvalidMetadata;
            m.hook = try r.string();
        } else if (std.mem.eql(u8, key, "glp_steer.content_sha256")) {
            if (kind != 8) return error.InvalidMetadata;
            m.sha = try r.string();
        } else {
            if (std.mem.startsWith(u8, key, "glp_steer.")) return error.InvalidMetadata;
            try r.skip(kind);
        }
    }

    fn validate(m: Metadata) Error!HookPoint {
        const spec = m.spec orelse return error.InvalidMetadata;
        if (spec < 1 or spec > 3 or m.rank != 1) return error.InvalidMetadata;
        if (!std.mem.eql(u8, m.mode orelse return error.InvalidMetadata, "project"))
            return error.InvalidMetadata;
        try validateAlpha(m.alpha orelse return error.InvalidMetadata);
        if (m.alignment == 0 or m.alignment > 65536 or !std.math.isPowerOfTwo(m.alignment))
            return error.InvalidAlignment;
        if (m.sha) |sha| {
            if (sha.len != 64) return error.InvalidMetadata;
            for (sha) |c| if (!std.ascii.isHex(c)) return error.InvalidMetadata;
        }
        const hook = m.hook orelse {
            if (spec == 3) return error.InvalidMetadata;
            return .residual_stream_post_layer;
        };
        return std.meta.stringToEnum(HookPoint, hook) orelse error.InvalidMetadata;
    }
};

pub fn validateAlpha(alpha: f32) Error!void {
    if (!std.math.isFinite(alpha) or alpha < 0 or alpha > 8) return error.InvalidAlpha;
}

fn byOffset(_: void, a: Layer, b: Layer) bool {
    return a.offset < b.offset;
}

fn byIndex(_: void, a: Layer, b: Layer) bool {
    return a.index < b.index;
}

fn layerIndex(name: []const u8) Error!u32 {
    const prefix = "direction.";
    if (!std.mem.startsWith(u8, name, prefix)) return error.InvalidTensor;
    const digits = name[prefix.len..];
    if (digits.len == 0 or (digits.len > 1 and digits[0] == '0')) return error.InvalidTensor;
    for (digits) |c| if (!std.ascii.isDigit(c)) return error.InvalidTensor;
    return std.fmt.parseInt(u32, digits, 10) catch error.InvalidTensor;
}

/// Copies validated FP32 directions; the caller may release the source bytes immediately after return.
pub fn parse(allocator: Allocator, bytes: []const u8) !Steering {
    if (bytes.len > max_file_size) return error.FileTooLarge;
    var r: Reader = .{ .bytes = bytes };
    if (!std.mem.eql(u8, try r.take(4), "GGUF") or try r.uint(u32) != 3)
        return error.InvalidHeader;
    const count = try r.size();
    const kv_count = try r.size();
    if (count == 0 or count > bytes.len / 32 or kv_count > bytes.len / 12)
        return error.InvalidHeader;
    var keys: std.StringHashMapUnmanaged(void) = .empty;
    defer keys.deinit(allocator);
    var meta: Metadata = .{};
    for (0..kv_count) |_| {
        const key = try r.string();
        if (key.len == 0 or !std.unicode.utf8ValidateSlice(key) or std.mem.indexOfScalar(u8, key, 0) != null)
            return error.InvalidMetadata;
        const entry = try keys.getOrPut(allocator, key);
        if (entry.found_existing) return error.InvalidMetadata;
        try meta.read(&r, key, try r.uint(u32));
    }
    const hook = try meta.validate();
    const layers = try allocator.alloc(Layer, count);
    errdefer allocator.free(layers);
    var total: usize = 0;
    for (layers) |*layer| {
        const index = try layerIndex(try r.string());
        if (try r.uint(u32) != 1) return error.InvalidTensor;
        const width = try r.size();
        if (width == 0 or width > bytes.len / 4 or try r.uint(u32) != 0)
            return error.InvalidTensor;
        const offset = try r.size();
        if (offset % meta.alignment != 0) return error.InvalidAlignment;
        if (total > bytes.len / 4 - width) return error.InvalidTensor;
        total += width;
        layer.* = .{ .index = index, .offset = offset, .width = width };
    }
    const data_start = std.mem.alignForward(usize, r.at, meta.alignment);
    if (data_start > bytes.len) return error.InvalidTensor;
    const data = bytes[data_start..];
    std.mem.sort(Layer, layers, {}, byOffset);
    var end: usize = 0;
    for (layers) |layer| {
        const len = layer.width * 4;
        if (layer.offset > data.len or len > data.len - layer.offset) return error.InvalidTensor;
        if (layer.offset < end) return error.OverlappingTensors;
        end = layer.offset + len;
    }
    std.mem.sort(Layer, layers, {}, byIndex);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    const values = try allocator.alloc(f32, total);
    errdefer allocator.free(values);
    var at: usize = 0;
    for (layers, 0..) |*layer, i| {
        if (i > 0 and layer.index == layers[i - 1].index) return error.DuplicateLayer;
        if (layer.width != layers[0].width) return error.InvalidTensor;
        const raw = data[layer.offset..][0 .. layer.width * 4];
        hash.update(raw);
        const direction = values[at..][0..layer.width];
        var norm2: f64 = 0;
        for (direction, 0..) |*value, j| {
            value.* = @bitCast(std.mem.readInt(u32, raw[j * 4 ..][0..4], .little));
            if (!std.math.isFinite(value.*)) return error.InvalidDirection;
            const wide: f64 = value.*;
            norm2 += wide * wide;
        }
        if (@abs(norm2 - 1) > 1e-3) return error.InvalidDirection;
        layer.direction = direction;
        at += layer.width;
    }
    if (meta.sha) |expected| {
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        var decoded: [32]u8 = undefined;
        _ = std.fmt.hexToBytes(&decoded, expected) catch return error.InvalidMetadata;
        if (!std.mem.eql(u8, &digest, &decoded)) return error.ContentMismatch;
    }
    return .{
        .allocator = allocator,
        .spec_version = meta.spec.?,
        .hook_point = hook,
        .alpha = if (meta.alpha.? == 0) 0 else meta.alpha.?,
        .content_verified = meta.sha != null,
        .layers = layers,
        .values = values,
    };
}

/// Opens only on explicit request, bounds the snapshot, and verifies the actual opened file before reading.
pub fn load(allocator: Allocator, io: std.Io, path: []const u8) !Steering {
    const proposed = try std.Io.Dir.cwd().statFile(io, path, .{});
    if (proposed.kind != .file) return error.NotRegularFile;
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const before = try file.stat(io);
    if (before.kind != .file) return error.NotRegularFile;
    if (before.size > max_file_size) return error.FileTooLarge;
    const bytes = try allocator.alloc(u8, @intCast(before.size));
    defer allocator.free(bytes);
    if (try file.readPositionalAll(io, bytes, 0) != bytes.len) return error.FileChanged;
    const after = try file.stat(io);
    if (after.kind != .file or after.size != before.size or !std.meta.eql(after.mtime, before.mtime))
        return error.FileChanged;
    return parse(allocator, bytes);
}
