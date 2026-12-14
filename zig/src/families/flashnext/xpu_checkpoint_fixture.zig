//! A sparse Qwen4-35B-A3B FP8 checkpoint for the XPU checker's host tests, laid out from the published facts.
const std = @import("std");
const builtin = @import("builtin");
const ple = @import("xpu_ple.zig");
const checkpoint = @import("xpu_checkpoint.zig");

/// The published config.json, unedited, and the extract of its index and shard headers (zig/tests/fixtures/qwen4_fp8).
pub const config = @embedFile("qwen4_fp8_config");
pub const facts = @embedFile("qwen4_fp8_facts");

/// One change to the published checkpoint: each test varies only this.
pub const Edit = struct {
    config: ?[]const u8 = null, // config.json in place of the published one; no shards are written
    drop: ?[]const u8 = null, // a tensor left out of its shard and the index
    shape: ?struct { name: []const u8, shape: []const u64 } = null, // a tensor written with another shape
    dtype: ?struct { name: []const u8, dtype: []const u8 } = null, // a tensor written as another dtype
    size: ?struct { head: usize, value: i64 } = null, // one n-gram head's vocabulary size
    grow: ?struct { head: usize, by: i64 } = null, // one n-gram head's vocabulary size, grown
    offset: ?struct { head: usize, value: i64 } = null, // one n-gram head's offset
    scale: u16 = 0x3f80, // the n-gram table's BF16 scale (1.0)
    rows: bool = true, // the rows the check gathers hold non-zero codes
};

const Tensor = struct { name: []const u8, dtype: []const u8, shape: []const u64, data: []const u8 = &.{} };
const Where = struct { file: []const u8, at: u64 }; // a tensor's file and its data's first byte there

pub const Fixture = struct {
    tmp: std.testing.TmpDir,
    root: [:0]u8,

    pub fn init(gpa: std.mem.Allocator, e: Edit) !Fixture {
        const io = std.testing.io;
        var f: Fixture = .{ .tmp = std.testing.tmpDir(.{}), .root = undefined };
        errdefer f.tmp.cleanup();
        f.root = try f.tmp.dir.realPathFileAlloc(io, ".", gpa);
        errdefer gpa.free(f.root);
        try f.tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = e.config orelse config });
        if (e.config == null) try f.shards(gpa, e);
        return f;
    }

    pub fn deinit(f: *Fixture, gpa: std.mem.Allocator) void {
        gpa.free(f.root);
        f.tmp.cleanup();
    }

    fn shards(f: *Fixture, gpa: std.mem.Allocator, e: Edit) !void {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, facts, .{});
        var index: std.Io.Writer.Allocating = .init(a);
        try index.writer.writeAll("{\"metadata\":{},\"weight_map\":{");
        var first = true;
        var list: std.ArrayList(Tensor) = .empty;
        const kinds = doc.object.get("experts").?.array.items;
        for (0..40) |layer| {
            list.clearRetainingCapacity();
            for (0..256) |expert| for (kinds) |k| {
                const name = try fill(a, k.object.get("name").?.string, &.{ .{ "{layer}", layer }, .{ "{expert}", expert } });
                try list.append(a, .{ .name = name, .dtype = k.object.get("dtype").?.string, .shape = try shapeOf(a, k) });
            };
            const file = try std.fmt.allocPrint(a, "experts-{d:0>2}.safetensors", .{layer});
            _ = try f.shard(a, file, list.items, e, &index.writer, &first);
        }
        const spec = try ple.readSpec(a, std.testing.io, f.root);
        const hash = try ple.Hash.init(.{ .vocab = spec.vocab, .ngram = spec.ngram, .per = spec.per, .base = spec.base, .divisor = spec.divisor, .shards = spec.shards, .seed = spec.seed, .eos = spec.eos, .ple_dim = spec.ple_dim, .ple_index = spec.ple_index });
        var sizes = hash.sizes;
        var offsets = hash.offsets;
        if (e.size) |s| sizes[s.head] = s.value;
        if (e.grow) |g| sizes[g.head] += g.by;
        if (e.offset) |o| offsets[o.head] = o.value;
        const scale = std.mem.toBytes(std.mem.nativeToLittle(u16, e.scale));
        list.clearRetainingCapacity();
        for (doc.object.get("ple").?.array.items) |t| {
            const name = t.object.get("name").?.string;
            const data: []const u8 = if (std.mem.endsWith(u8, name, "layer_multipliers")) try words(a, hash.mult[0..hash.n]) else if (std.mem.endsWith(u8, name, "ngram_heads_offsets")) try words(a, offsets[0..hash.heads]) else if (std.mem.endsWith(u8, name, "ngram_heads_vocab_sizes")) try words(a, sizes[0..hash.heads]) else try a.dupe(u8, &scale);
            try list.append(a, .{ .name = name, .dtype = t.object.get("dtype").?.string, .shape = try shapeOf(a, t), .data = data });
        }
        _ = try f.shard(a, "ple.safetensors", list.items, e, &index.writer, &first);
        const ngram = doc.object.get("ple_ngram").?.object;
        var at: [ple.max_shards]Where = undefined;
        for (0..8) |file_i| {
            list.clearRetainingCapacity();
            for (file_i * 16..file_i * 16 + 16) |s| {
                const name = try fill(a, ngram.get("name").?.string, &.{.{ "{shard}", s }});
                try list.append(a, .{ .name = name, .dtype = ngram.get("dtype").?.string, .shape = try shapeOf(a, .{ .object = ngram }) });
            }
            const file = try std.fmt.allocPrint(a, "ngram-{d}.safetensors", .{file_i});
            const begins = try f.shard(a, file, list.items, e, &index.writer, &first);
            for (begins, file_i * 16..) |b, s| at[s] = .{ .file = file, .at = b };
        }
        try index.writer.writeAll("}}");
        try f.tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
        if (e.rows) try f.gathered(hash, &at);
    }

    /// Non-zero codes in every row the check gathers for its tokens, from the hash the table was written with.
    fn gathered(f: *Fixture, hash: ple.Hash, at: []const Where) !void {
        const io = std.testing.io;
        var history = [_]i64{ hash.eos, hash.eos };
        var ids: [ple.max_heads]i64 = undefined;
        var row: [128]u8 = undefined;
        for (checkpoint.tokens(hash.eos)) |token| {
            try ple.lastIds(hash, &history, token, ids[0..hash.heads]);
            for (ids[0..hash.heads], 0..) |id, i| {
                const loc = try hash.locate(id);
                for (&row, 0..) |*code, j| code.* = @intCast(0x30 + (i + j) % 16); // small positive E4M3 values
                const w = at[loc.shard];
                const file = try f.tmp.dir.openFile(io, w.file, .{ .mode = .read_write });
                defer file.close(io);
                try file.writePositionalAll(io, row[0..hash.dh], w.at + loc.local * hash.dh);
            }
            history = .{ history[1], token };
        }
    }

    /// A safetensors file of `list` (sparse: only given data is written), its names into the index; data starts.
    fn shard(f: *Fixture, a: std.mem.Allocator, file: []const u8, list: []const Tensor, e: Edit, index: *std.Io.Writer, first: *bool) ![]u64 {
        var header: std.Io.Writer.Allocating = .init(a);
        try header.writer.writeByte('{');
        var end: u64 = 0;
        var kept: std.ArrayList(Tensor) = .empty;
        const begins = try a.alloc(u64, list.len);
        @memset(begins, 0); // a dropped tensor has none
        for (list, 0..) |t0, i| {
            var t = t0;
            if (e.drop) |d| if (std.mem.eql(u8, d, t.name)) continue;
            if (e.shape) |s| if (std.mem.eql(u8, s.name, t.name)) {
                t.shape = s.shape;
            };
            if (e.dtype) |d| if (std.mem.eql(u8, d.name, t.name)) {
                t.dtype = d.dtype;
            };
            var n: u64 = size(t.dtype);
            for (t.shape) |d| n *= d;
            if (kept.items.len > 0) try header.writer.writeByte(',');
            try header.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
            for (t.shape, 0..) |d, j| try header.writer.print("{s}{d}", .{ if (j == 0) "" else ",", d });
            try header.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ end, end + n });
            begins[i] = end;
            try kept.append(a, t);
            end += n;
            try index.print("{s}\"{s}\":\"{s}\"", .{ if (first.*) "" else ",", t.name, file });
            first.* = false;
        }
        try header.writer.writeByte('}');
        while (header.written().len % 8 != 0) try header.writer.writeByte(' ');
        const text = header.written();
        const io = std.testing.io;
        const out = try f.tmp.dir.createFile(io, file, .{ .read = true });
        defer out.close(io);
        markSparse(out);
        const start: u64 = 8 + text.len;
        try out.writePositionalAll(io, &std.mem.toBytes(std.mem.nativeToLittle(u64, text.len)), 0);
        try out.writePositionalAll(io, text, 8);
        try out.setLength(io, start + end);
        var at: u64 = 0;
        for (kept.items) |t| {
            var n: u64 = size(t.dtype);
            for (t.shape) |d| n *= d;
            if (t.data.len > 0) try out.writePositionalAll(io, t.data[0..@min(t.data.len, n)], start + at);
            at += n;
        }
        for (begins) |*b| b.* += start;
        return begins;
    }
};

fn size(dtype: []const u8) u64 {
    if (std.mem.eql(u8, dtype, "F32")) return 4;
    if (std.mem.eql(u8, dtype, "I64")) return 8;
    if (std.mem.eql(u8, dtype, "BF16")) return 2;
    return 1; // F8_E4M3
}

fn shapeOf(a: std.mem.Allocator, v: std.json.Value) ![]u64 {
    const items = v.object.get("shape").?.array.items;
    const out = try a.alloc(u64, items.len);
    for (items, out) |d, *o| o.* = @intCast(d.integer);
    return out;
}

fn words(a: std.mem.Allocator, values: []const i64) ![]u8 {
    const out = try a.alloc(u8, values.len * 8);
    for (values, 0..) |v, i| std.mem.writeInt(i64, out[i * 8 ..][0..8], v, .little);
    return out;
}

fn fill(a: std.mem.Allocator, template: []const u8, subs: []const struct { []const u8, usize }) ![]const u8 {
    var text: []const u8 = template;
    for (subs) |s| {
        var buf: [24]u8 = undefined;
        text = try std.mem.replaceOwned(u8, a, text, s[0], try std.fmt.bufPrint(&buf, "{d}", .{s[1]}));
    }
    return text;
}

// Windows requires an explicit sparse attribute before extending a file across unwritten checkpoint ranges.
fn markSparse(file: std.Io.File) void {
    if (builtin.os.tag == .windows) {
        const w = std.os.windows;
        const api = struct {
            extern "kernel32" fn DeviceIoControl(
                handle: w.HANDLE,
                control: w.DWORD,
                input: ?*const anyopaque,
                input_bytes: w.DWORD,
                output: ?*anyopaque,
                output_bytes: w.DWORD,
                returned_bytes: *w.DWORD,
                overlapped: ?*anyopaque,
            ) callconv(.winapi) w.BOOL;
        };
        const FSCTL_SET_SPARSE: w.DWORD = 0x000900c4;
        var returned: w.DWORD = 0;
        // FSCTL_SET_SPARSE is optional on filesystems without sparse-file support.
        _ = api.DeviceIoControl(file.handle, FSCTL_SET_SPARSE, null, 0, null, 0, &returned, null);
    }
}
