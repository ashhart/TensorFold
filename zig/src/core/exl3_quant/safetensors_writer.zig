//! Atomic staged sharded safetensors writer for EXL3 checkpoints, index, and config.json.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;

/// Default maximum payload bytes per safetensors shard (~4 GiB).
pub const default_max_shard_bytes: u64 = 4 * 1024 * 1024 * 1024;

/// EXL3 quantization_config fields written into config.json.
pub const QuantConfig = struct {
    bits: f64 = 4.0,
    head_bits: u16 = 6,
    out_scales: bool = true,
    codebook: params.Codebook = .mul1,
};

/// Configuration for the staged safetensors checkpoint writer.
pub const Options = struct {
    max_shard_bytes: u64 = default_max_shard_bytes,
    quant_config: ?QuantConfig = null,
    /// Optional original config.json text to preserve non-quantization fields.
    base_config_json: ?[]const u8 = null,
    /// Metadata tag written under "__metadata__.format" in safetensors headers.
    format_tag: []const u8 = "pt",
};

/// Summary returned upon atomic publication of the output checkpoint directory.
pub const FinishInfo = struct {
    num_shards: usize,
    num_tensors: usize,
    total_bytes: u64,
};

const TensorEntry = struct {
    name: []u8,
    dtype: []u8,
    shape: []usize,
    begin: u64,
    end: u64,
};

const WeightBinding = struct {
    name: []u8,
    shard_index: usize,
};

fn disableFileCache(file: Io.File) void {
    if (comptime builtin.os.tag == .macos) {
        _ = std.c.fcntl(file.handle, 48, @as(c_int, 1)); // F_NOCACHE keeps write-once shards out of macOS UBC.
    }
}

fn dtypeElementBytes(dtype: []const u8) !u64 {
    const one = [_][]const u8{ "BOOL", "U8", "I8", "F8_E4M3", "F8_E5M2", "F8_E8M0" };
    const two = [_][]const u8{ "I16", "U16", "F16", "BF16" };
    const four = [_][]const u8{ "I32", "U32", "F32" };
    const eight = [_][]const u8{ "I64", "U64", "F64" };
    for (one) |d| if (std.mem.eql(u8, dtype, d)) return 1;
    for (two) |d| if (std.mem.eql(u8, dtype, d)) return 2;
    for (four) |d| if (std.mem.eql(u8, dtype, d)) return 4;
    for (eight) |d| if (std.mem.eql(u8, dtype, d)) return 8;
    return error.UnsupportedDType;
}

fn expectedByteLen(dtype: []const u8, shape: []const usize) !u64 {
    var total = try dtypeElementBytes(dtype);
    for (shape) |d| {
        total = std.math.mul(u64, total, @as(u64, d)) catch return error.TensorTooLarge;
    }
    return total;
}

/// Builds a config.json document with EXL3 quantization_config merged into optional base JSON.
pub fn mergeConfigJson(gpa: Allocator, base_json: ?[]const u8, qcfg: QuantConfig) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var root_obj: std.json.ObjectMap = .empty;
    if (base_json) |src| {
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, src, .{});
        if (parsed != .object) return error.InvalidConfigJson;
        root_obj = parsed.object;
    }

    var qobj: std.json.ObjectMap = .empty;
    try qobj.put(a, "quant_method", .{ .string = "exl3" });
    const bits_val: std.json.Value = if (@floor(qcfg.bits) == qcfg.bits and qcfg.bits >= 0.0 and qcfg.bits <= 64.0)
        .{ .integer = @intFromFloat(qcfg.bits) }
    else
        .{ .float = qcfg.bits };
    try qobj.put(a, "bits", bits_val);
    try qobj.put(a, "head_bits", .{ .integer = @intCast(qcfg.head_bits) });
    try qobj.put(a, "out_scales", .{ .bool = qcfg.out_scales });
    try qobj.put(a, "codebook", .{ .string = @tagName(qcfg.codebook) });

    try root_obj.put(a, "quantization_config", .{ .object = qobj });
    return try std.json.Stringify.valueAlloc(gpa, std.json.Value{ .object = root_obj }, .{ .whitespace = .indent_2 });
}

/// Streaming atomic staged sharded safetensors writer.
pub const ShardWriter = struct {
    gpa: Allocator,
    io: Io,
    out_dir: []u8,
    stage_dir: []u8,
    existing_empty: bool,
    stage_active: bool,
    opts: Options,
    shard_count: usize = 0,
    active_bytes: u64 = 0,
    total_bytes: u64 = 0,
    active_data_file: ?Io.File = null,
    active_entries: std.ArrayListUnmanaged(TensorEntry) = .empty,
    bindings: std.ArrayListUnmanaged(WeightBinding) = .empty,
    seen: std.StringHashMapUnmanaged(void) = .empty,

    /// Creates a unique staging directory beside `out_dir`; refuses non-empty targets.
    pub fn init(gpa: Allocator, io: Io, out_dir: []const u8, opts: Options) !ShardWriter {
        if (out_dir.len == 0 or opts.max_shard_bytes == 0) return error.InvalidOutput;
        const base = std.fs.path.basename(out_dir);
        if (base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..")) {
            return error.InvalidOutput;
        }
        const cwd = Io.Dir.cwd();
        var exists = true;
        const st = cwd.statFile(io, out_dir, .{ .follow_symlinks = false }) catch |e| switch (e) {
            error.FileNotFound, error.NotDir => blk: {
                exists = false;
                break :blk null;
            },
            else => return e,
        };
        if (st) |s| {
            if (s.kind != .directory) return error.OutputNotEmpty;
            var d = try cwd.openDir(io, out_dir, .{ .iterate = true });
            defer d.close(io);
            var it = d.iterate();
            if (try it.next(io) != null) return error.OutputNotEmpty;
        }
        const parent = std.fs.path.dirname(out_dir) orelse ".";
        try cwd.createDirPath(io, parent);

        var stage_path: ?[]u8 = null;
        for (0..100) |attempt| {
            const ns: u64 = @truncate(@as(u96, @bitCast(Io.Clock.awake.now(io).toNanoseconds())));
            const nonce = ns ^ (@as(u64, attempt) *% 0x9E37_79B9_7F4A_7C15);
            const cand = try std.fmt.allocPrint(gpa, "{s}/.{s}.exl3-tmp-{x}", .{ parent, base, nonce });
            cwd.createDir(io, cand, .default_dir) catch |e| switch (e) {
                error.PathAlreadyExists => {
                    gpa.free(cand);
                    continue;
                },
                else => {
                    gpa.free(cand);
                    return e;
                },
            };
            stage_path = cand;
            break;
        }
        const stage_dir = stage_path orelse return error.TempDirectoryUnavailable;
        errdefer {
            cwd.deleteTree(io, stage_dir) catch {};
            gpa.free(stage_dir);
        }
        const owned_out = try gpa.dupe(u8, out_dir);
        return .{
            .gpa = gpa,
            .io = io,
            .out_dir = owned_out,
            .stage_dir = stage_dir,
            .existing_empty = exists,
            .stage_active = true,
            .opts = opts,
        };
    }

    pub fn deinit(self: *ShardWriter) void {
        if (self.active_data_file) |f| {
            f.close(self.io);
            self.active_data_file = null;
        }
        self.clearActiveEntries();
        self.active_entries.deinit(self.gpa);
        for (self.bindings.items) |b| self.gpa.free(b.name);
        self.bindings.deinit(self.gpa);
        self.seen.deinit(self.gpa);
        if (self.stage_active) {
            Io.Dir.cwd().deleteTree(self.io, self.stage_dir) catch {};
            self.stage_active = false;
        }
        self.gpa.free(self.stage_dir);
        self.gpa.free(self.out_dir);
        self.* = undefined;
    }

    fn clearActiveEntries(self: *ShardWriter) void {
        for (self.active_entries.items) |e| {
            self.gpa.free(e.name);
            self.gpa.free(e.dtype);
            self.gpa.free(e.shape);
        }
        self.active_entries.clearRetainingCapacity();
    }

    /// Appends one raw tensor (verbatim copy for non-quantized weights or custom tensors).
    pub fn addTensor(
        self: *ShardWriter,
        name: []const u8,
        dtype: []const u8,
        shape: []const usize,
        bytes: []const u8,
    ) !void {
        if (!self.stage_active) return error.WriterFinished;
        if (name.len == 0 or std.mem.eql(u8, name, "__metadata__")) return error.InvalidTensorName;
        if (self.seen.contains(name)) return error.DuplicateTensor;
        const want_len = try expectedByteLen(dtype, shape);
        if (bytes.len != want_len) return error.TensorSizeMismatch;

        if (self.active_entries.items.len > 0 and self.active_bytes + bytes.len > self.opts.max_shard_bytes) {
            try self.flushShard();
        }
        try self.appendTensorUnchecked(name, dtype, shape, bytes);
    }

    fn appendTensorUnchecked(
        self: *ShardWriter,
        name: []const u8,
        dtype: []const u8,
        shape: []const usize,
        bytes: []const u8,
    ) !void {
        if (self.active_data_file == null) {
            const data_path = try std.fs.path.join(self.gpa, &.{ self.stage_dir, "shard-data.bin" });
            defer self.gpa.free(data_path);
            const f = try Io.Dir.cwd().createFile(self.io, data_path, .{});
            disableFileCache(f);
            self.active_data_file = f;
        }
        if (bytes.len > 0) {
            try self.active_data_file.?.writeStreamingAll(self.io, bytes);
        }

        const owned_name = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(owned_name);
        const owned_dtype = try self.gpa.dupe(u8, dtype);
        errdefer self.gpa.free(owned_dtype);
        const owned_shape = try self.gpa.dupe(usize, shape);
        errdefer self.gpa.free(owned_shape);

        const begin = self.active_bytes;
        const end = begin + @as(u64, bytes.len);
        try self.active_entries.append(self.gpa, .{
            .name = owned_name,
            .dtype = owned_dtype,
            .shape = owned_shape,
            .begin = begin,
            .end = end,
        });
        const bind_name = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(bind_name);
        try self.bindings.append(self.gpa, .{ .name = bind_name, .shard_index = self.shard_count });
        try self.seen.put(self.gpa, bind_name, {});

        self.active_bytes = end;
        self.total_bytes += @as(u64, bytes.len);
    }

    /// Appends one complete EXL3 quantized group: trellis, suh, svh, optional bias, and marker.
    pub fn addQuantizedLayer(
        self: *ShardWriter,
        prefix: []const u8,
        layer: *const params.QuantizedLayer,
        bias_f16: ?[]const f16,
    ) !void {
        if (!self.stage_active) return error.WriterFinished;
        if (prefix.len == 0) return error.InvalidTensorName;
        if (layer.k == 0 or layer.n == 0 or layer.k % params.hadamard_dim != 0 or layer.n % params.hadamard_dim != 0) {
            return error.InvalidShape;
        }
        const tk = layer.k / params.tile_dim;
        const tn = layer.n / params.tile_dim;
        const tw = layer.width.tileWords();
        if (layer.trellis.len != tk * tn * tw or layer.suh.len != layer.k or layer.svh.len != layer.n) {
            return error.InvalidShape;
        }
        if (bias_f16) |b| if (b.len > layer.n) return error.InvalidShape;

        const marker = params.markerInfo(layer.codebook);
        const group_bytes: u64 = @as(u64, layer.trellis.len) * 2 +
            @as(u64, layer.suh.len) * 2 +
            @as(u64, layer.svh.len) * 2 +
            (if (bias_f16 != null) @as(u64, layer.n) * 2 else 0) +
            (if (marker != null) @as(u64, 4) else 0);

        if (self.active_entries.items.len > 0 and self.active_bytes + group_bytes > self.opts.max_shard_bytes) {
            try self.flushShard();
        }

        const trellis_name = try std.fmt.allocPrint(self.gpa, "{s}.trellis", .{prefix});
        defer self.gpa.free(trellis_name);
        const suh_name = try std.fmt.allocPrint(self.gpa, "{s}.suh", .{prefix});
        defer self.gpa.free(suh_name);
        const svh_name = try std.fmt.allocPrint(self.gpa, "{s}.svh", .{prefix});
        defer self.gpa.free(svh_name);

        try self.addSliceI16(trellis_name, &.{ tk, tn, tw }, layer.trellis);
        try self.addSliceF16(suh_name, &.{layer.k}, layer.suh);
        try self.addSliceF16(svh_name, &.{layer.n}, layer.svh);

        if (bias_f16) |b| {
            const bias_name = try std.fmt.allocPrint(self.gpa, "{s}.bias", .{prefix});
            defer self.gpa.free(bias_name);
            if (b.len == layer.n) {
                try self.addSliceF16(bias_name, &.{layer.n}, b);
            } else {
                const padded = try self.gpa.alloc(f16, layer.n);
                defer self.gpa.free(padded);
                @memset(padded, 0.0);
                @memcpy(padded[0..b.len], b);
                try self.addSliceF16(bias_name, &.{layer.n}, padded);
            }
        }

        if (marker) |m| {
            const marker_name = try std.fmt.allocPrint(self.gpa, "{s}.{s}", .{ prefix, m.name });
            defer self.gpa.free(marker_name);
            var raw: [4]u8 = undefined;
            std.mem.writeInt(u32, &raw, m.value, .little);
            try self.addTensor(marker_name, "I32", &.{1}, &raw);
        }
    }

    fn addSliceI16(self: *ShardWriter, name: []const u8, shape: []const usize, data: []const i16) !void {
        if (comptime builtin.cpu.arch.endian() == .little) {
            return self.addTensor(name, "I16", shape, std.mem.sliceAsBytes(data));
        }
        const tmp = try self.gpa.alloc(u8, data.len * 2);
        defer self.gpa.free(tmp);
        for (data, 0..) |v, i| std.mem.writeInt(i16, tmp[i * 2 ..][0..2], v, .little);
        return self.addTensor(name, "I16", shape, tmp);
    }

    fn addSliceF16(self: *ShardWriter, name: []const u8, shape: []const usize, data: []const f16) !void {
        if (comptime builtin.cpu.arch.endian() == .little) {
            return self.addTensor(name, "F16", shape, std.mem.sliceAsBytes(data));
        }
        const tmp = try self.gpa.alloc(u8, data.len * 2);
        defer self.gpa.free(tmp);
        for (data, 0..) |v, i| std.mem.writeInt(u16, tmp[i * 2 ..][0..2], @bitCast(v), .little);
        return self.addTensor(name, "F16", shape, tmp);
    }

    fn flushShard(self: *ShardWriter) !void {
        if (self.active_entries.items.len == 0) return;
        if (self.active_data_file) |f| {
            f.close(self.io);
            self.active_data_file = null;
        }

        var hdr: std.ArrayListUnmanaged(u8) = .empty;
        defer hdr.deinit(self.gpa);
        try hdr.print(self.gpa, "{{\"__metadata__\":{{\"format\":{f}}}", .{std.json.fmt(self.opts.format_tag, .{})});
        for (self.active_entries.items) |e| {
            try hdr.print(self.gpa, ",{f}:{{\"dtype\":{f},\"shape\":[", .{
                std.json.fmt(e.name, .{}),
                std.json.fmt(e.dtype, .{}),
            });
            for (e.shape, 0..) |d, i| {
                if (i != 0) try hdr.append(self.gpa, ',');
                try hdr.print(self.gpa, "{d}", .{d});
            }
            try hdr.print(self.gpa, "],\"data_offsets\":[{d},{d}]}}", .{ e.begin, e.end });
        }
        try hdr.append(self.gpa, '}');
        while ((hdr.items.len & 7) != 0) try hdr.append(self.gpa, ' ');

        const shard_tmp = try std.fmt.allocPrint(self.gpa, "{s}/shard-{d:0>5}.tmp", .{
            self.stage_dir,
            self.shard_count + 1,
        });
        defer self.gpa.free(shard_tmp);
        const data_path = try std.fs.path.join(self.gpa, &.{ self.stage_dir, "shard-data.bin" });
        defer self.gpa.free(data_path);

        const cwd = Io.Dir.cwd();
        {
            var out_file = try cwd.createFile(self.io, shard_tmp, .{});
            defer out_file.close(self.io);
            disableFileCache(out_file);
            var len_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_le, hdr.items.len, .little);
            try out_file.writeStreamingAll(self.io, &len_le);
            try out_file.writeStreamingAll(self.io, hdr.items);

            if (self.active_bytes > 0) {
                var in_file = try cwd.openFile(self.io, data_path, .{});
                defer in_file.close(self.io);
                disableFileCache(in_file);
                const copy_buf = try self.gpa.alloc(u8, 256 << 10);
                defer self.gpa.free(copy_buf);
                while (true) {
                    const got = in_file.readStreaming(self.io, &.{copy_buf}) catch |err| switch (err) {
                        error.EndOfStream => break,
                        else => return err,
                    };
                    if (got == 0) break;
                    try out_file.writeStreamingAll(self.io, copy_buf[0..got]);
                }
            }
        }
        cwd.deleteFile(self.io, data_path) catch {};

        self.clearActiveEntries();
        self.active_bytes = 0;
        self.shard_count += 1;
    }

    /// Finalizes shards, writes index/config JSON, and atomically publishes out_dir.
    pub fn finish(self: *ShardWriter) !FinishInfo {
        if (!self.stage_active) return error.WriterFinished;
        if (self.active_entries.items.len > 0) try self.flushShard();
        if (self.shard_count == 0) return error.EmptyCheckpoint;

        const cwd = Io.Dir.cwd();
        const names = try self.gpa.alloc([]u8, self.shard_count);
        defer {
            for (names) |s| self.gpa.free(s);
            self.gpa.free(names);
        }
        for (0..self.shard_count) |i| {
            names[i] = if (self.shard_count == 1)
                try self.gpa.dupe(u8, "model.safetensors")
            else
                try std.fmt.allocPrint(self.gpa, "model-{d:0>5}-of-{d:0>5}.safetensors", .{
                    i + 1,
                    self.shard_count,
                });
            const src = try std.fmt.allocPrint(self.gpa, "{s}/shard-{d:0>5}.tmp", .{ self.stage_dir, i + 1 });
            defer self.gpa.free(src);
            const dst = try std.fs.path.join(self.gpa, &.{ self.stage_dir, names[i] });
            defer self.gpa.free(dst);
            try cwd.rename(src, cwd, dst, self.io);
        }

        try self.writeIndexJson(names);
        if (self.opts.quant_config) |qcfg| {
            const cfg_bytes = try mergeConfigJson(self.gpa, self.opts.base_config_json, qcfg);
            defer self.gpa.free(cfg_bytes);
            const cfg_path = try std.fs.path.join(self.gpa, &.{ self.stage_dir, "config.json" });
            defer self.gpa.free(cfg_path);
            try cwd.writeFile(self.io, .{ .sub_path = cfg_path, .data = cfg_bytes });
        } else if (self.opts.base_config_json) |raw_cfg| {
            const cfg_path = try std.fs.path.join(self.gpa, &.{ self.stage_dir, "config.json" });
            defer self.gpa.free(cfg_path);
            try cwd.writeFile(self.io, .{ .sub_path = cfg_path, .data = raw_cfg });
        }

        try self.publishStage();
        return .{
            .num_shards = self.shard_count,
            .num_tensors = self.bindings.items.len,
            .total_bytes = self.total_bytes,
        };
    }

    fn writeIndexJson(self: *ShardWriter, shard_names: []const []u8) !void {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(self.gpa);
        try buf.print(self.gpa, "{{\n  \"metadata\": {{\n    \"total_size\": {d}\n  }},\n  \"weight_map\": {{\n", .{
            self.total_bytes,
        });
        for (self.bindings.items, 0..) |b, i| {
            const comma: []const u8 = if (i + 1 < self.bindings.items.len) "," else "";
            try buf.print(self.gpa, "    {f}: {f}{s}\n", .{
                std.json.fmt(b.name, .{}),
                std.json.fmt(shard_names[b.shard_index], .{}),
                comma,
            });
        }
        try buf.appendSlice(self.gpa, "  }\n}\n");

        const idx_path = try std.fs.path.join(self.gpa, &.{ self.stage_dir, "model.safetensors.index.json" });
        defer self.gpa.free(idx_path);
        try Io.Dir.cwd().writeFile(self.io, .{ .sub_path = idx_path, .data = buf.items });
    }

    fn publishStage(self: *ShardWriter) !void {
        const cwd = Io.Dir.cwd();
        cwd.rename(self.stage_dir, cwd, self.out_dir, self.io) catch |e| {
            if (!self.existing_empty) return e;
            switch (e) {
                error.DirNotEmpty => {},
                else => return e,
            }
            var d = try cwd.openDir(self.io, self.out_dir, .{ .iterate = true });
            var empty = true;
            {
                defer d.close(self.io);
                var it = d.iterate();
                empty = (try it.next(self.io) == null);
            }
            if (!empty) return error.OutputNotEmpty;
            try cwd.deleteDir(self.io, self.out_dir);
            cwd.rename(self.stage_dir, cwd, self.out_dir, self.io) catch |rename_err| {
                cwd.createDirPath(self.io, self.out_dir) catch {};
                return rename_err;
            };
        };
        self.stage_active = false;
    }
};
