//! Prepare a BF16 projection shard over the original Nano MXFP4 checkpoint.
const std = @import("std");
const exl3_format = @import("core").exl3_format;
const st = @import("core").safetensors;
const bf = @import("bf16_round");
const decoder = @import("exl3_projection_decode");
const config = @import("config.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const cwd = Io.Dir.cwd();
const index_name = "consolidated.safetensors.index.json";
const dense_name = "nemochonk-h2-bf16.safetensors";
const trunk = "exl3_h2_full.safetensors";
const head = "lm_head_5b.safetensors";

const Matrix = struct {
    tiles: []const i16,
    su: []const f16,
    sv: []const f16,
    width: exl3_format.Width,

    fn get(file: *const st.File, prefix: []const u8, suffix: []const u8) !st.Tensor {
        var key: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&key, "{s}.{s}", .{ prefix, suffix });
        return file.get(name) orelse error.MissingH2Part;
    }

    fn read(file: *const st.File, prefix: []const u8, k: usize, n: usize, bits: u16) !Matrix {
        const marker = try get(file, prefix, "mul1");
        if (!marker.is(.i32, &.{}) or std.mem.readInt(u32, marker.bytes[0..4], .little) != exl3_format.Mul1Mul)
            return error.BadH2Codebook;
        const t = try get(file, prefix, "trellis");
        const u = try get(file, prefix, "suh");
        const v = try get(file, prefix, "svh");
        if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or
            !t.is(.i16, &.{ k / 16, n / 16, 16 * bits }) or !u.is(.f16, &.{k}) or !v.is(.f16, &.{n}))
            return error.BadH2Shape;
        for ([_]st.Tensor{ t, u, v }) |tensor| if (@intFromPtr(tensor.bytes.ptr) % 2 != 0) return error.BadH2Alignment;
        const m = Matrix{
            .tiles = std.mem.bytesAsSlice(i16, @as([]align(2) const u8, @alignCast(t.bytes))),
            .su = std.mem.bytesAsSlice(f16, @as([]align(2) const u8, @alignCast(u.bytes))),
            .sv = std.mem.bytesAsSlice(f16, @as([]align(2) const u8, @alignCast(v.bytes))),
            .width = .{ .halves = bits * 2 },
        };
        for (m.su) |s| if (!std.math.isFinite(s)) return error.BadH2Scale;
        for (m.sv) |s| if (!std.math.isFinite(s)) return error.BadH2Scale;
        return m;
    }

    // One complete Hadamard group of output rows, transposed from EXL3 [K,N] to checkpoint [N,K].
    fn rows(m: Matrix, start: usize, out: []u16) void {
        const k = m.su.len;
        const n = m.sv.len;
        const words = m.width.tileWords();
        var block: [128][128]f32 = undefined;
        var col: [128]f32 = undefined;
        for (0..k / 128) |kb| {
            for (0..8) |r| {
                for (0..8) |c| {
                    const offset = ((kb * 8 + r) * (n / 16) + start / 16 + c) * words;
                    const tile = m.tiles[offset..][0..words];
                    for (0..256) |p| {
                        const pos = decoder.placement(@intCast(p));
                        const state = decoder.state(m.width, tile, @intCast(p));
                        block[c * 16 + pos.col][r * 16 + pos.row] = @floatCast(decoder.value(.mul1, state));
                    }
                }
            }
            for (&block) |*row| decoder.hadamard(row);
            for (0..128) |i| {
                const x = kb * 128 + i;
                const scale: f32 = @floatCast(m.su[x]);
                for (0..128) |j| col[j] = block[j][i] * scale;
                decoder.hadamard(&col);
                for (0..128) |j| out[j * k + x] = bf.bits(col[j] * @as(f32, @floatCast(m.sv[start + j])));
            }
        }
    }
};

test "NemoChonk H2 decodes 4, 5 and 6 bits with both scales and correct tile strides" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3234);
    var words: [16 * 16 * 96]i16 = undefined;
    var su: [256]f16 = undefined;
    var sv: [256]f16 = undefined;
    for (&words) |*w| w.* = prng.random().int(i16);
    for (&su, &sv, 0..) |*u, *v, i| {
        u.* = if (i % 3 == 0) -0.5 else 0.125;
        v.* = if (i % 7 == 0) 0.25 else -2;
    }
    const ref = try a.alloc(f64, 256 * 256);
    defer a.free(ref);
    const scratch = try a.alloc(f64, 2 * ref.len);
    defer a.free(scratch);
    const out = try a.alloc(u16, 128 * 256);
    defer a.free(out);
    for ([_]u16{ 8, 10, 12 }) |h| {
        const m = Matrix{ .tiles = &words, .su = &su, .sv = &sv, .width = .{ .halves = h } };
        m.rows(128, out);
        exl3_format.dequantize(m.width, .mul1, &words, 16, 16, &su, &sv, ref, scratch);
        for (out, 0..) |bits, i| {
            const expected = ref[(i % 256) * 256 + 128 + i / 256];
            try std.testing.expectApproxEqAbs(expected, @as(f64, bf.value(bits)), @abs(expected) / 256 + 0.000002);
        }
    }
}

const Plan = struct {
    a: Allocator,
    full: *const st.File,
    override: *const st.File,
    map: std.json.ObjectMap,
    base: std.StringHashMapUnmanaged(st.Entry) = .empty,
    matrices: std.ArrayList(Matrix) = .empty,
    header: std.json.ObjectMap = .empty,
    size: usize = 0,

    fn add(p: *Plan, prefix: []const u8, bits: u16) !void {
        const name = try std.fmt.allocPrint(p.a, "{s}.weight", .{prefix});
        const entry = p.base.get(name) orelse return error.MissingBaseWeight;
        if (entry.dtype != .bf16 or entry.rank != 2) return error.BadBaseWeight;
        const n = entry.shape[0];
        const k = entry.shape[1];
        var m = try Matrix.read(p.full, prefix, k, n, bits);
        if (std.mem.eql(u8, prefix, "output")) m = try Matrix.read(p.override, prefix, k, n, 5);
        const end = try std.math.add(usize, p.size, entry.end - entry.begin);
        var obj: std.json.ObjectMap = .empty;
        try obj.put(p.a, "dtype", .{ .string = "BF16" });
        try obj.put(p.a, "shape", try pair(p.a, n, k));
        try obj.put(p.a, "data_offsets", try pair(p.a, p.size, end));
        try p.header.putNoClobber(p.a, name, .{ .object = obj });
        try p.matrices.append(p.a, m);
        p.map.getPtr(name).?.* = .{ .string = dense_name };
        p.size = end;
    }

    fn pair(a: Allocator, x: usize, y: usize) !std.json.Value {
        var items = std.json.Array.init(a);
        try items.append(.{ .integer = @intCast(x) });
        try items.append(.{ .integer = @intCast(y) });
        return .{ .array = items };
    }

    fn layer(p: *Plan, sub: u32, suffix: []const u8, bits: u16) !void {
        var buf: [128]u8 = undefined;
        try p.add(try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ sub, suffix }), bits);
    }

    fn build(p: *Plan, cfg: *const config.Config) !void {
        if (cfg.hidden != 3072 or cfg.vocab != 262144 or cfg.num_gdp != 32 or cfg.num_dsa != 8 or
            cfg.num_moe != 28 or cfg.num_dense_ffn != 4 or cfg.experts != 512 or cfg.latent != 768 or
            cfg.moe_inter != 4096) return error.WrongH2Base;
        if (p.full.names.count() != 313 * 4 or p.override.names.count() != 4) return error.IncompleteH2Overlay;
        for (cfg.blocks()) |b| {
            const sub = b.mixer_sub;
            const bits: u16 = if (b.mixer == .gdp) 4 else 6;
            try p.layer(sub, "attention.wq", bits);
            try p.layer(sub, "attention.wk", 6);
            try p.layer(sub, "attention.wv", bits);
            try p.layer(sub, "attention.wo", bits);
            if (b.mixer == .gdp) try p.layer(sub, "attention.wo_gate", 4);
            switch (b.ffn) {
                .dense => {
                    try p.layer(b.ffn_sub, "ffn.ffn.w1", 6);
                    try p.layer(b.ffn_sub, "ffn.ffn.w2", 6);
                },
                .moe => {
                    try p.checkExperts(sub);
                    try p.layer(sub, "routed_expert_down_proj", 4);
                    try p.layer(sub, "routed_expert_up_proj", 4);
                    try p.layer(sub, "shared_experts.w1", 4);
                    try p.layer(sub, "shared_experts.w2", 4);
                },
                .none => {},
            }
        }
        try p.add("output", 6);
    }

    fn checkExperts(p: *Plan, sub: u32) !void {
        for (0..512) |i| {
            for ([_][]const u8{ "w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale" }, [_]usize{ 4096, 4096, 768, 768 }, [_]usize{ 384, 24, 2048, 128 }) |suffix, n, k| {
                var buf: [128]u8 = undefined;
                const name = try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.{s}", .{ sub, i, suffix });
                const e = p.base.get(name) orelse return error.MissingMxfp4Expert;
                if (e.dtype != .u8 or e.rank != 2 or e.shape[0] != n or e.shape[1] != k) return error.BadMxfp4Expert;
            }
        }
    }

    fn write(p: *Plan, io: Io, dir: Io.Dir) !void {
        const file = try dir.createFile(io, dense_name, .{ .exclusive = true });
        defer file.close(io);
        const text = try std.json.Stringify.valueAlloc(p.a, std.json.Value{ .object = p.header }, .{});
        const padded = std.mem.alignForward(usize, text.len, 8);
        var length: [8]u8 = undefined;
        std.mem.writeInt(u64, &length, padded, .little);
        try file.writeStreamingAll(io, &length);
        try file.writeStreamingAll(io, text);
        try file.writeStreamingAll(io, "        "[0 .. padded - text.len]);
        var max_k: usize = 0;
        for (p.matrices.items) |m| max_k = @max(max_k, m.su.len);
        const buf = try p.a.alloc(u16, 128 * max_k);
        for (p.matrices.items) |m| {
            const rows = buf[0 .. 128 * m.su.len];
            for (0..m.sv.len / 128) |nb| {
                m.rows(nb * 128, rows);
                try file.writeStreamingAll(io, std.mem.sliceAsBytes(rows));
            }
        }
    }
};

fn checkProfile(a: Allocator, bytes: []const u8) !void {
    const Profile = struct {
        format: []const u8,
        base_model: []const u8,
        profile: []const u8,
        files: struct { exl3_trunk: []const u8, lm_head: []const u8 },
    };
    const meta = try std.json.parseFromSliceLeaky(Profile, a, bytes, .{ .ignore_unknown_fields = true });
    if (!std.mem.eql(u8, meta.format, "tandemllm-exl3-overlay") or
        !std.mem.eql(u8, meta.profile, "nemochonk-exl3-h2-mxfp4") or
        !std.mem.eql(u8, meta.base_model, "mistralai/NemoChonk-Nano-95B-A7B-Preview") or
        !std.mem.eql(u8, meta.files.exl3_trunk, trunk) or !std.mem.eql(u8, meta.files.lm_head, head))
        return error.WrongH2Profile;
}

fn normalizeOutput(raw: []const u8) ![]const u8 {
    const out = std.mem.trimEnd(u8, raw, "/\\");
    if (out.len == 0 or std.fs.path.basename(out).len == 0) return error.BadOutput;
    return out;
}

fn checkOutputAbsent(io: Io, raw: []const u8) ![]const u8 {
    const out = try normalizeOutput(raw);
    if (cwd.access(io, out, .{})) |_| return error.PathAlreadyExists else |err| if (err != error.FileNotFound) return err;
    return out;
}

fn createStage(a: Allocator, io: Io, out: []const u8) ![]u8 {
    var nonce: u64 = undefined;
    io.random(std.mem.asBytes(&nonce));
    const stage = try std.fmt.allocPrint(a, "{s}.tmp-{x}", .{ out, nonce });
    try cwd.createDir(io, stage, .default_dir);
    return stage;
}

fn prepare(a: Allocator, io: Io, base: []const u8, overlay: []const u8, output: []const u8) !void {
    if (@import("builtin").cpu.arch.endian() != .little) return error.UnsupportedEndian;
    const out = try checkOutputAbsent(io, output);
    const cfg = try config.Config.loadFromDir(a, io, base);
    const profile = try std.fs.path.join(a, &.{ overlay, "config.json" });
    try checkProfile(a, try cwd.readFileAlloc(io, profile, a, .limited(1 << 20)));
    var full = try st.File.open(a, io, try std.fs.path.join(a, &.{ overlay, trunk }));
    defer full.close(io);
    var override = try st.File.open(a, io, try std.fs.path.join(a, &.{ overlay, head }));
    defer override.close(io);
    const ix = try std.fs.path.join(a, &.{ base, index_name });
    const data = try cwd.readFileAlloc(io, ix, a, .limited(st.index.max_bytes));
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, data, .{});
    const map = try st.index.plainWeightMap(root);
    var p = Plan{ .a = a, .map = map, .full = &full, .override = &override };
    var links: std.StringHashMapUnmanaged([]const u8) = .empty;
    for (map.values()) |v| {
        const shard = v.string;
        if (links.contains(shard)) continue;
        if (!std.mem.startsWith(u8, shard, "consolidated-") or !std.mem.endsWith(u8, shard, ".safetensors"))
            return error.BadBaseShard;
        const path = try cwd.realPathFileAlloc(io, try std.fs.path.join(a, &.{ base, shard }), a);
        try links.put(a, shard, path);
        var meta = try st.Metadata.read(std.heap.page_allocator, io, path);
        defer meta.deinit();
        for (meta.names.keys(), meta.names.values()) |name, e| {
            const key = map.getIndex(name) orelse return error.BadIndex;
            if (!std.mem.eql(u8, map.values()[key].string, shard)) return error.BadIndex;
            try p.base.put(a, map.keys()[key], e);
        }
    }
    if (map.count() != p.base.count()) return error.BadIndex;
    try p.build(&cfg);
    for ([_][]const u8{ "params.json", "tekken.json" }) |name| {
        const path = try std.fs.path.join(a, &.{ base, name });
        try links.put(a, name, try cwd.realPathFileAlloc(io, path, a));
    }
    const stage = try createStage(a, io, out);
    errdefer cwd.deleteTree(io, stage) catch {};
    {
        var d = try cwd.openDir(io, stage, .{});
        defer d.close(io);
        var it = links.iterator();
        while (it.next()) |link| try d.symLink(io, link.value_ptr.*, link.key_ptr.*, .{});
        try p.write(io, d);
        try d.writeFile(io, .{ .sub_path = index_name, .data = try std.json.Stringify.valueAlloc(a, root, .{}) });
    }
    try cwd.renamePreserve(stage, cwd, out, io);
    std.debug.print("Prepared {d} BF16 projections ({d} bytes), linked base MXFP4 experts.\n", .{ p.header.count(), p.size });
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 4) {
        std.debug.print("usage: tf-nemochonk-h2 BASE_DIR OVERLAY_DIR NEW_MODEL_DIR\n", .{});
        return error.BadArguments;
    }
    try prepare(a, init.io, args[1], args[2], args[3]);
}

fn fixture(dir: Io.Dir, name: []const u8, header: []const u8, data: []const u8) !void {
    const io = std.testing.io;
    const f = try dir.createFile(io, name, .{});
    defer f.close(io);
    var len: [8]u8 = undefined;
    const padded = std.mem.alignForward(usize, header.len, 8);
    std.mem.writeInt(u64, &len, padded, .little);
    try f.writeStreamingAll(io, &len);
    try f.writeStreamingAll(io, header);
    try f.writeStreamingAll(io, "        "[0 .. padded - header.len]);
    try f.writeStreamingAll(io, data);
}

fn checkIndex(comptime backend: enum { cuda, vulkan, metal }) !void {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data =
        \\{"n_layers":1,"hybrid_layer_pattern":"M","gdp":{}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = index_name, .data =
        \\{"weight_map":{"output.weight":"dense.safetensors","expert":"base.safetensors"}}
    });
    try fixture(tmp.dir, "dense.safetensors",
        \\{"output.weight":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]}}
    , "AB");
    try fixture(tmp.dir, "base.safetensors",
        \\{"output.weight":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]},
        \\"expert":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}
    , "CDXY");
    if (backend == .cuda) {
        var s = try @import("cuda/shards.zig").Shards.open(a, io, path);
        defer s.deinit();
        const loc = try s.get("output.weight", .bf16, &.{ 1, 1 });
        var bytes: [2]u8 = undefined;
        try s.readRangeSingle(loc.shard, loc.offset, &bytes);
        try std.testing.expectEqualStrings("AB", &bytes);
        const exp = try s.get("expert", .u8, &.{2});
        try s.readRangeSingle(exp.shard, exp.offset, &bytes);
        try std.testing.expectEqualStrings("XY", &bytes);
    } else if (backend == .vulkan) {
        var s = try @import("vulkan_nc").ShardMeta.open(a, path);
        defer s.deinit();
        try std.testing.expectEqual(0, (try s.find("output.weight", 2)).shard_idx);
        try std.testing.expectEqual(1, (try s.find("expert", 2)).shard_idx);
    } else {
        const metal = @import("metal");
        const pool = metal.objc.Pool.push();
        defer pool.pop();
        const device = metal.Device.init() catch return error.SkipZigTest;
        defer device.deinit();
        for ([_]bool{ false, true }) |staged| {
            var s = try @import("shards.zig").Shards.open(a, io, device, path, staged);
            defer s.deinit();
            const t = try s.source().get("output.weight", .bf16, &.{ 1, 1 });
            try std.testing.expectEqualStrings("AB", t.ref.buf.contents()[t.ref.off..][0..2]);
            const exp = try s.source().get("expert", .u8, &.{2});
            try std.testing.expectEqualStrings("XY", exp.ref.buf.contents()[exp.ref.off..][0..2]);
        }
    }
}

test "NemoChonk H2 Metal maps and stages indexed weights" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    try checkIndex(.metal);
}

test "NemoChonk H2 CUDA selects indexed overlay over shadowed base" {
    try checkIndex(.cuda);
}

test "NemoChonk H2 Vulkan selects indexed overlay over shadowed base" {
    try checkIndex(.vulkan);
}

test "NemoChonk H2 validates the manifest and refuses a standalone pack" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const meta =
        \\{"format":"tandemllm-exl3-overlay","profile":"nemochonk-exl3-h2-mxfp4",
        \\"base_model":"mistralai/NemoChonk-Nano-95B-A7B-Preview",
        \\"files":{"exl3_trunk":"exl3_h2_full.safetensors","lm_head":"lm_head_5b.safetensors"}}
    ;
    try checkProfile(arena.allocator(), meta);
    const wrong = try std.mem.replaceOwned(u8, arena.allocator(), meta, "h2-mxfp4", "hybrid-3.14");
    try std.testing.expectError(error.WrongH2Profile, checkProfile(arena.allocator(), wrong));
}

fn headFixture(tmp: Io.Dir, file: []const u8, bits: usize, code: u32) !void {
    var buf: [512]u8 = undefined;
    const desc = try std.fmt.bufPrint(&buf,
        \\{{"output.mul1":{{"dtype":"I32","shape":[],"data_offsets":[0,4]}},
        \\"output.suh":{{"dtype":"F16","shape":[128],"data_offsets":[4,260]}},
        \\"output.svh":{{"dtype":"F16","shape":[128],"data_offsets":[260,516]}},
        \\"output.trellis":{{"dtype":"I16","shape":[8,8,{d}],"data_offsets":[516,{d}]}}}}
    , .{ 16 * bits, 516 + 2048 * bits });
    var bytes: [516 + 2048 * 6]u8 = @splat(0);
    std.mem.writeInt(u32, bytes[0..4], code, .little);
    for (0..256) |i| std.mem.writeInt(u16, bytes[4 + 2 * i ..][0..2], 0x3c00, .little);
    try fixture(tmp, file, desc, bytes[0 .. 516 + 2048 * bits]);
}

test "NemoChonk H2 writes the separate five-bit head and rejects wrong widths and codebooks" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(io, ".", a);
    try headFixture(tmp.dir, trunk, 6, exl3_format.Mul1Mul);
    try headFixture(tmp.dir, head, 5, exl3_format.Mul1Mul);
    try headFixture(tmp.dir, "bad", 5, 0);
    var full = try st.File.open(a, io, try std.fs.path.join(a, &.{ path, trunk }));
    defer full.close(io);
    var override = try st.File.open(a, io, try std.fs.path.join(a, &.{ path, head }));
    defer override.close(io);
    var bad = try st.File.open(a, io, try std.fs.path.join(a, &.{ path, "bad" }));
    defer bad.close(io);
    try std.testing.expectError(error.BadH2Codebook, Matrix.read(&bad, "output", 128, 128, 5));
    try std.testing.expectError(error.BadH2Shape, Matrix.read(&full, "output", 128, 128, 5));
    var p = Plan{ .a = a, .map = .empty, .full = &full, .override = &override };
    try p.map.put(a, "output.weight", .{ .string = "base.safetensors" });
    try p.base.put(a, "output.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 128, 128, 1, 1, 1 }, .begin = 0, .end = 32768 });
    try p.add("output", 6);
    try std.testing.expectEqual(10, p.matrices.items[0].width.halves);
    try std.testing.expectEqualStrings(dense_name, p.map.get("output.weight").?.string);
    try p.write(io, tmp.dir);
    var result = try st.File.open(a, io, try std.fs.path.join(a, &.{ path, dense_name }));
    defer result.close(io);
    const t = result.get("output.weight") orelse return error.MissingHead;
    try std.testing.expect(t.is(.bf16, &.{ 128, 128 }));
    try std.testing.expectEqual(bf.bits(128 * @as(f32, @floatCast(exl3_format.codebookValue(.mul1, 0)))), std.mem.readInt(u16, t.bytes[0..2], .little));
    try std.testing.expectError(error.MissingMxfp4Expert, p.checkExperts(0));
}

test "NemoChonk H2 trims trailing separators before access, staging and rename" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    try std.testing.expectEqualStrings("nano-h2", try normalizeOutput("nano-h2/"));
    try std.testing.expectEqualStrings("dir/nano-h2", try normalizeOutput("dir/nano-h2///"));
    try std.testing.expectEqualStrings("dir\\nano-h2", try normalizeOutput("dir\\nano-h2\\\\"));
    try std.testing.expectError(error.BadOutput, normalizeOutput(""));
    try std.testing.expectError(error.BadOutput, normalizeOutput("/"));
    try std.testing.expectError(error.BadOutput, normalizeOutput("///"));
    try std.testing.expectError(error.BadOutput, normalizeOutput("\\"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const raw = try std.fmt.allocPrint(a, "{s}/nano-h2/", .{base});
    defer a.free(raw);
    const out = try checkOutputAbsent(io, raw);
    const stage = try createStage(a, io, out);
    defer a.free(stage);
    errdefer cwd.deleteTree(io, stage) catch {};
    try cwd.renamePreserve(stage, cwd, out, io);
    try cwd.access(io, out, .{});
    try std.testing.expectError(error.PathAlreadyExists, checkOutputAbsent(io, raw));
}
