//! Regression tests for checkpoint audit findings (CKPT-1 to CKPT-3, config.json nesting); each fails without its fix.
const std = @import("std");
const testing = std.testing;
const ckpt_id = @import("checkpoint_identity.zig");
const dfloat11 = @import("dfloat11_config.zig");
const torch_pth = @import("torch_pth.zig");

fn writeMinimalSafetensors(dir: std.Io.Dir, io: std.Io, sub_path: []const u8, payload: []const u8) !void {
    const hdr = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ payload.len, payload.len },
    );
    defer testing.allocator.free(hdr);
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.len, .little);
    try buf.appendSlice(testing.allocator, &len_le);
    try buf.appendSlice(testing.allocator, hdr);
    try buf.appendSlice(testing.allocator, payload);
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = buf.items });
}

test "CKPT-1: checkpoint_identity enumerates unindexed numbered model-*.safetensors shards" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(testing.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer testing.allocator.free(dir);

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"llama\"}" });
    try writeMinimalSafetensors(tmp.dir, io, "model-00001-of-00002.safetensors", "AAAA");
    try writeMinimalSafetensors(tmp.dir, io, "model-00002-of-00002.safetensors", "BBBB");

    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const names = try ckpt_id.shardNames(arena.allocator(), io, dir);
    try testing.expectEqual(@as(usize, 2), names.len);
    try testing.expectEqualStrings("model-00001-of-00002.safetensors", names[0]);
    try testing.expectEqualStrings("model-00002-of-00002.safetensors", names[1]);

    const id1 = try ckpt_id.identity(testing.allocator, io, dir);
    // Changing only the second numbered shard must change the checkpoint identity!
    try writeMinimalSafetensors(tmp.dir, io, "model-00002-of-00002.safetensors", "BBBBCCCC");
    const id2 = try ckpt_id.identity(testing.allocator, io, dir);
    try testing.expect(!std.mem.eql(u8, &id1, &id2));
}

test "CKPT-1: a model.safetensors beside other model*.safetensors files stays the one file, as before" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(testing.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer testing.allocator.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"llama\"}" });
    try writeMinimalSafetensors(tmp.dir, io, "model.safetensors", "AAAA");
    try writeMinimalSafetensors(tmp.dir, io, "model.fp16.safetensors", "BBBB");
    try writeMinimalSafetensors(tmp.dir, io, "model-00001-of-00001.safetensors", "CCCC");
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const names = try ckpt_id.shardNames(arena.allocator(), io, dir);
    try testing.expectEqual(@as(usize, 1), names.len);
    try testing.expectEqualStrings("model.safetensors", names[0]);
}

test "CKPT-1: without model.safetensors or an index, only the numbered shards are read, not other model*.safetensors" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(testing.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer testing.allocator.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"llama\"}" });
    for ([_][]const u8{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.fp16.safetensors", "model-x-of-2.safetensors" }) |n|
        try writeMinimalSafetensors(tmp.dir, io, n, "AAAA");
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const names = try ckpt_id.shardNames(arena.allocator(), io, dir);
    try testing.expectEqual(@as(usize, 2), names.len);
    try testing.expectEqualStrings("model-00002-of-00002.safetensors", names[1]);
}

/// A config.json whose extra key holds `depth` arrays, each inside the last, beside one shard.
fn writeNestedConfig(dir: std.Io.Dir, io: std.Io, depth: usize) !void {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(testing.allocator);
    try text.appendSlice(testing.allocator, "{\"model_type\":\"llama\",\"nested\":");
    try text.appendNTimes(testing.allocator, '[', depth);
    try text.appendNTimes(testing.allocator, ']', depth);
    try text.append(testing.allocator, '}');
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = text.items });
    try writeMinimalSafetensors(dir, io, "model.safetensors", "AAAA");
}

fn refusesNestedConfig(dir: []const u8) !void {
    try testing.expectError(error.BadConfig, ckpt_id.identity(testing.allocator, testing.io, dir));
}

test "checkpoint_identity refuses a config.json nested past 64 levels instead of walking it off the stack" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(testing.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer testing.allocator.free(dir);
    try writeNestedConfig(tmp.dir, io, 200_000);
    // in a child: a walk without a depth bound overruns the stack there, and only this test fails
    try testing.expectEqual(@import("sys").isolate.Outcome.passed, try @import("sys").isolate.run(refusesNestedConfig, .{dir}));
    try writeNestedConfig(tmp.dir, io, 65);
    try refusesNestedConfig(dir);
    try writeNestedConfig(tmp.dir, io, 64);
    _ = try ckpt_id.identity(testing.allocator, io, dir);
}

const Dfloat11 = dfloat11.Config;

const Match = struct {
    cfg: *const Dfloat11,
    name: []const u8,
    found: bool = false,
    done: std.atomic.Value(bool) = .init(false),

    fn run(m: *Match) void {
        m.found = (m.cfg.group(m.name) catch null) != null;
        m.done.store(true, .release);
    }
};

/// `name` against `cfg` on its own thread; null when it is still matching after two seconds (exponential time).
fn matchWithin(cfg: *const Dfloat11, name: []const u8, m: *Match) !?bool {
    m.* = .{ .cfg = cfg, .name = name };
    const t = try std.Thread.spawn(.{}, Match.run, .{m});
    for (0..2000) |_| {
        if (m.done.load(.acquire)) {
            t.join();
            return m.found;
        }
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    t.detach(); // the slow match keeps running; its config and name are never freed
    return null;
}

test "CKPT-2: DFloat11 matching takes polynomial time on 24 \\d+ atoms against 80 digits" {
    // page memory, never freed on failure: a match still running after the deadline keeps reading it
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    const cfg_json =
        \\{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{
        \\"a\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+x":["w"]
        \\},"threads_per_block":[512],"version":"0.2.0"}}
    ;
    const parsed = try arena.allocator().create(Dfloat11);
    parsed.* = (try dfloat11.parse(arena.allocator(), cfg_json)).?;
    const m = try arena.allocator().create(Match);
    const evil = "a11111111111111111111111111111111111111111111111111111111111111111111111111111111y";
    const found = try matchWithin(parsed, evil, m) orelse return error.MatcherTooSlow;
    try testing.expect(!found);
    try testing.expect((try parsed.group("a1111111111111111111111111111111111111111x")) != null);
    arena.deinit();
}

test "CKPT-2: a name of any length matches; a pattern past 2048 bytes is refused by name, not silently unmatched" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = (try dfloat11.parse(a,
        \\{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{"x\\d+y":["w"]},"threads_per_block":[512],"version":"0.2.0"}}
    )).?;
    const long = try a.alloc(u8, 3000);
    @memset(long, '7');
    long[0] = 'x';
    long[long.len - 1] = 'y';
    try testing.expect((try cfg.group(long)) != null);
    const big = try a.alloc(u8, 2049); // one byte past the longest pattern a config may hold
    @memset(big, 'a');
    const text = try std.fmt.allocPrint(a, "{{\"dfloat11_config\":{{\"bytes_per_thread\":8,\"pattern_dict\":{{\"{s}\":[\"w\"]}},\"threads_per_block\":[512],\"version\":\"0.2.0\"}}}}", .{big});
    try testing.expectError(error.UnsupportedDfloat11Pattern, dfloat11.parse(a, text));
}

test "CKPT-3: PyTorch pickle VM enforces container/opcode budget on repeated EMPTY_DICT bomb" {
    const a = testing.allocator;
    // Build a tiny hostile pickle: PROTO 2 + 70,000 EMPTY_DICT ('}') + STOP ('.').
    var pkl: std.ArrayList(u8) = .empty;
    defer pkl.deinit(a);
    try pkl.appendSlice(a, &.{ 0x80, 0x02 });
    try pkl.appendNTimes(a, '}', 70_000);
    try pkl.append(a, '.');

    // Wrap into a minimal stored ZIP archive containing `archive/data.pkl`.
    const entry_name = "archive/data.pkl";
    const crc = std.hash.Crc32.hash(pkl.items);
    var zip: std.ArrayList(u8) = .empty;
    defer zip.deinit(a);
    // Local file header
    try zip.appendSlice(a, "PK\x03\x04");
    try zip.appendSlice(a, &.{ 20, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    var tmp4: [4]u8 = undefined;
    var tmp2: [2]u8 = undefined;
    std.mem.writeInt(u32, &tmp4, crc, .little);
    try zip.appendSlice(a, &tmp4);
    std.mem.writeInt(u32, &tmp4, @intCast(pkl.items.len), .little);
    try zip.appendSlice(a, &tmp4);
    try zip.appendSlice(a, &tmp4);
    std.mem.writeInt(u16, &tmp2, entry_name.len, .little);
    try zip.appendSlice(a, &tmp2);
    try zip.appendSlice(a, &.{ 0, 0 });
    try zip.appendSlice(a, entry_name);
    try zip.appendSlice(a, pkl.items);
    const cd_offset: u32 = @intCast(zip.items.len);
    // Central directory header
    try zip.appendSlice(a, "PK\x01\x02");
    try zip.appendSlice(a, &.{ 20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    std.mem.writeInt(u32, &tmp4, crc, .little);
    try zip.appendSlice(a, &tmp4);
    std.mem.writeInt(u32, &tmp4, @intCast(pkl.items.len), .little);
    try zip.appendSlice(a, &tmp4);
    try zip.appendSlice(a, &tmp4);
    std.mem.writeInt(u16, &tmp2, entry_name.len, .little);
    try zip.appendSlice(a, &tmp2);
    try zip.appendSlice(a, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    try zip.appendSlice(a, entry_name);
    const cd_size: u32 = @intCast(zip.items.len - cd_offset);
    // End of central directory
    try zip.appendSlice(a, "PK\x05\x06");
    try zip.appendSlice(a, &.{ 0, 0, 0, 0, 1, 0, 1, 0 });
    std.mem.writeInt(u32, &tmp4, cd_size, .little);
    try zip.appendSlice(a, &tmp4);
    std.mem.writeInt(u32, &tmp4, cd_offset, .little);
    try zip.appendSlice(a, &tmp4);
    try zip.appendSlice(a, &.{ 0, 0 });

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bomb.pth", .data = zip.items });
    const path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "bomb.pth" });
    defer a.free(path);
    try testing.expectError(error.PickleBudgetExceeded, torch_pth.Archive.open(a, testing.io, path));
}
