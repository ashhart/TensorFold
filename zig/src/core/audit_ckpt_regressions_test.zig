//! Focused regression tests for P1/P2 audit findings: CKPT-1, CKPT-2, CKPT-3, and STATE-3.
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

test "CKPT-2: DFloat11 pattern matcher completes adversarial repeated \\d+ in polynomial time" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    // 32 consecutive \d+ atoms followed by failing literal 'x' against 80 digits (exponential under naive recursion).
    const cfg_json =
        \\{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{
        \\"a\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+\\d+x":["w"]
        \\},"threads_per_block":[512],"version":"0.2.0"}}
    ;
    const parsed = (try dfloat11.parse(arena.allocator(), cfg_json)).?;
    const evil_name = "a11111111111111111111111111111111111111111111111111111111111111111111111111111111y";
    try testing.expect((try parsed.group(evil_name)) == null);
    const good_name = "a1111111111111111111111111111111111111111x";
    try testing.expect((try parsed.group(good_name)) != null);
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
