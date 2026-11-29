//! Production generic CUDA and GLM CUDA stores, with allocation calls recorded on the host.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const glm = @import("glm");
const data = @import("tfq3_scope_data.zig");

const Fake = struct {
    pub var allocations: usize = 0;
    var live: [64]bool = @splat(false);
    fn alloc(p: *u64, _: usize) callconv(.c) c_int {
        allocations += 1;
        live[allocations] = true;
        p.* = allocations * 256;
        return 0;
    }
    fn free(p: u64) callconv(.c) c_int {
        std.debug.assert(live[p / 256]);
        live[p / 256] = false;
        return 0;
    }
    fn copy(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) c_int {
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    pub fn driver() cuda.Driver {
        allocations = 0;
        live = @splat(false);
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyHtoD_v2 = copy;
        d.api.cuStreamSynchronize = sync;
        return d;
    }
};

test "TFQ3 scope: unmarked Qwen 17408x5120 loads through generic CUDA unchanged" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);
    const tables = data.table(false);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
    const name = "model.layers.0.mlp.gate_proj";
    const bytes = try data.shard(t.allocator, 17408, 5120, name);
    defer t.allocator.free(bytes);
    const file = "qwen27_tfq3-00001-of-00004.tffpw";
    try tmp.dir.writeFile(t.io, .{ .sub_path = file, .data = bytes });
    var d = Fake.driver();
    var store = try cuda.tfq3.TfpnStore.loadFile(t.allocator, t.io, &d, dir, file);
    defer store.deinit();
    const weight = store.find(name).?;
    try t.expectEqual(@as(u32, 17408), weight.n);
    try t.expectEqual(@as(u32, 5120), weight.k);
    try t.expectEqual(@as(u32, 0), weight.sr_split);
    try t.expect(Fake.allocations > 0);
}

test "TFQ3 scope: GLM unmarked 16512 is refused before the first CUDA allocation" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);
    const tables = data.table(false);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
    const bytes = try data.shard(t.allocator, 16512, 128, "lm_head");
    defer t.allocator.free(bytes);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = bytes });
    var d = Fake.driver();
    if (glm.tfq3.Store.open(t.allocator, t.io, &d, dir)) |store| {
        store.deinit(t.allocator);
        return error.AmbiguousGlmRecordWasUploaded;
    } else |err| try t.expectEqual(error.AmbiguousTfq3RowSigns, err);
    try t.expectEqual(@as(usize, 0), Fake.allocations);
}

test "TFQ3 scope: GLM marked 8320 and unmarked 8192 load with existing absolute signs" {
    for ([_]u32{ 8192, 8320 }) |rows| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer t.allocator.free(dir);
        const tables = data.table(rows > 8192);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
        const bytes = try data.shard(t.allocator, rows, 128, "lm_head");
        defer t.allocator.free(bytes);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = bytes });
        var d = Fake.driver();
        const store = try glm.tfq3.Store.open(t.allocator, t.io, &d, dir);
        defer store.deinit(t.allocator);
        const weight = store.nonmoe.?.find("lm_head").?;
        try t.expectEqual(rows, weight.n);
        try t.expectEqual(@as(u32, 0), weight.sr_split);
        try t.expect(Fake.allocations > 0);
    }
}

test "TFQ3 scope: generic TFPW keeps tall TFQ3 and hybrid experts unmarked" {
    const f = cuda.tfq3_format;
    for ([_]u32{ 8320, 16512 }) |rows| {
        for ([_]u32{ 2, 225, 3, 4, 5 }) |bits| {
            const words = f.tensorWords(rows, 128, bits);
            const bytes = try t.allocator.alloc(u8, 32768 + @as(usize, @intCast(words)) * 4);
            defer t.allocator.free(bytes);
            @memset(bytes, 0);
            var h = std.mem.zeroes(f.TfpwHeader);
            h.magic = f.magic_tfpw;
            h.version = 3;
            h.num_experts = 1;
            h.num_tensors = 3;
            h.hidden_size = rows;
            h.moe_inter = 128;
            h.stream_words = words;
            h.scale_halfs = f.tensorScales(rows, 128);
            h.off_meta = 144;
            h.off_scales = 16384;
            h.off_weights = 32768;
            @memcpy(bytes[0..144], std.mem.asBytes(&h));
            std.mem.writeInt(u32, bytes[144..148], bits, .little);
            _ = try f.validateTfpw(bytes, 1, rows, 128, 0);
        }
    }
}

test "TFQ3 scope: GLM preflight ignores other TFPN files and TFPW experts" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);
    const tables = data.table(false);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
    const bytes = try data.shard(t.allocator, 16512, 128, "other_family");
    defer t.allocator.free(bytes);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "other.tffpw", .data = bytes });
    var layer: [208]u8 = @splat(0);
    const f = cuda.tfq3_format;
    std.mem.writeInt(u32, layer[0..4], f.magic_tfpw, .little);
    std.mem.writeInt(u32, layer[4..8], 3, .little);
    std.mem.writeInt(u32, layer[12..16], 1, .little);
    std.mem.writeInt(u32, layer[20..24], 16512, .little);
    std.mem.writeInt(u32, layer[24..28], 128, .little);
    std.mem.writeInt(u64, layer[56..64], 144, .little);
    std.mem.writeInt(u32, layer[144..148], 4, .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_00.tffpw", .data = &layer });
    var d = Fake.driver();
    const store = try glm.tfq3.Store.open(t.allocator, t.io, &d, dir);
    defer store.deinit(t.allocator);
    try t.expect(store.nonmoe == null);
    try t.expectEqual(@as(usize, 1), Fake.allocations);
}

test "TFQ3 scope: GLM unmarked 16384 and 8320 load; marked 16512 loads" {
    for ([_]struct { rows: u32, marked: bool }{
        .{ .rows = 16384, .marked = false },
        .{ .rows = 16512, .marked = true },
        .{ .rows = 8320, .marked = false },
    }) |case| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer t.allocator.free(dir);
        const tables = data.table(case.marked);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
        const bytes = try data.shard(t.allocator, case.rows, 128, "lm_head");
        defer t.allocator.free(bytes);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = bytes });
        var d = Fake.driver();
        const store = try glm.tfq3.Store.open(t.allocator, t.io, &d, dir);
        defer store.deinit(t.allocator);
        const weight = store.nonmoe.?.find("lm_head").?;
        try t.expectEqual(case.rows, weight.n);
        try t.expectEqual(@as(u32, 0), weight.sr_split);
        try t.expect(Fake.allocations > 0);
    }
}
