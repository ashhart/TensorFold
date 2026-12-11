const std = @import("std");
const cfg = @import("config.zig");
const loader = @import("loader.zig");
const ref = @import("reference.zig");

test "Maxwell component contract does not assume a checkpoint schema" {
    const c = cfg.Components{
        .hidden = 2,
        .heads = 1,
        .head_dim = 2,
        .experts = 4,
        .topk = 2,
        .expert_width = 3,
        .streams = 2,
        .block_tokens = 2,
        .selection = .{ .topk = 4, .block = 2 },
    };
    try c.validate();
    var broken = c;
    broken.topk = 5;
    try std.testing.expectError(error.BadMaxwellComponents, broken.validate());
    broken = c;
    broken.selection.block = 4;
    try std.testing.expectError(error.BadMaxwellComponents, broken.validate());
    const router = try loader.shape(c, .router);
    try std.testing.expectEqualSlices(usize, &.{ 4, 2 }, router.slice());
}

test {
    _ = loader;
    _ = ref;
}

test "Maxwell bindings load checkpoint bytes without inferring or requantizing tensor names" {
    const core = @import("core");
    const fixture = core.checkpoint_fixture;
    const c = cfg.Components{
        .hidden = 2,
        .heads = 1,
        .head_dim = 2,
        .experts = 4,
        .topk = 2,
        .expert_width = 3,
        .streams = 2,
        .block_tokens = 2,
        .selection = .{ .topk = 4, .block = 2 },
    };
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dims: [loader.role_count]loader.Shape = undefined;
    var data: [loader.role_count][256]u8 = @splat(@splat(0));
    var entries: [loader.role_count]fixture.Entry = undefined;
    var bindings: [loader.role_count]loader.Binding = undefined;
    for (std.enums.values(loader.Role), 0..) |role, i| {
        dims[i] = try loader.shape(c, role);
        var elements: usize = 1;
        for (dims[i].slice()) |dim| elements *= dim;
        const bf16 = loader.dtype(role) == .bf16;
        data[i][0] = @intCast(i);
        entries[i] = .{
            .name = @tagName(role),
            .dtype = if (bf16) "BF16" else "F32",
            .shape = dims[i].slice(),
            .bytes = data[i][0 .. elements * @as(usize, if (bf16) 2 else 4)],
        };
        bindings[i] = .{ .role = role, .name = @tagName(role) };
    }
    try fixture.write(a, io, tmp.dir, "model.safetensors", &entries);
    const path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(path);
    var ck = try core.Checkpoint.openModel(a, io, path);
    defer ck.close();
    var loaded: [loader.role_count]core.checkpoint_host.Tensor = undefined;
    try loader.read(&ck, c, &bindings, &loaded);
    for (loaded, 0..) |t, i| try std.testing.expectEqual(data[i][0], t.bytes[0]);
    try std.testing.expectError(error.IncompleteMaxwellBindings, loader.read(&ck, c, bindings[1..], &loaded));
    bindings[1].name = bindings[0].name;
    try std.testing.expectError(error.DuplicateMaxwellBinding, loader.read(&ck, c, &bindings, &loaded));
}
