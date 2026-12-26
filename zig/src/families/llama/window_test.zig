//! Nanbeige-derived configs that declare sliding windows: refused by name unless the window never hides a key.
const std = @import("std");
const cfg = @import("config.zig");
const looped = @import("looped.zig");
const nb = @import("../../core/nanbeige43.zig");
const pq = @import("../../core/quant/pack_quantized.zig");
const t = std.testing;

const served = @embedFile("fixtures/config.json");
const drafter = @embedFile("fixtures/drafter_config.json");
const two_pass = @embedFile("../nanbeige43/config_fixture.json");
const two_pass_int4 = @embedFile("../../core/fixtures/nanbeige43_3b_int4/config.json");

/// `base` with `fields` spliced in after its opening brace.
fn with(base: []const u8, fields: []const u8) ![]u8 {
    try t.expectEqual(@as(u8, '{'), base[0]);
    return std.mem.concat(t.allocator, u8, &.{ "{", fields, ",", base[1..] });
}

/// `"layer_types": [...]` for `layers` layers: every `period`-th one full, the rest `kind`.
fn types(layers: usize, period: usize, kind: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(t.allocator);
    try out.appendSlice(t.allocator, "\"layer_types\": [");
    for (0..layers) |i| {
        if (i > 0) try out.appendSlice(t.allocator, ", ");
        try out.appendSlice(t.allocator, if ((i + 1) % period == 0) "\"full_attention\"" else kind);
    }
    try out.append(t.allocator, ']');
    return out.toOwnedSlice(t.allocator);
}

/// `base` with a window and layer_types spliced in.
fn windowed(base: []const u8, window: []const u8, layers: usize, period: usize) ![]u8 {
    const list = try types(layers, period, "\"sliding_attention\"");
    defer t.allocator.free(list);
    const fields = try std.fmt.allocPrint(t.allocator, "\"sliding_window\": {s}, {s}", .{ window, list });
    defer t.allocator.free(fields);
    return with(base, fields);
}

const Reader = enum { parse, tfq5 };

fn read(r: Reader, bytes: []const u8) cfg.Error!cfg.Config {
    return switch (r) {
        .parse => cfg.parse(t.allocator, bytes),
        .tfq5 => cfg.parseTfq5(t.allocator, bytes),
    };
}

test "llama window: a Nanbeige-derived hybrid window is refused by name; one that hides no key changes nothing" {
    const Base = struct { json: []const u8, layers: usize, context: []const u8, last: []const u8 };
    const bases = [_]Base{
        .{ .json = served, .layers = 52, .context = "524288", .last = "524287" },
        .{ .json = drafter, .layers = 32, .context = "262144", .last = "262143" },
    };
    for (bases) |base| for ([_]Reader{ .parse, .tfq5 }) |r| {
        const plain = try read(r, base.json);
        const Case = struct { window: []const u8, period: usize, err: ?cfg.Error = null };
        const cases = [_]Case{
            .{ .window = "4096", .period = 4, .err = error.UnsupportedLlamaSlidingWindow },
            .{ .window = "4096", .period = 1 },
            .{ .window = "null", .period = 1 },
            .{ .window = base.last, .period = 4, .err = error.UnsupportedLlamaSlidingWindow },
            .{ .window = base.context, .period = 4 },
            .{ .window = "null", .period = 4, .err = error.UnsupportedLlamaSlidingWindow },
            .{ .window = "0", .period = 4, .err = error.BadLlamaConfig },
        };
        for (cases) |c| {
            const bytes = try windowed(base.json, c.window, base.layers, c.period);
            defer t.allocator.free(bytes);
            if (c.err) |e| try t.expectError(e, read(r, bytes)) else try t.expectEqual(plain, try read(r, bytes));
        }
    };
}

test "llama window: a llama-typed window with no layer_types slides every layer and is refused unless switched off" {
    const Case = struct { fields: []const u8, err: ?cfg.Error };
    const cases = [_]Case{
        .{ .fields = "\"sliding_window\": 4096", .err = error.UnsupportedLlamaSlidingWindow },
        .{ .fields = "\"sliding_window\": 4096, \"max_window_layers\": 26", .err = error.UnsupportedLlamaSlidingWindow },
        .{ .fields = "\"sliding_window\": 4096, \"use_sliding_window\": false", .err = null },
        .{ .fields = "\"sliding_window\": 524288", .err = null },
        .{ .fields = "\"layer_types\": [\"full_attention\"]", .err = error.BadLlamaConfig },
        .{ .fields = "\"sliding_window\": \"4096\"", .err = error.BadLlamaConfig },
    };
    for (cases) |c| {
        const bytes = try with(served, c.fields);
        defer t.allocator.free(bytes);
        for ([_]Reader{ .parse, .tfq5 }) |r| {
            if (c.err) |e| try t.expectError(e, read(r, bytes)) else try t.expectEqual(try read(r, served), try read(r, bytes));
        }
    }
    const list = try types(52, 4, "\"chunked_attention\"");
    defer t.allocator.free(list);
    const fields = try std.fmt.allocPrint(t.allocator, "\"sliding_window\": 4096, {s}", .{list});
    defer t.allocator.free(fields);
    const chunked = try with(served, fields);
    defer t.allocator.free(chunked);
    try t.expectError(error.UnsupportedLlamaSlidingWindow, cfg.parse(t.allocator, chunked));
}

test "nanbeige window: the two-pass contract refuses a window that hides keys, on every reader, by name" {
    const plain = try looped.parse(t.allocator, two_pass);
    var why: pq.Why = .{};
    const Case = struct { window: []const u8, period: usize, refused: bool };
    const cases = [_]Case{
        .{ .window = "4096", .period = 2, .refused = true },
        .{ .window = "524287", .period = 22, .refused = true },
        .{ .window = "524288", .period = 2, .refused = false },
        .{ .window = "4096", .period = 1, .refused = false },
        .{ .window = "null", .period = 2, .refused = true },
    };
    for (cases) |c| {
        const bf16 = try windowed(two_pass, c.window, nb.physical_layers, c.period);
        defer t.allocator.free(bf16);
        const int4 = try windowed(two_pass_int4, c.window, nb.physical_layers, c.period);
        defer t.allocator.free(int4);
        if (c.refused) {
            try t.expectError(error.NanbeigeSlidingWindow, nb.admit(t.allocator, bf16));
            try t.expectError(error.NanbeigeSlidingWindow, looped.parse(t.allocator, bf16));
            try t.expectError(error.NanbeigeSlidingWindow, nb.admitStorage(t.allocator, int4, &why));
        } else {
            try nb.admit(t.allocator, bf16);
            try t.expectEqual(plain, try looped.parse(t.allocator, bf16));
            var storage = try nb.admitStorage(t.allocator, int4, &why);
            storage.deinit();
        }
    }
    const short = try with(two_pass, "\"sliding_window\": 4096, \"layer_types\": [\"sliding_attention\"]");
    defer t.allocator.free(short);
    try t.expectError(error.NanbeigeSlidingWindow, nb.admit(t.allocator, short));
}
