const std = @import("std");
const looped = @import("looped_config.zig");
const dims = @import("looped_dims.zig");
const memory = @import("looped_memory.zig");
const t = std.testing;

// Qwen/Qwen3.8-27B config.json at 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 (Apache-2.0): the base the fixture fits.
const base_config = @embedFile("looped_base_config.json");
const sidecar =
    \\{"version":2,"loop_config":{"core_start":24,"core_end":40,"num_passes":4,"mode":"gated_workspace",
    \\ "mixer_rank":128,"entry_rank":128,"lora_rank":16,"lora_alpha":32.0,"lora_targets":"routing_and_out",
    \\ "coda_lora_rank":16,"coda_lora_layers":12,"per_pass_conditioning":true,"fp32_lora_eval":false,
    \\ "enable_dflash_bridges":false,"deep_supervision":true,"grad_checkpoint":true,"max_passes":8},
    \\ "step":200,"T_max":4}
;

const adapter: looped.Adapter = .{ .core_start = 24, .core_end = 40, .mixer_rank = 128, .entry_rank = 128, .lora_rank = 16, .lora_alpha = 32, .coda_lora_rank = 16, .coda_lora_layers = 12, .t_max = 4 };

fn dimsOf(text: []const u8) !dims.Dims {
    const p = try std.json.parseFromSlice(std.json.Value, t.allocator, text, .{});
    defer p.deinit();
    return dims.fromConfig(p.value);
}

var logged_len: usize = 0;
fn capture(msg: []const u8) void {
    logged_len = msg.len;
}

test "looped memory: the adapter's device bytes match the published checkpoint's shapes at 2, 3 and 4 loops" {
    // Summed from the real ckpt_200 header's tensor list (looped_adapter_tensors.txt), 256-byte aligned, per pass.
    const d = try dimsOf(base_config);
    try t.expectEqual(@as(usize, 167197696), try memory.weightBytes(adapter, d, 2));
    try t.expectEqual(@as(usize, 187853824), try memory.weightBytes(adapter, d, 3));
    try t.expectEqual(@as(usize, 208509952), try memory.weightBytes(adapter, d, 4));
}

test "looped memory: each extra pass adds the same gates and LoRA matrices" {
    const d = try dimsOf(base_config);
    const step = try memory.weightBytes(adapter, d, 3) - try memory.weightBytes(adapter, d, 2);
    try t.expectEqual(step, try memory.weightBytes(adapter, d, 4) - try memory.weightBytes(adapter, d, 3));
    try t.expect(step > 0);
    try t.expectError(error.BadLoopCount, memory.weightBytes(adapter, d, 0));
}

test "looped memory: the widths come from the base's config, not a constant" {
    const narrow = try std.mem.replaceOwned(u8, t.allocator, base_config, "\"hidden_size\": 5120", "\"hidden_size\": 4096");
    defer t.allocator.free(narrow);
    try t.expect(!std.mem.eql(u8, narrow, base_config));
    const d = try dimsOf(base_config);
    const n = try dimsOf(narrow);
    try t.expect(try memory.weightBytes(adapter, n, 2) < try memory.weightBytes(adapter, d, 2));
    try t.expect(try memory.workspaceBytes(adapter, n, 8) < try memory.workspaceBytes(adapter, d, 8));
}

test "looped memory: workspace grows by row" {
    const d = try dimsOf(base_config);
    // one row: two hidden-wide BF16 rows, a rank-128 FP32 row and a rank-16 BF16 row, each padded to 256 bytes
    try t.expectEqual(@as(usize, 2 * 10240 + 512 + 256), try memory.workspaceBytes(adapter, d, 1));
    try t.expect(try memory.workspaceBytes(adapter, d, 64) > 63 * try memory.workspaceBytes(adapter, d, 1) / 2);
}

test "looped memory: a width whose bytes overflow is refused, not trapped" {
    var d = try dimsOf(base_config);
    d.hidden = std.math.maxInt(usize) / 4;
    const sink = looped.report;
    looped.report = capture;
    defer looped.report = sink;
    logged_len = 0;
    try t.expectError(error.BadBaseConfig, memory.weightBytes(adapter, d, 2));
    try t.expectError(error.BadBaseConfig, memory.workspaceBytes(adapter, d, 8192));
    try t.expect(logged_len > 0);
}

test "looped memory: nothing is added without the adapter, without --loops, or with one loop" {
    try t.expectEqual(@as(u64, 0), try memory.extraBytes(t.allocator, t.io, "d", 4, null, 64));
    try t.expectEqual(@as(u64, 0), try memory.extraBytes(t.allocator, t.io, "d", null, "x.safetensors", 64));
    try t.expectEqual(@as(u64, 0), try memory.extraBytes(t.allocator, t.io, "d", 1, "x.safetensors", 64));
}

test "looped memory: the preflight reads the adapter's sidecar and the base's config.json from their files" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = base_config });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "ckpt_200.json", .data = sidecar });
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const path = try std.fmt.allocPrint(t.allocator, "{s}/ckpt_200.safetensors", .{dir});
    defer t.allocator.free(path);
    const d = try dimsOf(base_config);
    for ([_]u32{ 2, 3, 4 }) |n| {
        const want = try memory.weightBytes(adapter, d, n) + try memory.workspaceBytes(adapter, d, 64);
        try t.expectEqual(@as(u64, want), try memory.extraBytes(t.allocator, t.io, dir, n, path, 64));
    }
    try t.expectError(error.BadAdapterPath, memory.extraBytes(t.allocator, t.io, dir, 2, "ckpt_200.bin", 64));
    // a name whose stem ends in letters of ".safetensors" keeps them: its sidecar is "a_sets.json", not "a_.json"
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a_sets.json", .data = sidecar });
    const odd = try std.fmt.allocPrint(t.allocator, "{s}/a_sets.safetensors", .{dir});
    defer t.allocator.free(odd);
    try t.expectEqual(try memory.extraBytes(t.allocator, t.io, dir, 2, path, 64), try memory.extraBytes(t.allocator, t.io, dir, 2, odd, 64));
    try t.expectError(error.FileNotFound, memory.extraBytes(t.allocator, t.io, dir, 2, "missing/ckpt_200.safetensors", 64));
    const sink = looped.report;
    looped.report = capture;
    defer looped.report = sink;
    try t.expectError(error.BadLoopCount, memory.extraBytes(t.allocator, t.io, dir, 5, path, 64));
}

// Ranks of one, no coda layers, two passes; every base width and head count is one except hidden_size.
const tiny_sidecar =
    \\{"version":2,"loop_config":{"core_start":24,"core_end":40,"num_passes":2,"mode":"gated_workspace",
    \\ "mixer_rank":1,"entry_rank":1,"lora_rank":1,"lora_alpha":2.0,"lora_targets":"routing_and_out",
    \\ "coda_lora_rank":1,"coda_lora_layers":0,"per_pass_conditioning":true,"fp32_lora_eval":false,
    \\ "enable_dflash_bridges":false,"deep_supervision":true,"grad_checkpoint":true,"max_passes":2},
    \\ "step":1,"T_max":2}
;

fn tinyConfig(buf: []u8, hidden: u64) ![]const u8 {
    return std.fmt.bufPrint(buf,
        \\{{"text_config":{{"num_hidden_layers":64,"head_dim":1,"num_attention_heads":1,"num_key_value_heads":1,
        \\ "linear_num_key_heads":1,"linear_num_value_heads":1,"linear_key_head_dim":1,"linear_value_head_dim":1,
        \\ "hidden_size":{d},"intermediate_size":1}}}}
    , .{hidden});
}

fn tinyAdapter() !looped.Adapter {
    const p = try std.json.parseFromSlice(std.json.Value, t.allocator, tiny_sidecar, .{});
    defer p.deinit();
    return looped.parseAdapter(p.value);
}

/// extraBytes for the tiny sidecar over a base of `hidden`, at two loops and `rows` rows.
fn tinyExtra(hidden: u64, rows: usize) !u64 {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = try tinyConfig(&buf, hidden) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.json", .data = tiny_sidecar });
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var path_buf: [96]u8 = undefined;
    return memory.extraBytes(t.allocator, t.io, dir, 2, try std.fmt.bufPrint(&path_buf, "{s}/a.safetensors", .{dir}), rows);
}

test "looped memory: weights and workspace that each fit but whose sum does not are refused, not trapped" {
    if (@sizeOf(usize) != 8) return error.SkipZigTest;
    const hidden: u64 = 562949953421310; // 2^49 - 2: the workspace alone is 2^64 - 16384 bytes at 8192 rows
    var buf: [512]u8 = undefined;
    const d = try dimsOf(try tinyConfig(&buf, hidden));
    const a = try tinyAdapter();
    try t.expectEqual(@as(usize, std.math.maxInt(usize) - 16383), try memory.workspaceBytes(a, d, 8192));
    try t.expect(try memory.weightBytes(a, d, 2) > 16383);
    const sink = looped.report;
    looped.report = capture;
    defer looped.report = sink;
    logged_len = 0;
    try t.expectError(error.BadBaseConfig, tinyExtra(hidden, 8192));
    try t.expect(logged_len > 0);
}

test "looped memory: a sum that fits keeps its exact value" {
    var buf: [512]u8 = undefined;
    const d = try dimsOf(try tinyConfig(&buf, 4096));
    const a = try tinyAdapter();
    const want = try memory.weightBytes(a, d, 2) + try memory.workspaceBytes(a, d, 8192);
    try t.expectEqual(@as(u64, want), try tinyExtra(4096, 8192));
    // 2,236,416 weight bytes (16 core layers of 132,608 and 114,688 shared) plus 134,266,880 workspace bytes
    try t.expectEqual(@as(u64, 136503296), try tinyExtra(4096, 8192));
}

test "looped memory: the workspace holds the larger of the entry and mixer ranks, and of the LoRA and coda ranks" {
    const d = try dimsOf(base_config);
    var wide = adapter;
    wide.entry_rank = 2 * adapter.mixer_rank;
    wide.coda_lora_rank = 4 * adapter.lora_rank;
    // one row: two hidden-wide BF16 rows, a rank-256 FP32 row and a rank-64 BF16 row, each padded to 256 bytes
    try t.expectEqual(@as(usize, 2 * 10240 + 1024 + 256), try memory.workspaceBytes(wide, d, 1));
}
