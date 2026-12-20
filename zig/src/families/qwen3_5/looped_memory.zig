//! What a looped run adds to a Qwen's memory: the adapter's device weights and the workspace the extra passes keep.
const std = @import("std");
const looped = @import("looped_config.zig");
const adapter_dims = @import("looped_adapter.zig");
const Dims = adapter_dims.Dims;

fn tooBig() error{BadBaseConfig} {
    looped.say("the adapter's device bytes overflow for this base config.json", .{});
    return error.BadBaseConfig;
}

/// A running byte total whose every product and sum is checked.
const Total = struct {
    n: usize = 0,
    fn add(s: *Total, bytes: usize) error{BadBaseConfig}!void {
        s.n = std.math.add(usize, s.n, bytes) catch return tooBig();
    }
    fn times(s: *Total, count: usize, bytes: usize) error{BadBaseConfig}!void {
        try s.add(std.math.mul(usize, count, bytes) catch return tooBig());
    }
};

/// One device tensor: its element count times its element size, padded to the arena's 256-byte grain.
fn tensor(factors: []const usize) error{BadBaseConfig}!usize {
    var n: usize = 1;
    for (factors) |f| n = std.math.mul(usize, n, f) catch return tooBig();
    n = std.math.add(usize, n, 255) catch return tooBig();
    return n & ~@as(usize, 255);
}

/// Arena bytes of the adapter's device weights at `passes` loops: shared tensors once, gates and LoRA b once a pass.
pub fn weightBytes(a: looped.Adapter, d: Dims, passes: usize) error{ BadBaseConfig, BadLoopCount }!usize {
    if (passes < 1) return error.BadLoopCount;
    const extra = passes - 1;
    const h = d.hidden;
    var t: Total = .{};
    try t.add(try tensor(&.{ a.entry_rank, 2, h, 4 }));
    try t.add(try tensor(&.{ h, a.entry_rank, 4 }));
    try t.times(2 + 2 * extra, try tensor(&.{ h, 4 }));
    var buf: [6]adapter_dims.Proj = undefined;
    for (0..a.coreLen()) |i| {
        try t.times(2, try tensor(&.{ a.mixer_rank, h, 4 }));
        try t.times(1 + 2 * extra, try tensor(&.{ h, 4 }));
        for (adapter_dims.projections(d, (a.core_start + i) % 4 != 3, &buf)) |p| {
            try t.add(try tensor(&.{ p.in, a.lora_rank, 2 }));
            try t.times(extra, try tensor(&.{ a.lora_rank, p.out, 2 }));
        }
    }
    for (0..a.coda_lora_layers) |j| for (adapter_dims.projections(d, (a.core_end + j) % 4 != 3, &buf)) |p| {
        try t.add(try tensor(&.{ p.in, a.coda_lora_rank, 2 }));
        try t.add(try tensor(&.{ a.coda_lora_rank, p.out, 2 }));
    };
    return t.n;
}

/// Scratch bytes for `rows` rows: the anchor, the last pass's output, the entry and mixer bottleneck and a LoRA's.
pub fn workspaceBytes(a: looped.Adapter, d: Dims, rows: usize) error{BadBaseConfig}!usize {
    var t: Total = .{};
    try t.times(2, try tensor(&.{ rows, d.hidden, 2 }));
    try t.add(try tensor(&.{ rows, @max(a.mixer_rank, a.entry_rank), 4 }));
    try t.add(try tensor(&.{ rows, @max(a.lora_rank, a.coda_lora_rank), 2 }));
    return t.n;
}

/// The adapter's settings from the JSON beside `path` (`ckpt_200.safetensors` is read with `ckpt_200.json`).
pub fn readAdapter(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !looped.Adapter {
    const suffix = ".safetensors";
    if (!std.mem.endsWith(u8, path, suffix)) return error.BadAdapterPath;
    const stem = path[0 .. path.len - suffix.len];
    const json_path = try std.fmt.allocPrint(gpa, "{s}.json", .{stem});
    defer gpa.free(json_path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, json_path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    const doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer doc.deinit();
    return looped.parseAdapter(doc.value);
}

/// The base layer widths from `dir`'s config.json.
pub fn readDims(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Dims {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    const doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer doc.deinit();
    return @import("looped_dims.zig").fromConfig(doc.value);
}

/// What `--loop-adapter` adds to the preflight's weight bytes: nothing unless it runs with `--loops` 2 or more.
pub fn extraBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, loops: ?u32, path: ?[]const u8, rows: usize) !u64 {
    const p = path orelse return 0;
    const n = loops orelse return 0;
    if (n < 2) return 0;
    const a = try readAdapter(gpa, io, p);
    const d = try readDims(gpa, io, dir);
    var t: Total = .{};
    try t.add(try weightBytes(a, d, try looped.passes(a, n)));
    try t.add(try workspaceBytes(a, d, rows));
    return t.n;
}

/// The family hook `native/cuda_family_memory.zig` calls with the open request: the adapter's bytes, 0 without it.
pub fn familyBytes(gpa: std.mem.Allocator, io: std.Io, o: anytype) !u64 {
    return extraBytes(gpa, io, o.dir, o.loops, o.loop_adapter, @import("cuda_round.zig").max_rows);
}
