//! A round's rows on the host, and the last steps of the model's init, which own host memory.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const wts = @import("cuda_weights.zig");
const x3 = @import("cuda_exl3.zig");

/// A round's rows on the host: positions and slots (int32 for the kernels, usize for the plan), the call table.
pub const Host = struct {
    pos: []i32,
    slot: []i32,
    at: []usize,
    ctab: []i32,

    /// Rows for rounds of up to `rows` rows, each with `per_slot` page ids; a failed allocation leaves nothing held.
    pub fn init(gpa: std.mem.Allocator, rows: usize, per_slot: usize) !Host {
        const pos = try gpa.alloc(i32, rows);
        errdefer gpa.free(pos);
        const slot = try gpa.alloc(i32, rows);
        errdefer gpa.free(slot);
        const at = try gpa.alloc(usize, rows);
        errdefer gpa.free(at);
        return .{ .pos = pos, .slot = slot, .at = at, .ctab = try gpa.alloc(i32, rows * per_slot) };
    }

    /// Frees the four buffers; call it once, on the one Host that init returned.
    pub fn deinit(h: Host, gpa: std.mem.Allocator) void {
        gpa.free(h.ctab);
        gpa.free(h.at);
        gpa.free(h.slot);
        gpa.free(h.pos);
    }
};

/// The host rows, then main's EXL3 kernels for a pack: init's last fallible steps. A failed open frees the rows.
pub fn hostAndDense(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, w: *const wts.Weights, rows: usize, per_slot: usize) !struct { host: Host, dense: ?*cuda.exl3.Dense } {
    const h = try Host.init(gpa, rows, per_slot);
    errdefer h.deinit(gpa);
    return .{ .host = h, .dense = if (w.config.exl3) try x3.open(gpa, d, s, w.head, w.layers) else null };
}

const testing = std.testing;

test "ricursive cuda host rows: a failed EXL3 open or any failed allocation leaves nothing held" {
    if (cuda.kernels.available) return error.SkipZigTest; // the open must fail before it reaches the driver
    var c = try cfg.parse(testing.allocator, @embedFile("fixtures/config.json"));
    c.exl3 = true;
    const none: x3.X3 = .{ .trellis = 0, .suh = 0, .svh = 0, .k = 0, .n = 0, .halves = 0, .codebook = .mul1, .stride_k = 0, .stride_nb = 0 };
    const w: wts.Weights = .{ .gpa = testing.allocator, .config = c, .head = .{ .exl3 = none } };
    const Case = struct {
        fn run(gpa: std.mem.Allocator, weights: *const wts.Weights) !void {
            const d: cuda.Driver = undefined; // never read: exl3.Linear.load returns BuiltWithoutKernels before it
            const out = hostAndDense(gpa, &d, undefined, weights, 8, 3) catch |e| switch (e) {
                error.BuiltWithoutKernels => return, // the EXL3 open failed after the four host buffers
                else => return e,
            };
            out.host.deinit(gpa);
            return error.TestUnexpectedResult;
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Case.run, .{&w});
}

test "ricursive cuda host rows: a bf16 or NVFP4 model holds its rows and no EXL3 kernels" {
    var c = try cfg.parse(testing.allocator, @embedFile("fixtures/config.json"));
    c.exl3 = false;
    const w: wts.Weights = .{ .gpa = testing.allocator, .config = c };
    const d: cuda.Driver = undefined; // never read: a model without EXL3 opens no kernels
    const out = try hostAndDense(testing.allocator, &d, undefined, &w, 8, 3);
    defer out.host.deinit(testing.allocator);
    try testing.expect(out.dense == null);
    try testing.expectEqual(@as(usize, 8 * 3), out.host.ctab.len);
    try testing.expectEqual(@as(usize, 8), out.host.at.len);
}

test {
    _ = @import("cuda_arena.zig");
}
