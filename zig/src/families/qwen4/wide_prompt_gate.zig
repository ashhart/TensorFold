//! One prompt in 16-row and 128-row passes on the real engine: logits, GDN state and KV must match byte for byte.
const std = @import("std");
const cfg = @import("config.zig");
const fixture = @import("tfp6_fixture.zig");
const same = @import("device_fixture.zig").same;
const window = @import("native_admission.zig").serving_window;
const wide_rows = 128;
const context = 512;
const prompt_len = 2 * wide_rows + 37;
const decode_steps = 4;
const seed = 0x7853;
/// The production projection library's parts, for a gate root outside this family's module.
pub const projection_body = @embedFile("../../../kernels/metal/core/weight_only.h");
pub const projectionText = @import("metal_projection_text.zig").wrapper;
extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;

pub const Switches = struct { split: bool = false, blocks: bool = false };
/// Where a run starts its wide passes: a fresh prompt, and a resumed one whose passes sit off the 16-row grid.
const starts = [_]usize{ 0, 5 };
/// Planted faults: one prompt token, other expert weights, and a tile kernel that drops each sum's first group.
const Fault = enum { none, token, experts, tile };

/// `dropGroup` swaps the engine's TF_WO_SPLIT tile kernel for the contract's planted one.
pub fn Gate(comptime G: type, comptime read: anytype, comptime dropGroup: fn (*G) anyerror!void) type {
    const E = @import("engine.zig").Engine(G);
    const B = G.Storage;
    const Snapshot = @import("snapshot.zig").Snapshot(B);
    return struct {
        const Self = @This();
        /// Every checked seam's persistent state and last-row logits, in order.
        const Trace = struct {
            state: std.ArrayList([]const u8) = .empty,
            logits: std.ArrayList([]const u16) = .empty,
        };
        a: std.mem.Allocator,
        mem: std.mem.Allocator,
        e: *E,

        fn pass(s: *Self, slot: *E.Slot, tokens: []const u32, prefill: bool) !void {
            var p: cfg.Problem = .{};
            const items = [_]E.Segment{.{ .state = &slot.state, .tokens = tokens }};
            if (prefill) try s.e.forwardRowsPrefill(&items, .last, true, false, E.NoDraw{}, &p) else try s.e.forward(&items, E.NoDraw{}, &p);
            if (prefill and tokens.len > 1 and !slot.state.last_only_run) return error.Qwen4WidePromptKeptEveryState;
            try s.e.keep(slot, tokens.len);
            try s.e.backend.drain();
        }
        fn seam(s: *Self, slot: *E.Slot, out: *Trace) !void {
            var saved = try Snapshot.open(s.a, &slot.state, @splat(0x78), std.math.maxInt(u64));
            defer saved.close() catch {};
            try saved.capture(&slot.state, @splat(0x78));
            try s.e.backend.drain();
            const state = try s.mem.alloc(u8, saved.payload_bytes);
            try read(s.e.backend, saved.buffer, state);
            const logits = try s.mem.alloc(u16, s.e.c.vocab);
            try read(s.e.backend, slot.last, std.mem.sliceAsBytes(logits));
            var distinct = false;
            for (logits) |v| {
                if (v & 0x7f80 == 0x7f80) return error.Qwen4WidePromptNonfinite;
                distinct = distinct or v != logits[0];
            }
            if (!distinct) return error.Qwen4WidePromptVacuous;
            try out.state.append(s.mem, state);
            try out.logits.append(s.mem, logits);
        }
        /// Reads `ids` from `start` in passes of `rows`, checking each 128-row seam, then decodes a few single rows.
        fn prompt(s: *Self, ids: []const u32, start: usize, rows: usize, out: *Trace) !void {
            const slot = try s.e.lease();
            if (start > 0) try s.pass(slot, ids[0..start], true);
            var at = start;
            while (at < prompt_len) {
                const stop = @min(at + wide_rows, prompt_len);
                while (at < stop) {
                    const n = @min(rows, stop - at);
                    try s.pass(slot, ids[at..][0..n], true);
                    at += n;
                }
                try s.seam(slot, out);
            }
            for (0..decode_steps) |i| {
                try s.pass(slot, ids[prompt_len + i ..][0..1], false);
                try s.seam(slot, out);
            }
            try s.e.release(slot);
        }
        fn trace(a: std.mem.Allocator, mem: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, loader: anytype, rows: usize, switches: Switches, fault: Fault, ids: []const u32) !Trace {
            if (comptime @import("builtin").os.tag == .windows) return error.Unsupported;
            for ([_]struct { [*:0]const u8, bool }{ .{ "TF_WO_SPLIT", switches.split }, .{ "TF_QWEN4_EXPERT_BLOCKS", switches.blocks } }) |v|
                if (setenv(v[0], if (v[1]) "1" else "0", 1) != 0) return error.Qwen4WidePromptEnvironment;
            var p: cfg.Problem = .{};
            const e = E.open(a, io, dir, b, .{ .capacity = context, .window = window, .prefill_window = if (rows == window) 0 else rows, .streams = 1, .budget = std.math.maxInt(u64) }, &p, loader) catch |err| {
                std.debug.print("FAIL qwen4 wide prompt open: {s}: {t}\n", .{ p.name(), err });
                return err;
            };
            defer e.close() catch {};
            if (@import("prompt_rows.zig").rows(e) != rows) return error.Qwen4WidePromptWindow;
            const experts = if (e.gpu.tfp6) |*v| v else return error.Qwen4WidePromptExperts;
            if ((e.gpu.projection.?.scalar.split != null) != switches.split or (experts.blocks != null) != switches.blocks) return error.Qwen4WidePromptSwitch;
            if (fault == .tile) try dropGroup(&e.gpu);
            var s: Self = .{ .a = a, .mem = mem, .e = e };
            var out: Trace = .{};
            for (starts) |start| try s.prompt(ids, start, rows, &out);
            return out;
        }
        fn equal(want: Trace, got: Trace) !void {
            if (want.state.items.len != got.state.items.len or want.state.items.len == 0) return error.Qwen4WidePromptSeams;
            for (want.state.items, got.state.items, want.logits.items, got.logits.items) |ws, gs, wl, gl| {
                try same(u8, "wide prompt state bytes", ws, gs);
                try same(u16, "wide prompt last logits", wl, gl);
            }
        }
        pub fn run(a: std.mem.Allocator, io: std.Io, b: *B, loader: anytype) !void {
            var arena: std.heap.ArenaAllocator = .init(a);
            defer arena.deinit();
            const mem = arena.allocator();
            var ids: [prompt_len + decode_steps]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * i * 7 + i * 3 + 5) % 32);
            const pack = try Pack.open(mem, io, "", seed);
            defer pack.close();
            const want = try trace(a, mem, io, pack.path, b, loader, window, .{}, .none, &ids);
            var bytes: usize = 0;
            for (want.state.items) |v| bytes += v.len;
            for ([_]usize{ window, wide_rows }) |rows| for ([_]bool{ false, true }) |split| for ([_]bool{ false, true }) |blocks| {
                const switches: Switches = .{ .split = split, .blocks = blocks };
                equal(want, try trace(a, mem, io, pack.path, b, loader, rows, switches, .none, &ids)) catch |err| {
                    std.debug.print("FAIL qwen4 wide prompt rows={d} split={} blocks={}: {t}\n", .{ rows, split, blocks, err });
                    return err;
                };
                std.debug.print("PASS qwen4 wide prompt rows={d} split={} blocks={}: {d} seams, {d} state bytes\n", .{ rows, split, blocks, want.state.items.len, bytes });
            };
            const say = @import("device_fixture.zig").say;
            @import("device_fixture.zig").say = .nothing;
            defer @import("device_fixture.zig").say = say;
            for ([_]Fault{ .token, .experts, .tile }) |fault| {
                var bad = ids;
                if (fault == .token) bad[wide_rows + 60] ^= 1;
                const other = try Pack.open(mem, io, "-control", if (fault == .experts) seed + 100 else seed);
                defer other.close();
                const got = try trace(a, mem, io, other.path, b, loader, wide_rows, .{ .split = true, .blocks = true }, fault, &bad);
                if (equal(want, got)) |_| return error.Qwen4WidePromptControlPassed else |err| if (err != error.Qwen4DeviceExactness) return err;
                std.debug.print("RED  qwen4 wide prompt control: {t}\n", .{fault});
            }
        }
    };
}

const Pack = struct {
    path: []const u8,
    io: std.Io,
    fn open(a: std.mem.Allocator, io: std.Io, tag: []const u8, experts: u64) !Pack {
        const path = try std.fmt.allocPrint(a, ".qwen4-wide-prompt-{d}{s}", .{ std.Io.Clock.real.now(io).toNanoseconds(), tag });
        try std.Io.Dir.cwd().createDir(io, path, .default_dir);
        errdefer std.Io.Dir.cwd().deleteTree(io, path) catch {};
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        defer dir.close(io);
        try fixture.write(dir, io, a, context, experts);
        return .{ .path = path, .io = io };
    }
    fn close(p: Pack) void {
        std.Io.Dir.cwd().deleteTree(p.io, p.path) catch {};
    }
};
