//! Native host Metal 4 EXL3 admission refusal tests, split from native_host_test.zig for the 600-line lean cap.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const Api = @import("core").api;
const L = @import("core").lanes;
const support = @import("engine_test.zig");
const fixture = @import("lanes_adapter_test.zig");

test "Qwen4 Metal 4 kernels: native host refuses 512-expert EXL3 before drafter or weight load" {
    const admission = @import("native_admission.zig");
    const MetalGpu = support.RecordingGpu(.metal);
    const PM = struct {
        const Self = @This();
        pub const Engine = @import("engine.zig").Engine(MetalGpu);
        pub const Drawer = fixture.D;
        a: std.mem.Allocator,
        storage: support.B = .{},
        var active: bool = false;
        var has_tu: bool = false;
        var opens: usize = 0;
        var closed: usize = 0;
        var rooms: usize = 0;
        pub fn isMetal4(_: *const Self) bool {
            return active;
        }
        pub fn hasTensorUnits(_: *const Self) bool {
            return has_tu;
        }
        pub fn open(mem: std.mem.Allocator, _: std.Io, _: Api.Open) !*Self {
            opens += 1;
            const p = try mem.create(Self);
            p.* = .{ .a = mem };
            return p;
        }
        pub fn room(_: *Self, _: std.mem.Allocator, _: std.Io) !u64 {
            rooms += 1;
            return 256 << 20;
        }
        const Loader = struct {
            pub fn load(_: @This(), _: std.mem.Allocator, b: *support.B, _: *const @import("config.zig").Config, _: *@import("config.zig").Problem) !MetalGpu {
                return .{ .b = b };
            }
        };
        pub fn loader(_: *Self) Loader {
            return .{};
        }
        pub fn drawer(_: *Self, _: std.mem.Allocator, _: usize, rows: usize, _: usize) !Drawer {
            return .{ .rows = rows };
        }
        pub fn healthy(_: *const Self) bool {
            return true;
        }
        pub fn close(p: *Self) !void {
            try p.storage.drain();
            closed += 1;
            p.a.destroy(p);
        }
    };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("fixtures/native-dense.json"), .{});
    var o = doc.object;
    try o.put(mem, "model_type", .{ .string = "qwen4_moe" });
    _ = o.swapRemove("intermediate_size");
    for ([_][]const u8{ "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size" }, [_]i64{ 512, 10, 640, 640 }) |k, v| try o.put(mem, k, .{ .integer = v });
    var q: std.json.ObjectMap = .empty;
    try q.put(mem, "quant_method", .{ .string = "exl3" });
    try q.put(mem, "codebook", .{ .string = "mul1" });
    try o.put(mem, "quantization_config", .{ .object = q });
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = try std.json.Stringify.valueAlloc(mem, std.json.Value{ .object = o }, .{}) });
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const H = @import("native_host.zig").Host(PM, Api, L);
    var p: @import("config.zig").Problem = .{};
    // Metal 3 / non-tensor-unit device fails right after P.open, before room/load.
    PM.active = false;
    PM.has_tu = false;
    PM.opens = 0;
    PM.closed = 0;
    PM.rooms = 0;
    const req: Api.Open = .{ .dir = path, .model_type = "qwen4_moe", .context = 32, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
    try t.expectError(error.UnsupportedQwen4, H.open(a, t.io, req, &p));
    try t.expectEqualStrings(admission.metal4_moe_refusal, p.name());
    try t.expectEqual(@as(usize, 1), PM.opens);
    try t.expectEqual(@as(usize, 1), PM.closed);
    try t.expectEqual(@as(usize, 0), PM.rooms);
    // Tensor-unit device admits 512-expert EXL3 without extra env flags and proceeds into Engine.open.
    PM.has_tu = true;
    try t.expectError(error.NoSafetensors, H.open(a, t.io, req, &p));
    try t.expectEqual(@as(usize, 1), PM.rooms);
}
