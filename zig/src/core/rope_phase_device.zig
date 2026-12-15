//! Resident host-built phase words have one owner and are released after that owner's GPU drain.
const std = @import("std");
pub fn Tables(comptime phase: type) type {
    return struct {
        pub fn CudaTable(comptime C: type) type {
            return struct {
                buffer: ?C.DeviceBuffer = null,
                word_count: usize = 0,
                pub fn init(a: std.mem.Allocator, d: anytype, positions: usize, dim: usize, theta: f64, enabled: bool) !@This() {
                    if (!enabled) return .{};
                    const words = try phase.table(a, positions, dim, theta);
                    defer a.free(words);
                    return .{ .buffer = try C.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words)), .word_count = words.len };
                }
                pub fn initFrequencies(a: std.mem.Allocator, d: anytype, positions: usize, frequencies: []const f32, scale: f32, enabled: bool) !@This() {
                    if (!enabled) return .{};
                    const words = try phase.tableFrequencies(a, positions, frequencies, scale);
                    defer a.free(words);
                    return .{ .buffer = try C.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words)), .word_count = words.len };
                }
                pub fn initTagged(a: std.mem.Allocator, d: anytype, positions: usize, dim: usize, theta: f64, enabled: bool) !@This() {
                    if (!enabled) return .{};
                    const table = try phase.table(a, positions, dim, theta);
                    defer a.free(table);
                    const words = try a.alloc(f32, dim / 2 + table.len);
                    defer a.free(words);
                    @memset(words[0 .. dim / 2], 0);
                    words[0] = @bitCast(@as(u32, 0xffc0de01));
                    @memcpy(words[dim / 2 ..], table);
                    return .{ .buffer = try C.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words)), .word_count = words.len };
                }
                pub fn initTaggedFrequencies(a: std.mem.Allocator, d: anytype, positions: usize, frequencies: []const f32, enabled: bool) !@This() {
                    if (!enabled) return .{};
                    const words = try phase.tagged(a, positions, frequencies);
                    defer a.free(words);
                    return .{ .buffer = try C.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words)), .word_count = words.len };
                }
                pub fn ptr(t: @This()) u64 {
                    return if (t.buffer) |b| b.ptr else 0;
                }
                pub fn bytes(t: @This()) usize {
                    return t.word_count * @sizeOf(f32);
                }
                pub fn deinit(t: *@This()) void {
                    if (t.buffer) |*b| b.free();
                    t.* = .{};
                }
            };
        }
        pub fn MetalTable(comptime M: type) type {
            return struct {
                buffer: ?M.Buffer = null,
                word_count: usize = 0,
                pub fn init(a: std.mem.Allocator, device: anytype, positions: usize, dim: usize, theta: f64, enabled: bool) !@This() {
                    if (!enabled) return .{};
                    const words = try phase.table(a, positions, dim, theta);
                    defer a.free(words);
                    const buffer = try device.buffer(words.len * @sizeOf(f32), M.ResourceOptions.shared);
                    @memcpy(buffer.contents()[0 .. words.len * @sizeOf(f32)], std.mem.sliceAsBytes(words));
                    return .{ .buffer = buffer, .word_count = words.len };
                }
                pub fn initFrequencies(a: std.mem.Allocator, d: anytype, positions: usize, frequencies: []const f32, enabled: bool) !@This() {
                    if (!enabled) return .{};
                    const words = try phase.tableFrequencies(a, positions, frequencies, 1);
                    defer a.free(words);
                    const buffer = try d.buffer(words.len * 4, M.ResourceOptions.shared);
                    @memcpy(buffer.contents()[0 .. words.len * 4], std.mem.sliceAsBytes(words));
                    return .{ .buffer = buffer, .word_count = words.len };
                }
                pub fn bind(t: @This(), encoder: anytype, fallback: M.Buffer) void {
                    encoder.setBuffer(t.buffer orelse fallback, 0, 29);
                    encoder.setValue(@as(u32, @intFromBool(t.buffer != null)), 30);
                }
                pub fn bytes(t: @This()) usize {
                    return t.word_count * @sizeOf(f32);
                }
                pub fn deinit(t: *@This()) void {
                    if (t.buffer) |b| b.deinit();
                    t.* = .{};
                }
            };
        }
    };
}
