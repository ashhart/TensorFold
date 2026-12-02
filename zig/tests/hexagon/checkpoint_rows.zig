//! Check real Gemma embedding rows against the serial and grouped scale kernels on the same device.
const std = @import("std");
const gguf = @import("core").gguf;
const embeddings = @import("gemma_embeddings");
// TF_SCALE_MAX_ELEMENTS in the scale provider ABI limits one FastRPC call.
const max_elements = 8 * 1024 * 1024;

pub fn tokenIds(a: std.mem.Allocator, tables: [2]embeddings.Table, args: []const [:0]const u8) ![]u32 {
    const width = @max(tables[0].tensor.shape[0], tables[1].tensor.shape[0]);
    if (args.len == 0 or args.len > max_elements / width) return error.InvalidTokenCount;
    const ids = try a.alloc(u32, args.len);
    errdefer a.free(ids);
    for (args, ids) |arg, *id| {
        id.* = try std.fmt.parseInt(u32, arg, 10);
        if (id.* >= tables[0].tensor.shape[1]) return error.TokenOutOfRange;
    }
    return ids;
}

fn digest(values: []const f32) [64]u8 {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    if (@import("builtin").cpu.arch.endian() == .little) {
        hash.update(std.mem.sliceAsBytes(values));
    } else {
        for (values) |value| {
            var word: [4]u8 = undefined;
            std.mem.writeInt(u32, &word, @bitCast(value), .little);
            hash.update(&word);
        }
    }
    return std.fmt.bytesToHex(hash.finalResult(), .lower);
}

const Receipt = struct { words: usize, input: [64]u8, scaled: [64]u8 };

fn checkTable(a: std.mem.Allocator, table: embeddings.Table, ids: []const u32, handle: u64, apply: anytype) !Receipt {
    const width: usize = @intCast(table.tensor.shape[0]);
    const count = try std.math.mul(usize, ids.len, width);
    const input = try a.alloc(f32, count);
    defer a.free(input);
    const serial = try a.alloc(f32, count);
    defer a.free(serial);
    const grouped = try a.alloc(f32, count);
    defer a.free(grouped);

    try table.read(ids, input);
    const scale = table.scale;
    const input_hash = digest(input);
    @memset(serial, std.math.nan(f32));
    @memset(grouped, std.math.nan(f32));
    inline for (.{ .serial, .grouped }, .{ serial, grouped }) |variant, output| {
        const status = apply(handle, input.ptr, output.ptr, @intCast(count), scale, variant, .none);
        if (status != 0) {
            std.debug.print("{s} {s} scale RPC returned 0x{x}\n", .{ table.tensor.name, @tagName(variant), @as(u32, @bitCast(status)) });
            return error.DeviceCallFailed;
        }
        if (!std.mem.eql(u8, &input_hash, &digest(input))) return error.EmbeddingInputChanged;
    }
    for (input, serial, grouped, 0..) |x, ref, fast, i| {
        const expected: f32 = @floatCast(@as(f64, x) * @as(f64, scale));
        const serial_bits: u32 = @bitCast(ref);
        if (serial_bits != @as(u32, @bitCast(expected)) or serial_bits != @as(u32, @bitCast(fast))) {
            std.debug.print("{s} scale mismatch at word {d}\n", .{ table.tensor.name, i });
            return error.EmbeddingScaleMismatch;
        }
    }
    return .{ .words = count, .input = input_hash, .scaled = digest(grouped) };
}

pub fn run(a: std.mem.Allocator, io: std.Io, tables: [2]embeddings.Table, ids: []const u32, handle: u64, apply: anytype) !u8 {
    var receipts: [2]Receipt = undefined;
    for (tables, &receipts) |table, *receipt| receipt.* = try checkTable(a, table, ids, handle, apply);
    var buffer: [512]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &buffer);
    for (tables, receipts) |table, r| {
        try out.interface.print("{s} words={d} input_sha256={s} scaled_sha256={s} serial_grouped=equal\n", .{ table.tensor.name, r.words, r.input, r.scaled });
    }
    try out.interface.flush();
    return 0;
}

test "selected Q6_K rows keep token order and identical wrong kernels fail the reference" {
    const Provider = struct {
        fn apply(corrupt: u64, input: [*]const f32, output: [*]f32, count: c_int, scale: f32, _: enum { serial, grouped }, _: enum { none }) c_int {
            const n: usize = @intCast(count);
            if (corrupt == 2) @constCast(input)[0] = 0;
            for (input[0..n], output[0..n]) |v, *out| out.* = v * scale;
            if (corrupt == 1) output[n - 1] = 0;
            return 0;
        }
    };
    const block = comptime gguf.TensorKind.q6_k.block();
    var bytes: [2 * block.bytes]u8 = undefined;
    for ([_]u8{ 0x11, 0x55 }, 0..) |low, i| {
        const b = bytes[i * block.bytes ..][0..block.bytes];
        @memset(b[0..128], low);
        @memset(b[128..192], 0xaa);
        @memset(b[192..208], 1);
        std.mem.writeInt(u16, b[208..210], 0x3c00, .little);
    }
    const tensor: gguf.Tensor = .{ .name = "test", .kind = .q6_k, .rank = 2, .shape = .{ 256, 2, 1, 1 }, .offset = 0, .len = bytes.len, .bytes = &bytes };
    const ids = [_]u32{ 1, 0, 1 };
    const table: embeddings.Table = .{ .tensor = tensor, .scale = 16 };
    const got = try checkTable(std.testing.allocator, table, &ids, 0, Provider.apply);
    var raw: [3 * 256]f32 = undefined;
    var scaled: [3 * 256]f32 = undefined;
    for ([_]f32{ 5, 1, 5 }, 0..) |value, i| {
        @memset(raw[i * 256 ..][0..256], value);
        @memset(scaled[i * 256 ..][0..256], value * 16);
    }
    try std.testing.expectEqual(raw.len, got.words);
    try std.testing.expectEqual(digest(&raw), got.input);
    try std.testing.expectEqual(digest(&scaled), got.scaled);
    try std.testing.expectError(error.EmbeddingScaleMismatch, checkTable(std.testing.allocator, table, &ids, 1, Provider.apply));
    try std.testing.expectError(error.EmbeddingInputChanged, checkTable(std.testing.allocator, table, &ids, 2, Provider.apply));
}
