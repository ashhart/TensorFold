//! Flash Next CUDA affine-4 group-32 scale-index packing (TF_FLASHNEXT_SCALE_INDEX, core.scale_pairs).
const std = @import("std");
const cuda = @import("cuda");
const pairs = @import("core").scale_pairs;

pub const pack_idx_symbol: [:0]const u8 = "tf_experts_pack_idx32";
pub const block_bytes_idx: usize = 144 * 4;

fn cint(v: usize) c_int {
    return @intCast(v);
}

pub const Face = struct { w: []const u8, s: []const u8, b: []const u8, n: usize, k: usize };
pub const Packed = struct { weights: cuda.DeviceBuffer, table: cuda.DeviceBuffer };

/// Resolve the indexed pack kernel when `allow` is true and TF_FLASHNEXT_SCALE_INDEX is on (default true).
pub fn resolve(rows_mod: cuda.Module, allow: bool) !?cuda.Function {
    if (!allow) return null;
    if (!(try @import("sys").environment.read(bool, "TF_FLASHNEXT_SCALE_INDEX", true))) return null;
    return try rows_mod.function(pack_idx_symbol);
}

fn indexFace(gpa: std.mem.Allocator, f: Face, table: *[pairs.most]u32, seen: *[pairs.slots]u32, n: *usize) ![]u16 {
    const groups = f.s.len / 2;
    const out = try gpa.alloc(u16, groups);
    errdefer gpa.free(out);
    const sp: [*]align(1) const u16 = @ptrCast(f.s.ptr);
    const bp: [*]align(1) const u16 = @ptrCast(f.b.ptr);
    try pairs.indexInto(sp[0..groups], bp[0..groups], out, table, seen, n);
    return out;
}

fn packInto(driver: *cuda.Driver, stream: *cuda.Stream, pack_fn: cuda.Function, words: []const u8, idx: []const u16, out_ptr: u64, e: usize, n: usize, k: usize, m: usize, mi: usize) !void {
    const kg = k / 32;
    const nb = n / 32;
    var w_b = try cuda.DeviceBuffer.fromHost(driver, words);
    defer w_b.free();
    var i_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(idx));
    defer i_b.free();
    var a: cuda.Args = .{};
    a.add(w_b.ptr);
    a.add(i_b.ptr);
    a.add(out_ptr);
    a.add(cint(n));
    a.add(cint(k / 8));
    a.add(cint(kg));
    a.add(cint(nb));
    a.add(cint(m));
    a.add(cint(mi));
    try cuda.launch.launch(pack_fn, .{ .grid = .{ .x = @intCast(kg), .y = @intCast(nb), .z = @intCast(e) }, .block = .{ .x = 144 } }, stream.*, &a);
    try stream.synchronize();
}

/// Pack routed + shared gate and up interleaved with one shared u16 pair table; null if pairs exceed 65,536.
pub fn packUp(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, pack_fn: cuda.Function, experts_n: usize, r_gate: Face, s_gate: Face, r_up: Face, s_up: Face) !?Packed {
    const table = try gpa.create([pairs.most]u32);
    defer gpa.destroy(table);
    const seen = try gpa.create([pairs.slots]u32);
    defer gpa.destroy(seen);
    @memset(seen, 0);
    var count: usize = 0;
    const rg_i = indexFace(gpa, r_gate, table, seen, &count) catch |err| return fallback(err);
    defer gpa.free(rg_i);
    const sg_i = indexFace(gpa, s_gate, table, seen, &count) catch |err| return fallback(err);
    defer gpa.free(sg_i);
    const ru_i = indexFace(gpa, r_up, table, seen, &count) catch |err| return fallback(err);
    defer gpa.free(ru_i);
    const su_i = indexFace(gpa, s_up, table, seen, &count) catch |err| return fallback(err);
    defer gpa.free(su_i);
    const n = r_gate.n;
    const k = r_gate.k;
    const per_e = (n / 32) * (k / 32) * 2 * block_bytes_idx;
    var out = try cuda.DeviceBuffer.alloc(driver, (experts_n + 1) * per_e);
    errdefer out.free();
    try packInto(driver, stream, pack_fn, r_gate.w, rg_i, out.ptr, experts_n, n, k, 2, 0);
    try packInto(driver, stream, pack_fn, s_gate.w, sg_i, out.ptr + experts_n * per_e, 1, n, k, 2, 0);
    try packInto(driver, stream, pack_fn, r_up.w, ru_i, out.ptr, experts_n, n, k, 2, 1);
    try packInto(driver, stream, pack_fn, s_up.w, su_i, out.ptr + experts_n * per_e, 1, n, k, 2, 1);
    const tbl = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(table[0..count]));
    return .{ .weights = out, .table = tbl };
}

/// Pack routed + shared down with one shared u16 pair table; null if pairs exceed 65,536.
pub fn packDown(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, pack_fn: cuda.Function, experts_n: usize, r_down: Face, s_down: Face) !?Packed {
    const table = try gpa.create([pairs.most]u32);
    defer gpa.destroy(table);
    const seen = try gpa.create([pairs.slots]u32);
    defer gpa.destroy(seen);
    @memset(seen, 0);
    var count: usize = 0;
    const rd_i = indexFace(gpa, r_down, table, seen, &count) catch |err| return fallback(err);
    defer gpa.free(rd_i);
    const sd_i = indexFace(gpa, s_down, table, seen, &count) catch |err| return fallback(err);
    defer gpa.free(sd_i);
    const n = r_down.n;
    const k = r_down.k;
    const per_e = (n / 32) * (k / 32) * block_bytes_idx;
    var out = try cuda.DeviceBuffer.alloc(driver, (experts_n + 1) * per_e);
    errdefer out.free();
    try packInto(driver, stream, pack_fn, r_down.w, rd_i, out.ptr, experts_n, n, k, 1, 0);
    try packInto(driver, stream, pack_fn, s_down.w, sd_i, out.ptr + experts_n * per_e, 1, n, k, 1, 0);
    const tbl = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(table[0..count]));
    return .{ .weights = out, .table = tbl };
}

fn fallback(err: anyerror) !?Packed {
    if (err != error.TooManyPairs) return err;
    std.log.warn("TF_FLASHNEXT_SCALE_INDEX: a tensor has more than {d} scale and bias pairs; falling back to unindexed", .{pairs.most});
    return null;
}
