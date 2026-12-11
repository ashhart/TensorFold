//! Flash Next Metal sources adapted to Qwen4-35B-A3B geometry and 8b/g64 widths.
const std = @import("std");
const tf = @import("tensorfold");
const ks = @import("kernel_sources");
const Allocator = std.mem.Allocator;

pub const shape = tf.flashnext_shape.qwen4_35b;
const sa = tf.flashnext_shape_sources;
const variants = tf.flashnext_replay.variants;

const bits8 = [_]variants.Const{ .{ .name = "BITS", .value = 8 }, .{ .name = "GS", .value = 64 } };
const experts8 = [_]variants.Const{ .{ .name = "WB", .value = 8 }, .{ .name = "WG", .value = 64 }, .{ .name = "SWB", .value = 8 }, .{ .name = "SWG", .value = 64 } };
const gateup_file = "qa_expert_gateup_fd30a642315017a8.metal";

/// The functions of the glue, DeltaNet, prompt-chunk and prompt-attention libraries that records name directly.
pub const library_functions = [_][]const u8{
    "fz_gdn",       "fz_kv_write", "fz_bcast_add",   "pf_hc_normed",   "pf_hc_act",  "pf_hc_mix",   "pf_router",
    "pf_route",     "pf_offsets",  "pf_gather_rows", "pf_scatter_y",   "pf_gdn_pre", "pf_gdn_scan", "pf_gdn_scan4",
    "pf_gdn_scan8", "pf_gdn_post", "tf_sattn_nax",   "tf_attn256_nax",
};

fn isHash(s: []const u8) bool {
    if (s.len != 16) return false;
    for (s) |c| if (!std.ascii.isDigit(c) and !(c >= 'a' and c <= 'f')) return false;
    return true;
}

/// Extracts `<role>_<16 hex>` file stem from `custom_kernel_<role>_<hex>_<types>`.
pub fn stem(fun: []const u8) ![]const u8 {
    const prefix = "custom_kernel_";
    if (!std.mem.startsWith(u8, fun, prefix)) return error.UnknownLaunch;
    const rest = fun[prefix.len..];
    var from: usize = 0;
    while (std.mem.indexOfScalarPos(u8, rest, from, '_')) |at| : (from = at + 1) {
        if (at + 17 > rest.len) break;
        if (isHash(rest[at + 1 ..][0..16]) and (at + 17 == rest.len or rest[at + 17] == '_')) return rest[0 .. at + 17];
    }
    return error.UnknownLaunch;
}

/// The function a record names: a recorded role (its file exists) or one of `library_functions`.
pub fn known(fun: []const u8) !void {
    for (library_functions) |f| if (std.mem.eql(u8, f, fun)) return;
    _ = try stem(fun);
}

/// The one kernel a recorded role file defines.
pub fn kernelName(text: []const u8) ![]const u8 {
    const key = "[[kernel]] void ";
    const at = (std.mem.indexOf(u8, text, key) orelse return error.NoKernel) + key.len;
    return text[at..(std.mem.indexOfScalarPos(u8, text, at, '(') orelse return error.NoKernel)];
}

pub fn recorded(file: []const u8) ![]const u8 {
    for (ks.flashnext_gen.sources) |s| if (std.mem.eql(u8, s.name, file)) return s.text;
    return error.NoSource;
}

/// A recorded role file at the 35B shape; the quantized roles are patched to 8 bits in groups of 64 as the engine does.
pub fn role(a: Allocator, file: []const u8) ![]const u8 {
    const adapted = try sa.decodeRole(a, shape, file, try recorded(file));
    if (std.mem.startsWith(u8, file, "qa_expert_")) return variants.source(a, adapted, &experts8, false, false, std.mem.indexOf(u8, file, "gateup") != null, false);
    if (std.mem.startsWith(u8, file, "qa_")) return variants.source(a, adapted, &bits8, false, false, false, false);
    return adapted;
}

/// Shared Metal helpers (simd_topk, bsilu, ...) prepended to DeltaNet and prompt libraries.
pub fn header(a: Allocator) ![]const u8 {
    const text = try sa.decodeRole(a, shape, gateup_file, try recorded(gateup_file));
    const cut = std.mem.indexOf(u8, text, "[[kernel]]") orelse return error.NoKernel;
    return std.mem.concat(a, u8, &.{ "#define FZ_PACKED 0\n", text[0..cut] });
}

pub fn glue(a: Allocator) ![]const u8 {
    return sa.glue(a, shape, tf.flashnext_replay.glue_source);
}

/// fz_gdn with every row's state kept (FZ_GDN_REPLAY 0), as gdn.zig compiles it.
pub fn gdn(a: Allocator) ![]const u8 {
    return std.mem.concat(a, u8, &.{ try header(a), "#define FZ_GDN_REPLAY 0\n", try sa.gdn(a, shape, ks.flashnext_gdn) });
}

pub fn prompt(a: Allocator) ![]const u8 {
    return std.mem.concat(a, u8, &.{ try header(a), try sa.prompt(a, shape, ks.flashnext_prompt) });
}

/// Prompt attention texts before nax.h inlining (`tf_sattn_nax` or `tf_attn256_nax`).
pub fn attention(a: Allocator, fun: []const u8) ![]const u8 {
    if (std.mem.eql(u8, fun, "tf_sattn_nax")) return sa.sattn(a, shape, ks.flashnext_attn);
    return sa.attn256(a, shape, ks.flashnext_qmm6);
}

/// Returns 35B grid and threadgroup for recorded `file` at `rows` (`mix`: final mixer site).
pub fn grid(file: []const u8, mix: bool, rows: usize) [2][3]usize {
    var site: [48]u8 = undefined;
    const text = std.fmt.bufPrint(&site, "{s}|{d}", .{ if (mix) "x@mix" else "x@ahc", rows }) catch unreachable;
    const entry: tf.flashnext_roles.Entry = .{ .site = text, .function = "", .file = file, .inputs = &.{}, .outputs = &.{}, .meta = &.{}, .grid = .{ 0, 0, 0 }, .tg = .{ 0, 0, 0 } };
    const e = tf.flashnext_shape_roles.derived(shape, entry);
    return .{ .{ e.grid[0], e.grid[1], e.grid[2] }, .{ e.tg[0], e.tg[1], e.tg[2] } };
}
