//! Qwen native Metal path explanations; the forward selectors remain authoritative.
const std = @import("std");
const core = @import("../../core/explain.zig");

fn projectionName(n: usize, k: usize) ?struct { []const u8, u16 } {
    if (n == 6144 and k == 2048) return .{ "qmm_6144_2048", 1 };
    if (n == 2048 and k == 2048) return .{ "qmm_2048_2048", 2 };
    if (n == 16 and k == 2048) return .{ "qmm_16_2048", 3 };
    if (n == 4096 and k == 2048) return .{ "qmm_4096_2048", 4 };
    if (n == 512 and k == 2048) return .{ "qmm_512_2048", 5 };
    if (n == 2048 and k == 6144) return .{ "qmm_2048_6144", 6 };
    if (n == 248320 and k == 2048) return .{ "qmm_248320_2048", 7 };
    return null;
}

pub fn projection(n: usize, k: usize, rows: usize, on: bool, writer: ?*std.Io.Writer) ?[]const u8 {
    const item = projectionName(n, k) orelse return null;
    const key: core.Key = .{ .group = .qwen_metal_projection, .shape = .{
        .rows = core.rowClass(rows),
        .n = @intCast(n),
        .k = @intCast(k),
        .format = item[1],
    } };
    _ = core.emit(
        on,
        key,
        item[0],
        "other fixed QMM kernels: their n/k differs; rows use the same affine decoder and arithmetic",
        writer,
    );
    return item[0];
}

pub fn reportProjection(n: usize, k: usize, rows: usize) void {
    _ = projection(n, k, rows, core.enabled(), null);
}

pub fn attention(paged: bool, rows: usize, context: usize, on: bool, writer: ?*std.Io.Writer) bool {
    const key: core.Key = .{ .group = .qwen_metal_attention, .shape = .{
        .rows = core.rowClass(rows),
        .context = core.contextClass(context),
        .flags = @intFromBool(paged),
    } };
    const chosen = if (paged)
        "qwen35_keys_paged + qwen35_attn_partial_paged + attn_merge"
    else
        "qwen35_keys + attn_partial + attn_merge";
    const alternatives = if (paged)
        "contiguous kernels: this cache has a paged layout; merging partials is still required"
    else
        "paged kernels: this cache has contiguous storage; merging partials is still required";
    _ = core.emit(on, key, chosen, alternatives, writer);
    return paged;
}

pub fn reportAttention(paged: bool, rows: usize, context: usize) void {
    _ = attention(paged, rows, context, core.enabled(), null);
}

pub fn recurrence(record: bool, rows: usize, on: bool, writer: ?*std.Io.Writer) bool {
    const key: core.Key = .{ .group = .qwen_metal_recurrence, .shape = .{
        .rows = core.rowClass(rows),
        .flags = @intFromBool(record),
    } };
    const chosen = if (record)
        "gdn_pre + gdn_chain(record=1) + gdn_post"
    else
        "gdn_pre + gdn_chain(record=0) + gdn_post";
    const alternatives = if (record)
        "no alternate recurrence kernel: snapshot recording is required for draft acceptance/replay"
    else
        "no alternate recurrence kernel: snapshot writes are omitted because this forward does not record";
    _ = core.emit(on, key, chosen, alternatives, writer);
    return record;
}

pub fn reportRecurrence(record: bool, rows: usize) void {
    _ = recurrence(record, rows, core.enabled(), null);
}

pub fn head(all: bool, rows: usize, on: bool, writer: ?*std.Io.Writer) bool {
    const key: core.Key = .{ .group = .qwen_metal_head, .shape = .{
        .rows = core.rowClass(rows),
        .flags = @intFromBool(all),
    } };
    const chosen = if (all) "qmm_248320_2048 (all rows)" else "qmm_248320_2048 (last row only)";
    const alternatives = if (all)
        "last-only: verification requested every row's logits; same head kernel, different row count"
    else
        "all-rows: only the final row's logits are required; avoids unnecessary vocabulary work";
    _ = core.emit(on, key, chosen, alternatives, writer);
    return all;
}

pub fn reportHead(all: bool, rows: usize) void {
    _ = head(all, rows, core.enabled(), null);
}

pub fn width(value: u32, on: bool, writer: ?*std.Io.Writer) u32 {
    const key: core.Key = .{ .group = .qwen_metal_lanes, .shape = .{ .rows = value, .flags = 1 } };
    const alternatives = if (value > 1)
        "one-row lanes: real-weight wide multi-row output and committed state matched exactly"
    else
        "wide lanes: real-weight exactness qualification failed; one-row rounds retained";
    _ = core.emit(on, key, if (value > 1) "wide lanes (window_rows=16)" else "one-row lanes", alternatives, writer);
    return value;
}

pub fn reportWidth(value: u32) void {
    _ = width(value, core.enabled(), null);
}

pub fn storage(paged: bool, on: bool, writer: ?*std.Io.Writer) bool {
    const key: core.Key = .{ .group = .qwen_metal_lanes, .shape = .{
        .format = 1,
        .flags = @intFromBool(paged),
    } };
    const alternatives = if (paged)
        "contiguous KV: paged storage was enabled and admitted" ++
            "; a full pool returns LaneMemory, not a silent layout fallback"
    else
        "paged KV: paged storage was not selected; contiguous streams use their existing capacity";
    _ = core.emit(on, key, if (paged) "paged KV lanes" else "contiguous KV lanes", alternatives, writer);
    return paged;
}

pub fn reportStorage(paged: bool) void {
    _ = storage(paged, core.enabled(), null);
}
