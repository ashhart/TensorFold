//! Single-slot prefill orchestration; snapshots and output consumers keep their complete forward state.
const plan = @import("cuda_prefill_plan.zig");

pub const ChunkOptions = struct {
    total_len: ?u64 = null,
    done: bool,
    snapshots: bool = false,
    final_output_needed: bool = false,
};

pub fn runChunk(
    e: anytype,
    slot: usize,
    start_pos: u64,
    tokens: []const u32,
    options: ChunkOptions,
) !void {
    const emit_count: usize = @intFromBool(options.done);
    const window: plan.TapWindow = if (e.drafter) |dr|
        plan.dflash2PrefillTapWindow(options.total_len, start_pos, @intCast(tokens.len), dr.ring_size, options.snapshots)
    else
        .{ .write_taps = false, .row_off = 0, .tail_rows = 0 };
    const taps: []const u32 = if (e.drafter) |dr| dr.c.taps[0..dr.c.ntaps] else &.{};
    const kv_only_final_layer = plan.shouldSkipFinalLayerPostKv(
        options.done,
        emit_count,
        true,
        e.w.config.layers,
        window.write_taps,
        taps,
        options.final_output_needed,
    );
    try e.forwardChainsWithOptions(
        &.{.{ .slot = slot, .p0 = start_pos, .tokens = tokens }},
        if (options.done) tokens.len - 1 else 0,
        emit_count,
        .{ .write_taps = window.write_taps, .kv_only_final_layer = kv_only_final_layer },
    );
    if (e.drafter) |dr| if (window.tail_rows != 0) {
        // encodeContextUpdateAt offsets both taps and positions itself; pass the full chunk's positions base.
        try dr.encodeContextPrefillAt(e.s, @intCast(slot), window.row_off, window.tail_rows, @intCast(tokens.len), e.sc.positions);
    };
}

pub fn prefill(e: anytype, slot: usize, start_pos: u64, tokens: []const u32, comptime Pick: type) !Pick {
    if (tokens.len == 0) return error.BadChain;
    const total_len = @import("std").math.add(u64, start_pos, @intCast(tokens.len)) catch return error.PastContext;
    const max_chunk = if (e.drafter) |dr| @min(e.max_batch_rows, dr.max_ctx_rows) else e.max_batch_rows;
    var at: usize = 0;
    while (at < tokens.len) {
        const take = @min(max_chunk, tokens.len - at);
        try runChunk(e, slot, start_pos + @as(u64, at), tokens[at..][0..take], .{
            .total_len = total_len,
            .done = at + take == tokens.len,
        });
        at += take;
    }
    var pick: [1]Pick = undefined;
    try e.readPicks(&pick);
    if (pick[0].nonfinite) return error.NonFiniteLogits;
    return pick[0];
}
