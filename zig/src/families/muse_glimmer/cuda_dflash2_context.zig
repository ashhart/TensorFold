//! DFlash-2 target context encoding and graph ownership, with explicit prefill projection row policy.
const cuda = @import("cuda");

const df2 = @import("cuda_dflash2.zig");
const PlanKey = @import("cuda_linear.zig").PlanKey;

/// Project tapped target residuals -> hidden_norm -> 5-layer K/V into DFlash-2 ring cache.
pub fn encodeContextUpdate(dr: anytype, s: cuda.Stream, slot: u32, rows: u32, pos_dev: u64) !void {
    return encodeContextUpdateAt(dr, s, slot, 0, rows, pos_dev);
}

/// Both taps and pos_dev start at the full chunk's base; row_off is applied to each exactly once.
pub fn encodeContextUpdateAt(dr: anytype, s: cuda.Stream, slot: u32, row_off: u32, rows: u32, pos_dev: u64) !void {
    if (rows == 0) return;
    const pos_at = pos_dev + @as(u64, row_off) * @sizeOf(i64);
    if (rows <= 16 and dr.ctx_graphs.enabled) {
        const key: df2.CtxGraphKey = .{ .slot = slot, .row_off = row_off, .rows = rows, .pos_dev = pos_dev };
        dr.ctx_graphs.tick += 1;
        if (dr.ctx_graphs.find(key)) |hit| {
            hit.used = dr.ctx_graphs.tick;
            dr.ctx_graphs.replays += 1;
            try hit.exec.launchOn(s);
            return;
        }
        if (dr.ctx_graphs.shouldCapture(key)) {
            try prepareContextPlans(dr, rows);
            const captured: ?*df2.CtxGraphEntry = blk: {
                cuda.graph.beginCapture(s, .relaxed) catch |err| {
                    if (err == error.GraphNotPermitted) {
                        dr.ctx_graphs.enabled = false;
                        break :blk null;
                    }
                    return err;
                };
                encodeContextUpdateBody(dr, s, slot, row_off, rows, rows, pos_at) catch |err| {
                    var ab = cuda.graph.endCapture(s) catch null;
                    if (ab) |*g| g.deinit();
                    return err;
                };
                var g = try cuda.graph.endCapture(s);
                defer g.deinit();
                const exec = g.instantiate() catch |err| {
                    if (err == error.GraphNotPermitted) {
                        dr.ctx_graphs.enabled = false;
                        break :blk null;
                    }
                    return err;
                };
                const victim = dr.ctx_graphs.allocVictim();
                victim.* = .{ .valid = true, .key = key, .exec = exec, .used = dr.ctx_graphs.tick };
                dr.ctx_graphs.captures += 1;
                break :blk victim;
            };
            // Launch after ownership transfer so a launch failure leaves the stored handle valid until deinit.
            if (captured) |entry| {
                try entry.exec.launchOn(s);
                return;
            }
        }
    }
    try encodeContextUpdateBody(dr, s, slot, row_off, rows, rows, pos_at);
}

/// cuBLASLt picks an algorithm on a plan's first use, which stream capture rejects, so BF16 plans are made first.
fn prepareContextPlans(dr: anytype, rows: u32) !void {
    const c = dr.c;
    var keys: [2]PlanKey = undefined;
    var n: usize = 0;
    if (dr.fc == .bf16) {
        keys[n] = .{ .rows = rows, .out_dim = c.hidden, .in_dim = c.ntaps * c.hidden, .out_f32 = false };
        n += 1;
    }
    for (dr.layers) |*ly| {
        if (ly.k_proj == .bf16 or ly.v_proj == .bf16) {
            keys[n] = .{ .rows = rows, .out_dim = c.kvDim(), .in_dim = c.hidden, .out_f32 = false };
            n += 1;
            break;
        }
    }
    if (n > 0) try dr.lin.prepare(keys[0..n]);
}

/// A trimmed suffix keeps the projection dispatch of the untrimmed prefill chunk; do not cache it as decode.
pub fn encodeContextPrefillAt(dr: anytype, s: cuda.Stream, slot: u32, row_off: u32, rows: u32, chunk_rows: u32, pos_dev: u64) !void {
    if (row_off > chunk_rows or rows > chunk_rows - row_off) return error.BadWindow;
    if (rows == 0) return;
    if (rows == chunk_rows) return dr.encodeContextUpdateAt(s, slot, row_off, rows, pos_dev);
    try encodeContextUpdateBody(dr, s, slot, row_off, rows, chunk_rows, pos_dev + @as(u64, row_off) * @sizeOf(i64));
}

fn encodeContextUpdateBody(dr: anytype, s: cuda.Stream, slot: u32, row_off: u32, rows: u32, dispatch_rows: u32, pos_dev: u64) !void {
    if (rows == 0) return;
    const c = dr.c;
    const H = c.hidden;
    const KV = c.kvDim();
    const taps_ptr = dr.taps_buf + @as(u64, row_off) * @as(u64, c.ntaps) * @as(u64, H) * 2;
    try dr.runMatRows(s, taps_ptr, dr.fc, dr.ctx_raw, rows, H, c.ntaps * H, false, dispatch_rows);
    try dr.base_ops.launchPlainRmsNorm(s, rows, dr.ctx_raw, false, dr.hidden_norm, dr.ctx, H, c.rms_norm_eps, .bf16);
    for (dr.layers, 0..) |*ly, li| {
        if (ly.k_proj == .q4 and ly.v_proj == .q4) {
            const km = ly.k_proj.q4;
            const vm = ly.v_proj.q4;
            try dr.q4_ops.launchQkvgExRows(s, dr.ctx, km.mma, km.so, dr.k_tmp, KV, vm.mma, vm.so, dr.v_tmp, KV, 0, 0, 0, 0, 0, 0, 0, 0, dr.splitk_buf, rows, H, 4, dispatch_rows);
        } else {
            try dr.runMatRows(s, dr.ctx, ly.k_proj, dr.k_tmp, rows, KV, H, false, dispatch_rows);
            try dr.runMatRows(s, dr.ctx, ly.v_proj, dr.v_tmp, rows, KV, H, false, dispatch_rows);
        }
        try dr.df_ops.launchQkNormRopeKv(
            s,
            dr.q,
            dr.k_tmp,
            dr.v_tmp,
            ly.q_norm,
            ly.k_norm,
            dr.kc[li],
            dr.vc[li],
            pos_dev,
            rows,
            c.n_heads,
            c.n_kv,
            slot,
            dr.ring_size,
            0,
            c.rms_norm_eps,
            c.rope_theta,
        );
    }
}
