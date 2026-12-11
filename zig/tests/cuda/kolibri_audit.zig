//! Kolibri 1.1's audit on the checkpoint: launches counted per layer, a prompt's stages dumped for the reference.
const std = @import("std");
const cuda = @import("cuda");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const lt = @import("kolibri_layer_tests.zig");
const Gpu = check.Gpu;

const fwd = kolibri1.forward;
const audit = kolibri1.audit;
const Op = audit.Op;

/// Layers whose stages the taps keep in full (q, k, v, attention, MoE, picks): sliding, indexed owner and readers.
pub const detail = [_]usize{ 2, 4, 9, 14, 24, 49 };

fn positions(rows: usize) usize {
    return (rows + 16 + 1023) / 1024 * 1024; // the family's capacity: the verify reserve, whole 1,024s
}

/// The rows whose logits and residuals the taps keep: every 4th, each 512th's last, the last.
fn logitRow(r: usize, n: usize) bool {
    return r % 4 == 3 or (r + 1) % 512 == 0 or r + 1 == n;
}

fn num(text: []const u8) !usize {
    return std.fmt.parseInt(usize, text, 10);
}

/// Each layer's launches for `r` rows (`n` prompt; from position `cap` on, its selection); mismatches printed, counted.
fn expectLayer(c: kolibri1.Config, i: usize, n: usize, r: usize, cap: usize) usize {
    const k = &audit.counts;
    const reader = c.kv_from[i] != null;
    const full = c.full[i];
    const cols = if (reader) c.heads * c.head_dim else c.qkvDim();
    const under_n = @min(n, cap); // prompt rows at most `cap` keys see: every key
    const under_d = @min(r, cap) - under_n;
    const past = r - @min(r, cap);
    const want = [_]struct { Op, usize }{
        .{ .proj_qkv, r },                                .{ .proj_cols, r * cols },
        .{ .q_only, if (reader) r else 0 },               .{ .qk_rows, if (reader) 0 else r },
        .{ .cache_rows, if (reader) 0 else r },           .{ .rope_rows, if (full) 0 else r },
        .{ .fp4_rows, if (full and !reader) r else 0 },   .{ .attn_prompt_all, if (full) under_n else 0 },
        .{ .attn_prompt_window, if (full) 0 else n },     .{ .attn_decode_window, if (full) 0 else r - n },
        .{ .attn_decode_tree, if (full) under_d else 0 }, .{ .proj_o, r },
        .{ .attn_sparse, if (full) past else 0 },         .{ .index_scores, if (full) past else 0 },
        .{ .router, if (c.dense[i]) 0 else r },           .{ .topk, if (c.dense[i]) 0 else r },
    };
    var bad: usize = 0;
    for (want) |x| if (k.get(i, x[0]) != x[1]) {
        std.debug.print("FAIL layer {d} {s}: {d} rows, expected {d}\n", .{ i, @tagName(x[0]), k.get(i, x[0]), x[1] });
        bad += 1;
    };
    return bad;
}

/// `kolibri-audit-counts MODEL IDS N D`: N prompt rows then D decode rows, eager; every layer's launches checked.
pub fn counts(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 4) return error.MissingArgument;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const n = try num(rest[2]);
    const d = try num(rest[3]);
    if (n + d > ids.len) return error.ShortIds;
    audit.enabled = true;
    defer audit.enabled = false;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], null, positions(n + d), 1, fwd.prompt_rows);
    defer rig.deinit();
    audit.reset();
    gpu.gpa.free(try rig.prompt(0, ids[0..n]));
    for (0..d) |j| gpu.gpa.free(try rig.decode(0, n + j, ids[n + j]));
    const c = rig.m.c;
    const cap = if (rig.m.ix) |x| x.cap else n + d; // rows from position `cap` on attend their selection
    var bad: usize = 0;
    std.debug.print("RESULT counts layer kind mlp kv_from | qkv_rows cols/row q_only qk cache rope fp4 | attn all/win/dwin/tree/sparse | router topk route experts_up/down combine\n", .{});
    for (0..c.layers) |i| {
        const k = &audit.counts;
        const r = k.get(i, .proj_qkv);
        std.debug.print("RESULT counts {d:>2} {s} {s} {?d} | {d} {d} {d} {d} {d} {d} {d} | {d}/{d}/{d}/{d}/{d} | {d} {d} {d} {d}/{d} {d}\n", .{
            i,                             if (c.full[i]) "indexed" else "sliding",    if (c.dense[i]) "dense" else "moe  ", c.kv_from[i],
            r,                             if (r > 0) k.get(i, .proj_cols) / r else 0, k.get(i, .q_only),                    k.get(i, .qk_rows),
            k.get(i, .cache_rows),         k.get(i, .rope_rows),                       k.get(i, .fp4_rows),                  k.get(i, .attn_prompt_all),
            k.get(i, .attn_prompt_window), k.get(i, .attn_decode_window),              k.get(i, .attn_decode_tree),          k.get(i, .attn_sparse),
            k.get(i, .router),             k.get(i, .topk),                            k.get(i, .route),                     k.get(i, .experts_up),
            k.get(i, .experts_down),       k.get(i, .combine),
        });
        bad += expectLayer(c, i, n, n + d, cap);
    }
    const head = kolibri1.config.max_layers;
    const forwards = (n + fwd.prompt_rows - 1) / fwd.prompt_rows + d;
    std.debug.print("RESULT counts rows: {d} prompt (chunks of {d}), {d} decode, selection from position {d}; most rows a forward {d}\n", .{ n, fwd.prompt_rows, d, cap, audit.counts.most_rows });
    std.debug.print("RESULT counts head: embed {d} rows, head {d} rows in {d} calls ({d} forwards)\n", .{ audit.counts.get(head, .embed), audit.counts.get(head, .head), audit.counts.callsOf(head, .head), forwards });
    if (audit.counts.get(head, .embed) != n + d or audit.counts.get(head, .head) != forwards) bad += 1;
    try touched(gpu, &rig, n + d);
    try check.expect(bad == 0, "kolibri audit counts: {d} launch counts not as the layer kinds ask", .{bad});
    check.pass("kolibri audit counts: {d} prompt and {d} decode rows, every layer's launches as its kind asks", .{ n, d });
}

/// Sliding layer 0's ring rows written (the ring starts zeroed) and the bytes the model plans.
fn touched(gpu: Gpu, rig: *lt.Rig, positions_used: usize) !void {
    const m = &rig.m;
    const w = m.c.kv_heads * m.c.head_dim;
    const ring = try gpu.gpa.alloc(u16, m.ring * w);
    defer gpu.gpa.free(ring);
    try cuda.memory.download(gpu.d, m.k[0], std.mem.sliceAsBytes(ring));
    var rows: usize = 0;
    for (0..m.ring) |r| rows += @intFromBool(std.mem.indexOfNone(u16, ring[r * w ..][0..w], &.{0}) != null);
    std.debug.print("RESULT counts ring: layer 0 wrote {d} of its {d} rows ({d} positions used)\n", .{ rows, m.ring, positions_used });
    const b = try fwd.Model.openBytes(gpu.gpa, gpu.d, rig.s, &rig.w, &rig.k, m.context, 1, m.max_rows, false);
    std.debug.print("RESULT counts plan: {d} positions, 1 slot, {d} rows: {d} bytes ({d:.1} MiB)\n", .{ m.context, m.max_rows, b, @as(f64, @floatFromInt(b)) / (1 << 20) });
}

/// The taps' state: where to write, rows, an injected residual a layer (the reference's own inputs).
const Taps = struct {
    gpu: Gpu,
    rig: *lt.Rig,
    out: []const u8,
    inject: ?[]const u8,
    inner: ?audit.Tap, // a plant's tap, run first

    fn write(t: *Taps, name: []const u8, layer: usize, ptr: u64, bytes: usize) !void {
        const host = try t.gpu.gpa.alloc(u8, bytes);
        defer t.gpu.gpa.free(host);
        try cuda.memory.download(t.gpu.d, ptr, host);
        const path = try std.fmt.allocPrint(t.gpu.gpa, "{s}/{s}-{d}.bin", .{ t.out, name, layer });
        defer t.gpu.gpa.free(path);
        try std.Io.Dir.cwd().writeFile(t.gpu.io, .{ .sub_path = path, .data = host });
    }

    /// A layer's residual out at the logit rows only (the reference compares those).
    fn writeRows(t: *Taps, m: *fwd.Model, layer: usize, n: usize) !void {
        const w = m.c.hidden * 4;
        const host = try t.gpu.gpa.alloc(u8, n * w);
        defer t.gpu.gpa.free(host);
        try cuda.memory.download(t.gpu.d, m.s.res, host);
        var kept: std.ArrayList(u8) = .empty;
        defer kept.deinit(t.gpu.gpa);
        for (0..n) |r| if (logitRow(r, n)) try kept.appendSlice(t.gpu.gpa, host[r * w ..][0..w]);
        const path = try std.fmt.allocPrint(t.gpu.gpa, "{s}/res-out-{d}.bin", .{ t.out, layer });
        defer t.gpu.gpa.free(path);
        try std.Io.Dir.cwd().writeFile(t.gpu.io, .{ .sub_path = path, .data = kept.items });
    }

    fn detailed(layer: usize) bool {
        return std.mem.indexOfScalar(usize, &detail, layer) != null;
    }

    fn at(ctx: *anyopaque, mp: *anyopaque, layer: usize, n: usize, p: audit.Point) anyerror!void {
        const t: *Taps = @ptrCast(@alignCast(ctx));
        if (t.inner) |x| try x.at(x.ctx, mp, layer, n, p);
        const m: *fwd.Model = @ptrCast(@alignCast(mp));
        const c = m.c;
        try t.rig.s.synchronize();
        const res = n * c.hidden * 4;
        const bf = n * c.hidden * 2;
        switch (p) {
            .input => {
                if (t.inject) |dir| try t.injectRes(dir, m, layer, n);
                if (detailed(layer)) try t.write("res-in", layer, m.s.res, res);
            },
            .attn => if (detailed(layer)) {
                try t.write("q", layer, m.s.q, n * c.heads * c.head_dim * 2);
                try t.write("k", layer, m.rows_k[layer], n * c.kv_heads * c.head_dim * 2);
                try t.write("v", layer, m.rows_v[layer], n * c.kv_heads * c.head_dim * 2);
                try t.write("att", layer, m.s.att, n * c.heads * c.head_dim * 2);
                try t.write("o", layer, m.s.o, bf);
                try t.write("res-mid", layer, m.s.res, res);
                if (m.ix) |x| if (x.top[layer] != 0) {
                    try t.write("top", layer, x.top[layer], n * x.p.topk * 4);
                    try t.write("picked", layer, x.picked[layer], n * 4);
                };
            },
            .out => {
                if (detailed(layer)) try t.write("res-out", layer, m.s.res, res) else try t.writeRows(m, layer, n);
                if (detailed(layer)) {
                    try t.write("mo", layer, m.s.mo, bf);
                    if (!c.dense[layer]) {
                        try t.write("pick", layer, m.s.pick, n * (c.top_k + 1) * 4);
                        try t.write("wts", layer, m.s.wts, n * (c.top_k + 1) * 4);
                    }
                }
            },
        }
    }

    /// The reference's residual into layer `layer` (when the inject dir holds one), normed into x as the forward does.
    fn injectRes(t: *Taps, dir: []const u8, m: *fwd.Model, layer: usize, n: usize) !void {
        const path = try std.fmt.allocPrint(t.gpu.gpa, "{s}/res-in-{d}.bin", .{ dir, layer });
        defer t.gpu.gpa.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(t.gpu.io, path, t.gpu.gpa, .limited(1 << 31)) catch |e| switch (e) {
            error.FileNotFound => return,
            else => return e,
        };
        defer t.gpu.gpa.free(bytes);
        if (bytes.len != n * m.c.hidden * 4) return error.InjectShape;
        try m.upload(t.rig.s, m.s.res, bytes);
        try t.rig.ops().rms(m.s.res, m.w.layers[layer].input_norm, m.s.x, n, m.c.hidden, m.c.eps);
        try t.rig.s.synchronize();
    }
};

/// `kolibri-audit-taps MODEL IDS N OUT [INJECT]`: an N-row prompt's residuals, detail stages and logits into OUT.
pub fn taps(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 4) return error.MissingArgument;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const n = try num(rest[2]);
    if (n > ids.len or n > fwd.prompt_rows) return error.ShortIds;
    try std.Io.Dir.cwd().createDirPath(gpu.io, rest[3]); // OUT from a clean directory: the first tap writes into it
    var rig: lt.Rig = undefined;
    kolibri1.indexed.keep_picks = true; // the taps keep every row's picks
    defer kolibri1.indexed.keep_picks = false;
    try rig.init(gpu, rest[0], null, positions(n), 1, n);
    defer rig.deinit();
    var t: Taps = .{ .gpu = gpu, .rig = &rig, .out = rest[3], .inject = if (rest.len > 4) rest[4] else null, .inner = rig.m.tap };
    rig.m.tap = .{ .ctx = &t, .at = Taps.at };
    var rows: std.ArrayList(usize) = .empty;
    defer rows.deinit(gpu.gpa);
    for (0..n) |r| if (logitRow(r, n)) try rows.append(gpu.gpa, r);
    try rig.m.forward(rig.ops(), &.{.{ .slot = 0, .p0 = 0, .tokens = ids[0..n] }}, true, rows.items, rig.logits.ptr);
    const logits = try rig.read(rows.items.len);
    defer gpu.gpa.free(logits);
    const lp = try std.fmt.allocPrint(gpu.gpa, "{s}/logits.bin", .{t.out});
    defer gpu.gpa.free(lp);
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = lp, .data = std.mem.sliceAsBytes(logits) });
    // logit rows: r % 4 == 3, every 512th row's last and the last row (the reference picks them by the same rule)
    const meta = try std.fmt.allocPrint(gpu.gpa, "{{\"rows\": {d}, \"layers\": {d}, \"hidden\": {d}, \"vocab\": {d}, \"logit_rows\": {d}, \"plant\": \"{s}\", \"inject\": {}}}", .{ n, rig.m.c.layers, rig.m.c.hidden, rig.m.c.vocab, rows.items.len, @import("kolibri_plants.zig").name(), t.inject != null });
    defer gpu.gpa.free(meta);
    const mp = try std.fmt.allocPrint(gpu.gpa, "{s}/meta.json", .{t.out});
    defer gpu.gpa.free(mp);
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = mp, .data = meta });
    check.pass("kolibri audit taps: {d} rows, {d} layers and {d} logit rows to {s}", .{ n, rig.m.c.layers, rows.items.len, t.out });
}
