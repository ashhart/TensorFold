//! Gate B host emitter contract tests for DeepSeek-V4.1 opt-in SSD routed-expert residency.
const std = @import("std");
const t = std.testing;
const sys = @import("sys");
const batch = @import("batch.zig");
const block = @import("block.zig");
const block_prefill = @import("block_prefill.zig");
const fwd = @import("forward.zig");
const ssd_cuda = @import("ssd_expert_cuda.zig");
const listing = @import("widths_listing.zig");
const Config = @import("config.zig").Config;

fn loadWidths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try listing.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try listing.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    try w.gm.put(a, 0, .{ 1 << 8, 1 << 8 });
    try w.gm.put(a, 1, .{ 1 << 8, 1 << 8 });
    return w;
}

test "dsv41 ssd emit: default ssd_experts=false emits zero ssd_ensure calls on decode and prefill" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try loadWidths(a);
    const c: Config = .{};
    const layers = [_]u32{ 0, 1 };

    const dec_off = try block.emit(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false }, &layers, 1, 20, false);
    for (dec_off) |call| {
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure"));
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure_prefill"));
    }

    const pf_off = try block_prefill.emitPrefill(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false }, &layers, 32, 0, false);
    for (pf_off) |call| {
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure"));
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure_prefill"));
    }
}

test "dsv41 ssd emit: ssd_experts=true inserts exact per-layer ensure glue before MoE GEMMs" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try loadWidths(a);
    const c: Config = .{};
    const layers = [_]u32{ 0, 1 };

    const dec_off = try block.emit(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false, .ssd_experts = false }, &layers, 1, 20, false);
    const dec_on = try block.emit(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false, .ssd_experts = true }, &layers, 1, 20, false);
    try t.expectEqual(dec_off.len + layers.len, dec_on.len);

    var dec_found: usize = 0;
    var off_idx: usize = 0;
    for (dec_on) |call| {
        if (std.mem.eql(u8, call.name, "glue.ssd_ensure")) {
            try t.expect(call.glue);
            try t.expectEqual(@as(i64, @intCast(layers[dec_found])), call.args[0].arg.i);
            dec_found += 1;
            continue;
        }
        try t.expectEqualStrings(dec_off[off_idx].name, call.name);
        off_idx += 1;
    }
    try t.expectEqual(layers.len, dec_found);
    try t.expectEqual(dec_off.len, off_idx);

    const pf_off = try block_prefill.emitPrefill(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false, .ssd_experts = false }, &layers, 32, 0, false);
    const pf_on = try block_prefill.emitPrefill(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false, .ssd_experts = true }, &layers, 32, 0, false);
    try t.expectEqual(pf_off.len + layers.len, pf_on.len);

    var pf_found: usize = 0;
    var pf_off_idx: usize = 0;
    for (pf_on) |call| {
        if (std.mem.eql(u8, call.name, "glue.ssd_ensure_prefill")) {
            try t.expect(call.glue);
            try t.expectEqual(@as(i64, @intCast(layers[pf_found])), call.args[0].arg.i);
            pf_found += 1;
            continue;
        }
        try t.expectEqualStrings(pf_off[pf_off_idx].name, call.name);
        pf_off_idx += 1;
    }
    try t.expectEqual(layers.len, pf_found);
    try t.expectEqual(pf_off.len, pf_off_idx);
}

test "dsv41 ssd emit: piecewise batch row graphs follow TF_DSV41_GRAPHS and stay off under layer_hash" {
    const graphs = @import("graphs.zig");
    const calls = @import("block_calls.zig");
    const prev = sys.environment.rawText("TF_DSV41_GRAPHS");
    const saved: ?[:0]u8 = if (prev) |raw| try std.fmt.allocPrintSentinel(t.allocator, "{s}", .{raw}, 0) else null;
    defer {
        if (saved) |raw| {
            _ = sys.env.setenv("TF_DSV41_GRAPHS", raw, 1);
            t.allocator.free(raw);
        } else {
            _ = sys.env.unsetenv("TF_DSV41_GRAPHS");
        }
    }
    try t.expectEqual(@as(c_int, 0), sys.env.setenv("TF_DSV41_GRAPHS", "1", 1));

    var f: fwd.Forward = undefined;
    f.opts = .{};
    f.graphs_default = true;
    f.layer_hash = null;
    f.ssd_experts = null;

    var dummy_state: ssd_cuda.State = undefined;
    var dummy_layers = [_]u32{3};
    dummy_state.runtime.reader.loaded.layer_indices = &dummy_layers;
    var state_ptr: ?*ssd_cuda.State = &dummy_state;
    f.opts.pf_tbo = true;
    try t.expectError(error.UnsupportedMode, ssd_cuda.attach(&f, &state_ptr));
    try t.expect(state_ptr != null);

    f.opts.pf_tbo = false;
    try ssd_cuda.attach(&f, &state_ptr);
    try t.expect(state_ptr == null);
    try t.expect(f.graphs_default);
    try t.expect(f.ssd_experts != null);
    f.opts.ssd_experts = true;
    try t.expect(f.opts.hasSsdLayer(3));
    try t.expect(!f.opts.hasSsdLayer(4));

    // Piecewise graphs stay enabled under SSD residency with TF_DSV41_GRAPHS=1, and turn off with =0.
    try t.expect((try batch.resolveGraphSettings(&f)).on);
    try t.expectEqual(@as(c_int, 0), sys.env.setenv("TF_DSV41_GRAPHS", "0", 1));
    try t.expect(!(try batch.resolveGraphSettings(&f)).on);

    // graphs.audit admits decode SSD glue (handled piecewise) and refuses prefill SSD glue.
    const dec_ok = [_]calls.Call{ .{ .triton = false, .name = "glue.ssd_ensure", .glue = true, .args = &.{} }, .{ .triton = false, .name = "glue.ssd_ensure_release", .glue = true, .args = &.{} } };
    try t.expect(graphs.audit(&dec_ok) == null);
    const pf_bad = [_]calls.Call{.{ .triton = false, .name = "glue.ssd_ensure_prefill", .glue = true, .args = &.{} }};
    try t.expect(graphs.audit(&pf_bad) != null);
}

test "dsv41 ssd emit: release MXFP4 ssd_experts=false is unchanged and true emits ssd_ensure_release + gateup_ssd/down_ssd" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rel_moe = @import("release_moe.zig");
    const rd = @import("release_dense.zig");
    const espa = @import("core").espa_expert_stream;
    const c: Config = .{ .format = .release_fp8 };
    var w: block.Widths = .{};
    inline for (.{ "w1", "w2", "w3" }) |p| try w.release.put(a, "L3.moe.shared.0." ++ p, .fp8);

    var e_off: block.Emitter = .{ .a = a, .cfg = &c, .w = &w, .o = .{ .format = .release_fp8, .world = 2, .ssd_experts = false }, .n = 4, .start = 0 };
    try rel_moe.body(&e_off, 3, 4, try e_off.buf("w.out", .{}, .bf16, &.{ 4, c.hidden }), "bias", try e_off.buf("L.moe", .{}, .f32, &.{ 4, c.hidden }));
    for (e_off.out.items) |call| {
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure_release"));
        try t.expect(!std.mem.eql(u8, call.name, rd.ext ++ ".gateup_ssd"));
        try t.expect(!std.mem.eql(u8, call.name, rd.ext ++ ".down_ssd"));
    }

    var e_on: block.Emitter = .{ .a = a, .cfg = &c, .w = &w, .o = .{ .format = .release_fp8, .world = 2, .ssd_experts = true }, .n = 4, .start = 0 };
    try rel_moe.body(&e_on, 3, 4, try e_on.buf("w.out", .{}, .bf16, &.{ 4, c.hidden }), "bias", try e_on.buf("L.moe", .{}, .f32, &.{ 4, c.hidden }));
    try t.expectEqual(e_off.out.items.len + 1, e_on.out.items.len);

    var saw_ensure = false;
    var saw_gu = false;
    var saw_dn = false;
    for (e_on.out.items) |call| {
        if (std.mem.eql(u8, call.name, "glue.ssd_ensure_release")) saw_ensure = true;
        if (std.mem.eql(u8, call.name, rd.ext ++ ".gateup_ssd")) saw_gu = true;
        if (std.mem.eql(u8, call.name, rd.ext ++ ".down_ssd")) saw_dn = true;
    }
    try t.expect(saw_ensure and saw_gu and saw_dn);

    // ssdMxfp4Offsets matches espa.RowLayout tensor_spans exactly.
    const I: u64 = 1152;
    const D: u64 = 5120;
    const one = I * D;
    const lay = try espa.RowLayout.init(.{
        .num_layers = 1,
        .experts_per_layer = 4,
        .format = .mxfp4,
        .base_offset = espa.page_align,
        .tensors = &.{
            .{ .byte_len = one / 2, .align_bytes = 64 },
            .{ .byte_len = one / 32, .align_bytes = 64 },
            .{ .byte_len = one / 2, .align_bytes = 64 },
            .{ .byte_len = one / 32, .align_bytes = 64 },
            .{ .byte_len = one / 2, .align_bytes = 64 },
            .{ .byte_len = one / 32, .align_bytes = 64 },
        },
    });
    const offs = rel_moe.ssdMxfp4Offsets(I, D);
    for (0..6) |i| try t.expectEqual(@as(i64, @intCast(lay.tensor_spans[i].offset)), offs[i]);

    // Partial SSD pack: when only layer 99 is packed, unpacked layer 3 stays on resident gateup/down.
    var e_part: block.Emitter = .{ .a = a, .cfg = &c, .w = &w, .o = .{ .format = .release_fp8, .world = 2, .rank = 0, .ssd_experts = true, .ssd_layers = &.{99} }, .n = 4, .start = 0 };
    const x_p = try e_part.buf("w.out", .{}, .bf16, &.{ 4, c.hidden });
    const y_p = try e_part.buf("L.moe", .{}, .f32, &.{ 4, c.hidden });
    try rel_moe.body(&e_part, 3, 4, x_p, "bias", y_p);
    var seen_res_gu = false;
    for (e_part.out.items) |call| {
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure_release"));
        try t.expect(!std.mem.endsWith(u8, call.name, ".gateup_ssd"));
        try t.expect(!std.mem.endsWith(u8, call.name, ".down_ssd"));
        if (std.mem.endsWith(u8, call.name, ".gateup")) seen_res_gu = true;
    }
    try t.expect(seen_res_gu);
}

test "dsv41 ssd emit: formatStats reports cumulative ensures, hits, misses, evictions, and MiB" {
    var buf: [160]u8 = undefined;
    const line = try ssd_cuda.State.formatStats(.{
        .ensure_calls = 480,
        .hits = 1200,
        .misses = 640,
        .evictions = 236,
        .bytes_read = 640 * 6_635_520,
    }, &buf);
    try t.expectEqualStrings("ensures=480, hits=1200, misses=640, evictions=236, read_mib=4050.0", line);
}
