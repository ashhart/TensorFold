//! TF_METAL4 stays a queue choice for Qwen4: fake loaded GPUs, the opt-in switch and the source wiring it relies on.
const std = @import("std");
const t = std.testing;
const X = @import("metal4_exact.zig");

const Pipe = struct {
    released: *usize,
    pub fn deinit(p: *const Pipe) void {
        p.released.* += 1;
    }
};
const Buffer = struct { id: u32 };
const Backend = struct {
    released: usize = 0,
    pub fn release(b: *Backend, _: Buffer) void {
        b.released += 1;
    }
};
const Attention = struct { pipes: [2]Pipe, flash_nax: ?Pipe, sparse_nax: ?Pipe, idx_scores_nax: ?Pipe, prep_cache_batch: ?Pipe, batch_p16: ?Pipe, stage_pipe: ?Pipe };
const Gdn = struct { pipe: Pipe, chunk_nax: ?Pipe, fast_r1: ?Pipe, fast_step: ?Pipe, fast_norm: ?Pipe, fast_norm_b4: ?Pipe, fast_batch_r1: ?Pipe, fast_batch_step: ?Pipe };
fn Gpu(comptime Bf16: type) type {
    return struct { backend: *Backend, bf16: ?Bf16, pre_normed: ?Buffer, pre_normed_rows: usize, attention: ?Attention, gdn: ?Gdn, projection: Pipe };
}

fn metal4Gpu(backend: *Backend, p: Pipe, kept: Pipe) Gpu(Pipe) {
    return .{
        .backend = backend,
        .bf16 = p,
        .pre_normed = .{ .id = 7 },
        .pre_normed_rows = 8192,
        .attention = .{ .pipes = .{ kept, kept }, .flash_nax = p, .sparse_nax = p, .idx_scores_nax = p, .prep_cache_batch = kept, .batch_p16 = kept, .stage_pipe = null },
        .gdn = .{ .pipe = kept, .chunk_nax = p, .fast_r1 = p, .fast_step = p, .fast_norm = p, .fast_norm_b4 = p, .fast_batch_r1 = p, .fast_batch_step = p },
        .projection = kept,
    };
}

test "Qwen4 Metal 4 exactness: a tensor-unit Metal 4 load keeps only what a Metal 3 load has" {
    var released: usize = 0;
    var untouched: usize = 0;
    var backend: Backend = .{};
    var gpu = metal4Gpu(&backend, .{ .released = &released }, .{ .released = &untouched });
    X.exact(&gpu);
    try t.expectEqual(@as(usize, 11), released);
    try t.expectEqual(@as(usize, 1), backend.released);
    try t.expectEqual(@as(usize, 0), untouched);
    try t.expect(gpu.bf16 == null and gpu.pre_normed == null and gpu.pre_normed_rows == 0);
    const k = gpu.attention.?;
    try t.expect(k.flash_nax == null and k.sparse_nax == null and k.idx_scores_nax == null);
    try t.expect(k.prep_cache_batch != null and k.batch_p16 != null);
    const g = gpu.gdn.?;
    try t.expect(g.chunk_nax == null and g.fast_r1 == null and g.fast_step == null and g.fast_norm == null);
    try t.expect(g.fast_norm_b4 == null and g.fast_batch_r1 == null and g.fast_batch_step == null);
    // the result is the Metal 3 GPU of the same model: a second pass releases nothing more
    X.exact(&gpu);
    try t.expectEqual(@as(usize, 11), released);
    try t.expectEqual(@as(usize, 1), backend.released);
}

test "Qwen4 Metal 4 exactness: a Metal 3 load, or one without DeltaNet or indexed layers, is left as loaded" {
    var released: usize = 0;
    var untouched: usize = 0;
    var backend: Backend = .{};
    const kept: Pipe = .{ .released = &untouched };
    var metal3: Gpu(Pipe) = .{
        .backend = &backend,
        .bf16 = null,
        .pre_normed = null,
        .pre_normed_rows = 0,
        .attention = .{ .pipes = .{ kept, kept }, .flash_nax = null, .sparse_nax = null, .idx_scores_nax = null, .prep_cache_batch = kept, .batch_p16 = null, .stage_pipe = kept },
        .gdn = .{ .pipe = kept, .chunk_nax = null, .fast_r1 = null, .fast_step = null, .fast_norm = null, .fast_norm_b4 = null, .fast_batch_r1 = null, .fast_batch_step = null },
        .projection = kept,
    };
    const before = metal3;
    X.exact(&metal3);
    try t.expectEqual(@as(usize, 0), untouched);
    try t.expectEqual(@as(usize, 0), backend.released);
    try t.expect(std.meta.eql(before, metal3));
    var partial = metal4Gpu(&backend, .{ .released = &released }, kept);
    partial.gdn = null;
    partial.attention = null;
    X.exact(&partial);
    try t.expectEqual(@as(usize, 1), released);
    try t.expectEqual(@as(usize, 1), backend.released);
}

test "Qwen4 Metal 4 exactness: a build without BF16 fast kernels (void type) still releases the rest" {
    var released: usize = 0;
    var backend: Backend = .{};
    const p: Pipe = .{ .released = &released };
    var gpu: Gpu(void) = .{ .backend = &backend, .bf16 = null, .pre_normed = null, .pre_normed_rows = 0, .attention = null, .gdn = .{ .pipe = p, .chunk_nax = p, .fast_r1 = null, .fast_step = p, .fast_norm = null, .fast_norm_b4 = null, .fast_batch_r1 = null, .fast_batch_step = null }, .projection = p };
    X.exact(&gpu);
    try t.expectEqual(@as(usize, 2), released);
    try t.expect(gpu.gdn.?.chunk_nax == null and gpu.gdn.?.fast_step == null);
}

test "Qwen4 Metal 4 exactness: the drawer drops only the two-pass argmax slots" {
    var released: usize = 0;
    var untouched: usize = 0;
    const p: Pipe = .{ .released = &released };
    const kept: Pipe = .{ .released = &untouched };
    var d: struct { pipes: [5]?Pipe } = .{ .pipes = .{ kept, kept, kept, p, p } };
    X.exactDraw(&d);
    try t.expectEqual(@as(usize, 2), released);
    try t.expectEqual(@as(usize, 0), untouched);
    try t.expect(d.pipes[3] == null and d.pipes[4] == null and d.pipes[0] != null and d.pipes[2] != null);
    X.exactDraw(&d);
    try t.expectEqual(@as(usize, 2), released);
}

test "Qwen4 Metal 4 exactness: the drafter drops its quantized heads; a build without them is unchanged" {
    var released: usize = 0;
    var k: struct { quant: ?Pipe } = .{ .quant = .{ .released = &released } };
    X.exactDraft(&k);
    try t.expectEqual(@as(usize, 1), released);
    try t.expect(k.quant == null);
    X.exactDraft(&k);
    try t.expectEqual(@as(usize, 1), released);
    var none: struct { quant: void } = .{ .quant = {} };
    X.exactDraft(&none);
}

test "Qwen4 Metal 4 exactness: Metal-4-only paths need both a Metal 4 queue and the opt-in" {
    try t.expect(!X.allowed(false, false));
    try t.expect(!X.allowed(false, true));
    try t.expect(!X.allowed(true, false));
    try t.expect(X.allowed(true, true));
}

test "Qwen4 Metal 4 exactness: TF_QWEN4_METAL4_INEXACT is exact 0/1, off when unset, and refuses blank" {
    const e = @import("sys").environment;
    try t.expect(!e.rule(X.env_name).blank_default);
    try t.expectEqual(false, try e.value(bool, X.env_name, null, false));
    try t.expectEqual(false, try e.value(bool, X.env_name, "0", false));
    try t.expectEqual(true, try e.value(bool, X.env_name, "1", false));
    for ([_][]const u8{ "", " ", "2", "true", "on", " 1", "1 ", "01" }) |raw|
        try t.expectError(error.InvalidEnvironment, e.value(bool, X.env_name, raw, false));
    const set = e.rawText(X.env_name);
    try t.expectEqual(try e.value(bool, X.env_name, set, false), try X.inexact());
    if (set == null) try t.expect(!try X.inexact());
}

fn count(text: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, text, needle);
}

fn has(text: []const u8, needle: []const u8) !void {
    if (std.mem.indexOf(u8, text, needle) == null) {
        std.debug.print("missing source text: {s}\n", .{needle});
        return error.SourceContract;
    }
}

const host = @embedFile("../../native/qwen4_metal.zig");
const native_host = @embedFile("native_host.zig");
const exl3 = @embedFile("metal_exl3.zig");
const gpu_src = @embedFile("metal_gpu.zig");
const gdn_src = @embedFile("metal_gdn.zig");
const attention_src = @embedFile("metal_attention.zig");
const draw_src = @embedFile("metal_draw.zig");
const fast_src = @embedFile("metal_gpu_fast.zig");
const draft_src = @embedFile("metal_dflash2_kernels.zig");

test "Qwen4 Metal 4 exactness: the Metal owner applies the guard after load, to the drawer and to the drafter" {
    try has(host, "        p.inexact = try X.inexact();\n        const device = try M.Device.init();");
    try has(host, "            const inexact = try X.inexact();\n            var g = try G.load(a, b, c, problem, .hf);\n            if (!inexact) X.exact(&g);\n");
    try has(host, "        errdefer d.deinitDrained();\n        if (!p.inexact) X.exactDraw(&d);\n");
    try has(host, "        const k = try DraftKernels.load(a, &p.storage);\n        if (!p.inexact) X.exactDraft(k);\n");
    try has(host, "        if (!p.metal4Inexact()) return 0;\n        return F.metal_dflash2_nax.headBudgetBytes(");
    try has(host, "        return X.allowed(p.isMetal4(), p.inexact);");
    try t.expectEqual(@as(usize, 1), count(host, "G.load("));
    try t.expectEqual(@as(usize, 1), count(host, "Drawer.load("));
    try t.expectEqual(@as(usize, 1), count(host, "DraftKernels.load("));
}

test "Qwen4 Metal 4 exactness: wide EXL3 prompt windows and tensor-unit experts need the opt-in" {
    try has(native_host, "const metal4_inexact = if (@hasDecl(P, \"metal4Inexact\")) platform.metal4Inexact() else false;");
    try has(native_host, "const wide_prefill = (comptime E.Gpu.kind == .metal) and metal4_inexact and c.experts > 0 and c.quant.mode == .exl3 and !uses_tfp6;");
    try t.expectEqual(@as(usize, 0), count(native_host, "isMetal4"));
    try t.expectEqual(@as(usize, 1), count(native_host, "const prefill_candidates: []const usize = if (wide_prefill) metal_pw[pw_start..] else &.{0};"));
    try has(exl3, "const metal4 = (comptime NaxMoe != void and @hasDecl(M.Queue, \"isMetal4\")) and g.backend.queue.isMetal4();");
    try has(exl3, "const use_nax = metal4 and try X.inexact() and c.experts > 0;");
    try t.expectEqual(@as(usize, 1), count(exl3, "NaxMoe.load("));
}

test "Qwen4 Metal 4 exactness: a TFQ or BF16 prompt runs 16-row chunks on either queue; only EXL3 widens" {
    const admission = @embedFile("native_admission.zig");
    try has(admission, "pub const serving_window: usize = 16;");
    try has(admission, "return if (o.prefill_window > 0) @min(o.prefill_window, o.capacity) else o.window;");
    try has(native_host, "c.quant.mode == .exl3 and !uses_tfp6;");
}

test "Qwen4 Metal 4 exactness: every released kernel is one the pinned load takes only on Metal 4" {
    try has(gpu_src, "            if (comptime Bf16 != void) if (metal4) {\n                out.bf16 = try Bf16.load(b.device, true);");
    try has(gpu_src, "out.gdn = try Gdn.loadMetal4(b.device, text, c.key_heads, c.value_heads, if (c.gate == .silu) .silu else .sigmoid, metal4);");
    try has(gpu_src, "out.attention = try Attention.loadMetal4(a, b.device, g, metal4);");
    try has(gpu_src, "        bf16: ?Bf16 = null,\n");
    try has(gpu_src, "        pre_normed: ?M.Buffer = null,\n        pre_normed_rows: usize = 0,\n");
    inline for (X.attention_fields) |f| try has(attention_src, "        " ++ f ++ ": ?metal.Pipeline = null,\n");
    try has(attention_src, "            if (metal4) if (comptime @hasDecl(metal.Device, \"tensorUnits\")");
    try has(gdn_src, "        chunk_nax: ?ChunkNax = null,\n");
    inline for (X.gdn_fields[1..]) |f| try has(gdn_src, "        " ++ f ++ ": ?metal.Pipeline = null,\n");
    try has(gdn_src, "            if (control == .production and metal4) if (comptime @hasDecl(metal.Device, \"tensorUnits\")) if (device.tensorUnits()) {");
    try has(gdn_src, "                if (!metal4 or !device.tensorUnits()) return null;");
    try has(draw_src, "                const metal4 = if (has_m4) b.queue.isMetal4() and b.device.tensorUnits() else false;");
    try has(draw_src, "                                    out.pipes[3] = p1;\n                                    out.pipes[4] = p2;");
    try has(draft_src, "if (b.queue.isMetal4()) Q.load(a, b) catch null else null");
}

test "Qwen4 Metal 4 exactness: with the kernels released every caller takes its Metal 3 path" {
    // each fast helper tests the queue and then g.bf16, returning false (the scalar path) when it is null
    try t.expectEqual(count(fast_src, "    if (!enabled(g)) return false;\n"), count(fast_src, "if (g.bf16) |*f| f else return false;"));
    try t.expectEqual(@as(usize, 7), count(fast_src, "if (g.bf16) |*f| f else return false;"));
    try has(gpu_src, "            if (!isMetal4(g.backend)) return false;\n            if (g.gdn) |*k| return k.supportsLastOnly();");
    try has(gdn_src, "            return self.fast_step != null and self.fast_norm != null;");
    try has(gdn_src, "const max_rows: usize = if (last_only and self.control == .production) 8192 else 16;");
    try has(draw_src, "if (!active and d.pipes[3] != null and d.pipes[4] != null and");
}

test "Qwen4 Metal 4 exactness: census of queue and tensor-unit tests in the Metal files" {
    const Row = struct { name: []const u8, text: []const u8, metal4: usize, units: usize };
    // a new test in one of these files changes its count and must be added to the guard or shown queue-independent
    const rows = [_]Row{
        .{ .name = "metal_gpu.zig", .text = gpu_src, .metal4 = 1, .units = 2 },
        .{ .name = "metal_gpu_fast.zig", .text = fast_src, .metal4 = 1, .units = 1 },
        .{ .name = "metal_gdn.zig", .text = gdn_src, .metal4 = 0, .units = 2 },
        .{ .name = "metal_attention.zig", .text = attention_src, .metal4 = 0, .units = 1 },
        .{ .name = "metal_bf16.zig", .text = @embedFile("metal_bf16.zig"), .metal4 = 0, .units = 1 },
        .{ .name = "metal_draw.zig", .text = draw_src, .metal4 = 1, .units = 1 },
        .{ .name = "metal_exl3.zig", .text = exl3, .metal4 = 1, .units = 0 },
        .{ .name = "metal_exl3_nax.zig", .text = @embedFile("metal_exl3_nax.zig"), .metal4 = 1, .units = 0 },
        .{ .name = "metal_exl3_nax_r1.zig", .text = @embedFile("metal_exl3_nax_r1.zig"), .metal4 = 0, .units = 1 },
        .{ .name = "metal_dflash2_kernels.zig", .text = draft_src, .metal4 = 1, .units = 0 },
        .{ .name = "metal_dflash2_nax.zig", .text = @embedFile("metal_dflash2_nax.zig"), .metal4 = 0, .units = 1 },
        .{ .name = "metal_tfq6.zig", .text = @embedFile("metal_tfq6.zig"), .metal4 = 0, .units = 3 },
        .{ .name = "native_host.zig", .text = native_host, .metal4 = 0, .units = 0 },
        .{ .name = "qwen4_metal.zig", .text = host, .metal4 = 2, .units = 1 },
    };
    for (rows) |r| {
        const m4 = count(r.text, "isMetal4()");
        const units = count(r.text, "tensorUnits()");
        if (m4 != r.metal4 or units != r.units) std.debug.print("{s}: isMetal4() {d}, tensorUnits() {d}\n", .{ r.name, m4, units });
        try t.expectEqual(r.metal4, m4);
        try t.expectEqual(r.units, units);
    }
    // TFQ expert blocks follow tensor units alone, so they are the same on a Metal 3 and a Metal 4 queue
    try t.expectEqual(@as(usize, 0), count(@embedFile("metal_tfq6.zig"), "isMetal4"));
}
