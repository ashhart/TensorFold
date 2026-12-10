//! Real CUDA execution of the production late MTP rollback path on Qwen4 geometry.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const flash = @import("flashnext");

const qwen4 = flash.qwen4_contract;
const shape = qwen4.shape;
const prompt = qwen4.prompt;
const mtp = qwen4.mtp;
const ops_mod = qwen4.mtp;
const gdn = qwen4.gdn;
const wt = qwen4.weights;
const sizes = qwen4.sizes;
const page = qwen4.pages;
const snap = qwen4.snap;
const Heads = qwen4.Heads;

const LayerInputs = struct {
    hist: []u16,
    proj: []u16,
};

fn makeWords(a: std.mem.Allocator, n: usize, start: u16) ![]u16 {
    const words = try a.alloc(u16, n);
    for (words, 0..) |*word, i| word.* = start +% @as(u16, @truncate(i));
    return words;
}

fn uploadWords(gpu: check.Gpu, words: []const u16) !cuda.DeviceBuffer {
    return cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(words));
}

fn expectedShift(out: []u16, hist: []const u16, rows: []const u16, stride: usize, taps: usize, width: usize, keep: usize) void {
    for (0..taps) |row| {
        const source_row = row + keep;
        for (0..width) |column| {
            out[row * width + column] = if (source_row < taps)
                hist[source_row * width + column]
            else
                rows[(source_row - taps) * stride + column];
        }
    }
}

fn expectBuffer(gpu: check.Gpu, buffer: cuda.DeviceBuffer, expected: []const u16) !void {
    const actual = try gpu.gpa.alloc(u8, expected.len * 2);
    defer gpu.gpa.free(actual);
    try buffer.download(0, actual);
    if (!std.mem.eql(u8, actual, std.mem.sliceAsBytes(expected))) return error.RollbackBytesDiffer;
}

fn buffers(gpu: check.Gpu, count: usize, bytes: usize) ![]cuda.DeviceBuffer {
    const out = try gpu.gpa.alloc(cuda.DeviceBuffer, count);
    const empty: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = 0, .len = 0, .borrowed = true };
    @memset(out, empty);
    errdefer {
        for (out) |*buffer| buffer.free();
        gpu.gpa.free(out);
    }
    for (out) |*buffer| buffer.* = try cuda.DeviceBuffer.alloc(gpu.d, bytes);
    return out;
}

fn newPagedSeq(gpu: check.Gpu, stream: cuda.Stream, cap: usize, page_tokens: usize) !prompt.Seq {
    var seq: prompt.Seq = .{
        .stream = stream,
        .heads = .full,
        .conv = &.{},
        .state = &.{},
        .kc = &.{},
        .vc = &.{},
        .ikc = &.{},
        .pooled = &.{},
        .paged = try page.testPages(gpu.gpa, gpu.d, stream, cap, page_tokens),
        .tail = .{ .d = gpu.d, .ptr = 0, .len = 0, .borrowed = true },
        .history = .{ 30, 31 },
        .fed = 0,
        .logits = &.{},
        .cap = cap,
    };
    errdefer seq.deinit(gpu.gpa);
    seq.conv = try buffers(gpu, shape.linear_n, sizes.convBytes(.full));
    seq.state = try buffers(gpu, shape.linear_n, sizes.stateBytes(.full));
    seq.kc = try seq.paged.?.views(gpu.gpa, gpu.d, .key);
    seq.vc = try seq.paged.?.views(gpu.gpa, gpu.d, .value);
    seq.ikc = try seq.paged.?.views(gpu.gpa, gpu.d, .index);
    seq.pooled = try seq.paged.?.views(gpu.gpa, gpu.d, .pooled);
    seq.tail = try cuda.DeviceBuffer.alloc(gpu.d, wt.ple_tail_n * wt.wide * 2);
    seq.logits = try gpu.gpa.alloc(u8, wt.vocab * 2);
    return seq;
}

fn writeBytes(bytes_: []u8, offset: usize, len: usize, seed: usize) void {
    for (bytes_[offset..][0..len], 0..) |*v, i| v.* = @truncate(seed + i * 13);
}

fn fillPagedPrefix(seq: *prompt.Seq, host: []u8, at: usize, seed: usize) void {
    const paged = seq.paged.?;
    const page_bytes = page.pageBytesOf(paged.tokens, paged.layers);
    for (0..wt.attn_n) |layer| {
        for ([_]page.Part{ .key, .value, .index }) |part| {
            const row_bytes = page.rowBytes(part);
            const part_seed = @as(usize, @intCast(@backingInt(part))) * 17;
            for (0..at) |row| {
                const logical_page = row / page.rows(part, paged.tokens);
                const physical_page: usize = @intCast(paged.ids[logical_page]);
                const offset = physical_page * page_bytes + page.offset(paged.tokens, layer, part) +
                    row % page.rows(part, paged.tokens) * row_bytes;
                writeBytes(host, offset, row_bytes, seed + layer * 101 + part_seed + row);
            }
        }
        const pooled_row = page.rowBytes(.pooled);
        for (0..at / wt.index_ratio) |row| {
            const logical_page = row / page.rows(.pooled, paged.tokens);
            const physical_page: usize = @intCast(paged.ids[logical_page]);
            const offset = physical_page * page_bytes + page.offset(paged.tokens, layer, .pooled) +
                row % page.rows(.pooled, paged.tokens) * pooled_row;
            writeBytes(host, offset, pooled_row, seed + layer * 101 + 71 + row);
        }
    }
}

fn fillBuffer(buffer: cuda.DeviceBuffer, gpu: check.Gpu, seed: usize, active: usize) !void {
    const host = try gpu.gpa.alloc(u8, buffer.len);
    defer gpu.gpa.free(host);
    @memset(host, 0xe7);
    writeBytes(host, 0, @min(active, host.len), seed);
    try buffer.upload(0, host);
}

fn expectSameBuffer(gpu: check.Gpu, a: cuda.DeviceBuffer, b: cuda.DeviceBuffer) !void {
    if (a.len != b.len) return error.RestoredBufferLengthDiffers;
    const left = try gpu.gpa.alloc(u8, a.len);
    defer gpu.gpa.free(left);
    const right = try gpu.gpa.alloc(u8, b.len);
    defer gpu.gpa.free(right);
    try a.download(0, left);
    try b.download(0, right);
    if (!std.mem.eql(u8, left, right)) return error.RestoredBufferBytesDiffer;
}

fn expectSamePrefix(gpu: check.Gpu, a: cuda.DeviceBuffer, b: cuda.DeviceBuffer, len: usize) !void {
    if (len > a.len or len > b.len) return error.RestoredPrefixExceedsBuffer;
    const left = try gpu.gpa.alloc(u8, len);
    defer gpu.gpa.free(left);
    const right = try gpu.gpa.alloc(u8, len);
    defer gpu.gpa.free(right);
    try a.download(0, left);
    try b.download(0, right);
    if (!std.mem.eql(u8, left, right)) return error.RestoredBufferBytesDiffer;
}

fn expectPagedPart(
    source_host: []const u8,
    restored_host: []const u8,
    source: *const prompt.Seq,
    restored: *const prompt.Seq,
    part: page.Part,
    rows: usize,
) !void {
    const src = source.paged.?;
    const dst = restored.paged.?;
    const row_bytes = page.rowBytes(part);
    for (0..wt.attn_n) |layer| for (0..rows) |row| {
        const src_at: usize = @intCast(src.rowAt(layer, part, row) - src.base);
        const dst_at: usize = @intCast(dst.rowAt(layer, part, row) - dst.base);
        if (!std.mem.eql(u8, source_host[src_at..][0..row_bytes], restored_host[dst_at..][0..row_bytes]))
            return error.RestoredLogicalPageRowDiffers;
    };
}

fn persistentPrefixRestoreAt(gpu: check.Gpu, stream: cuda.Stream, mark: usize) !void {
    const a = gpu.gpa;
    const cap: usize = 2112;
    const page_tokens: usize = 128;
    const page_bytes = try page.checkedLayout(cap, page_tokens);
    var source = try newPagedSeq(gpu, stream, cap, page_tokens);
    defer source.deinit(a);
    var restored = try newPagedSeq(gpu, stream, cap, page_tokens);
    defer restored.deinit(a);

    // The second lane maps logical pages to a different nonsequential physical order.
    if (restored.paged) |*paged| {
        for (paged.ids, 0..) |*id, logical| id.* = @intCast((logical * 5 + 1) % page_bytes.pages);
        try paged.table.upload(0, std.mem.sliceAsBytes(paged.ids));
    } else return error.ExpectedPagedSequence;

    source.fed = mark;
    source.history = .{ 41, 42 };
    const source_arena = try a.alloc(u8, page_bytes.arena);
    defer a.free(source_arena);
    @memset(source_arena, 0x31);
    fillPagedPrefix(&source, source_arena, mark, 0x2100);
    try source.paged.?.arena.?.upload(0, source_arena);
    for (source.conv, 0..) |buffer, layer| try fillBuffer(buffer, gpu, 0x1000 + layer * 29, buffer.len);
    for (source.state, 0..) |buffer, layer| try fillBuffer(buffer, gpu, 0x3000 + layer * 37, buffer.len);
    try fillBuffer(source.tail, gpu, 0x5000, source.tail.len);

    const restored_arena = try a.alloc(u8, page_bytes.arena);
    defer a.free(restored_arena);
    @memset(restored_arena, 0xe7);
    try restored.paged.?.arena.?.upload(0, restored_arena);

    var source_head = try mtp.Draft.init(a, @constCast(gpu.d), stream, cap, 64, 4, .full);
    defer source_head.deinit();
    var restored_head = try mtp.Draft.init(a, @constCast(gpu.d), stream, cap, 64, 4, .full);
    defer restored_head.deinit();
    source_head.len = mark;
    for ([_]*cuda.DeviceBuffer{ &source_head.kc, &source_head.vc, &source_head.ikc, &source_head.pooled }, 0..) |buffer, index| {
        try fillBuffer(buffer.*, gpu, 0x7000 + index * 0x1111, buffer.len);
    }

    const saved = try snap.save(a, gpu.d, stream, &source, &source_head);
    defer snap.drop(a, stream, saved);
    try snap.restore(stream, &restored, &restored_head, saved);
    const history_differs = restored.history[0] != source.history[0] or
        restored.history[1] != source.history[1];
    if (restored.fed != mark or history_differs or restored_head.len != mark)
        return error.PersistentRestoreMetadataDiffers;

    for (source.conv, restored.conv) |left, right| try expectSameBuffer(gpu, left, right);
    for (source.state, restored.state) |left, right| try expectSameBuffer(gpu, left, right);
    try expectSameBuffer(gpu, source.tail, restored.tail);
    const src_cache = try a.alloc(u8, page_bytes.arena);
    defer a.free(src_cache);
    const dst_cache = try a.alloc(u8, page_bytes.arena);
    defer a.free(dst_cache);
    try source.paged.?.arena.?.download(0, src_cache);
    try restored.paged.?.arena.?.download(0, dst_cache);
    for ([_]page.Part{ .key, .value, .index }) |part| try expectPagedPart(src_cache, dst_cache, &source, &restored, part, mark);
    try expectPagedPart(src_cache, dst_cache, &source, &restored, .pooled, mark / wt.index_ratio);
    try expectSamePrefix(gpu, source_head.kc, restored_head.kc, mark * Heads.full.kvRow());
    try expectSamePrefix(gpu, source_head.vc, restored_head.vc, mark * Heads.full.kvRow());
    try expectSamePrefix(gpu, source_head.ikc, restored_head.ikc, mark * shape.index_dim * 2);
    try expectSamePrefix(gpu, source_head.pooled, restored_head.pooled, mark / wt.index_ratio * wt.qsa_pooled_row_bytes);
    std.debug.print(
        "Persistent QSA prefix restore: real CUDA snapshot save/restore at {d}, nonsequential page remap, target raw/pooled and MTP cache bytes exact\n",
        .{mark},
    );
}

fn persistentPrefixRestore(gpu: check.Gpu, stream: cuda.Stream) !void {
    // Exercise both sides of the first sparse-selection transition: 512 and 513 pooled rows.
    try persistentPrefixRestoreAt(gpu, stream, 2051);
    try persistentPrefixRestoreAt(gpu, stream, 2052);
}

pub fn run(gpu: check.Gpu) !void {
    if (!cuda.kernels.available) return error.BuiltWithoutKernels;
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    var module = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch);
    defer module.unload();

    const late_roll = try module.function("fn_late_roll");
    const alloc = gpu.gpa;
    const layout = mtp.Draft.Layout.of(.full);
    const taps = gdn.taps - 1;
    const width = gdn.conv_dim;
    // A draft with a pending-row log stores only the packed convolution channels.
    const stride = gdn.conv_dim;
    const keep_rows: usize = 2;
    if (layout.conv != sizes.convBytes(.full)) return error.BadConvCacheGeometry;

    const conv = try alloc.alloc(cuda.DeviceBuffer, shape.linear_n);
    defer {
        for (conv) |*buffer| buffer.free();
        alloc.free(conv);
    }
    const hist_dev = try alloc.alloc(cuda.DeviceBuffer, shape.linear_n);
    defer {
        for (hist_dev) |*buffer| buffer.free();
        alloc.free(hist_dev);
    }
    const proj_dev = try alloc.alloc(cuda.DeviceBuffer, shape.linear_n);
    defer {
        for (proj_dev) |*buffer| buffer.free();
        alloc.free(proj_dev);
    }
    const inputs = try alloc.alloc(LayerInputs, shape.linear_n);
    defer {
        for (inputs) |item| {
            alloc.free(item.hist);
            alloc.free(item.proj);
        }
        alloc.free(inputs);
    }

    var engine: prompt.Engine = undefined;
    engine.gpa = alloc;
    engine.stream = &stream;
    engine.round_graph = .{};
    engine.loop = null;
    engine.n_layers = shape.layers;
    engine.batch_s = .{ .cap = 1 };
    engine.batch_k.pdl = false;
    engine.batch_k.gdn = undefined;
    engine.batch_k.gdn_h8 = undefined;
    engine.batch_k.late_roll = late_roll;
    for (&engine.layers, 0..) |*layer, index| {
        layer.linear = index % 4 != 3;
        layer.heads = .full;
    }

    const saved_words = try makeWords(alloc, layout.saved / 2, 20_000);
    defer alloc.free(saved_words);
    const tail_hist_at = layout.tail_at / 2;
    const nrow_at = layout.nrow_at / 2;
    const tail_hist_words = wt.ple_tail_n * wt.wide;
    const tail_rows_words = layout.rows * wt.wide;
    for (0..tail_hist_words) |index| saved_words[tail_hist_at + index] = 30_000 +% @as(u16, @truncate(index));
    for (0..tail_rows_words) |index| saved_words[nrow_at + index] = 40_000 +% @as(u16, @truncate(index));
    var saved = try uploadWords(gpu, saved_words);
    defer saved.free();

    const tail_initial = try makeWords(alloc, tail_hist_words, 50_000);
    defer alloc.free(tail_initial);
    var tail = try uploadWords(gpu, tail_initial);
    defer tail.free();

    const seq_conv = conv;
    var keep_index: usize = 0;
    var model_layer: usize = 0;
    while (model_layer < shape.layers) : (model_layer += 1) {
        if (model_layer % 4 == 3) continue;
        inputs[keep_index].hist = try makeWords(alloc, layout.conv / 2, @intCast(1000 + keep_index * 100));
        inputs[keep_index].proj = try makeWords(alloc, layout.rows * stride, @intCast(10_000 + keep_index * 1000));
        const initial_conv = try makeWords(alloc, layout.conv / 2, 60_000);
        defer alloc.free(initial_conv);
        seq_conv[keep_index] = try uploadWords(gpu, initial_conv);
        hist_dev[keep_index] = try uploadWords(gpu, inputs[keep_index].hist);
        proj_dev[keep_index] = try uploadWords(gpu, inputs[keep_index].proj);
        keep_index += 1;
    }
    if (keep_index != shape.linear_n) return error.BadQwen4LinearLayerCount;

    const expected_tail = try alloc.alloc(u16, tail_hist_words);
    defer alloc.free(expected_tail);
    expectedShift(
        expected_tail,
        saved_words[tail_hist_at..][0..tail_hist_words],
        saved_words[nrow_at..][0..tail_rows_words],
        wt.wide,
        wt.ple_tail_n,
        wt.wide,
        keep_rows,
    );

    var seq: prompt.Seq = .{
        .heads = .full,
        .conv = seq_conv,
        .state = &.{},
        .kc = &.{},
        .vc = &.{},
        .ikc = &.{},
        .pooled = &.{},
        .tail = tail,
        .history = .{ 30, 31 },
        .fed = 2056,
        .logits = &.{},
        .cap = 4096,
    };

    var draft: mtp.Draft = undefined;
    draft.gpa = alloc;
    draft.cap = 4096;
    draft.layout = layout;
    draft.saved = saved;
    draft.saved_tail = saved.ptr + layout.tail_at;
    draft.saved_nrow = saved.ptr + layout.nrow_at;
    draft.loop = null;
    draft.log = try cuda.DeviceBuffer.alloc(gpu.d, 4);
    defer draft.log.?.free();
    draft.keep = .{};
    for (0..shape.layers) |index| if (index % 4 != 3) {
        const layer_index = index - index / 4;
        draft.keep.layers[index].hist = hist_dev[layer_index].ptr;
        draft.keep.layers[index].proj = proj_dev[layer_index].ptr;
    };
    draft.open = true;
    draft.rows = 7;
    draft.fed0 = 2049;
    draft.history = .{ 30, 31 };
    draft.ids[0..7].* = .{ 41, 42, 43, 44, 45, 46, 47 };
    draft.pending = 0;
    draft.log_first = 0;

    var head: mtp.Head = undefined;
    const Tri = struct {};
    const Ops = ops_mod.Ops(Tri);
    const ops: Ops = .{ .e = &engine, .tri = .{}, .h = &head };
    try ops.rollback(&seq, &draft, keep_rows);
    try stream.synchronize();

    if (seq.fed != 2051 or seq.history[0] != 41 or seq.history[1] != 42 or
        draft.rows != keep_rows or draft.open or draft.pending != 2)
    {
        return error.RollbackMetadataDiffers;
    }
    try expectBuffer(gpu, tail, expected_tail);

    var layer_index: usize = 0;
    while (layer_index < shape.linear_n) : (layer_index += 1) {
        const hist = inputs[layer_index].hist;
        const proj = inputs[layer_index].proj;
        const expected = try alloc.alloc(u16, layout.conv / 2);
        defer alloc.free(expected);
        expectedShift(expected, hist, proj, stride, taps, width, keep_rows);
        try expectBuffer(gpu, conv[layer_index], expected);
    }

    try persistentPrefixRestore(gpu, stream);

    std.debug.print(
        "Qwen4 late MTP rollback: real CUDA fn_late_roll, accepted rows={d}, restored position={d}, linear caches={d}, tail bytes and conv bytes exact\n",
        .{ keep_rows, seq.fed, shape.linear_n },
    );
}
