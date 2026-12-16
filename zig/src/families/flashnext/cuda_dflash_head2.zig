//! Thor (sm_110a) 2-bit draft-only lm_head Stage-1 + top-64 exact BF16 rescore + GPU chain selector.
//! Target verification still uses the exact Head2/BF16 lm_head, so target output is 100.00% bit-exact.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const q35 = @import("qwen35");

pub const max_rows: usize = 512;
pub const max_streams: usize = q35.draft.frame.max_streams;
const stage1_m8_ctas: usize = 100;
const stage1_m16_ctas: usize = 80;
const max_parts_per_row: usize = stage1_m8_ctas * 4 * 16; // 6400
const tail_col0: usize = 248032; // exact multiple of 32 (7751 * 32); covers Qwen4 special tokens [248032..248320)

pub const SelectRule = extern struct {
    seed: u64,
    pos0: u64,
    inv_t: f32,
    sampled: u32,
};

pub const AbsorbDevArgs = extern struct {
    tap_ring: u64,
    ctx_ring: u64,
    start: i64,
    has_rows: i32,
    _pad: i32 = 0,
    rows: [16]i32 = @splat(0),
};

pub const Head2Bit = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    mod: cuda.Module,
    pack_fn: cuda.Function,
    quant_fn: cuda.Function,
    stage1_m8_fn: cuda.Function,
    stage1_m16_fn: cuda.Function,
    rescore_fn: cuda.Function,
    select_fn: cuda.Function,
    gather_dev_fn: cuda.Function,
    norm_rope_dev_fn: cuda.Function,
    ring_put_dev_fn: cuda.Function,
    absorb_dev: cuda.DeviceBuffer,
    absorb_pin: cuda.HostBuffer,
    absorb_slot: usize = 0,
    planes: cuda.DeviceBuffer,
    scales: cuda.DeviceBuffer,
    rs: cuda.DeviceBuffer,
    bf16_head: u64,
    head_scale: f32,
    x_q: cuda.DeviceBuffer,
    x_sc: cuda.DeviceBuffer,
    part_v: cuda.DeviceBuffer,
    part_i: cuda.DeviceBuffer,
    // Optional GPU chain selector state (eliminates 254 MB host codebook cache misses per round).
    gpu_select: bool = false,
    pred_cb: cuda.DeviceBuffer = undefined,
    succ_cb: cuda.DeviceBuffer = undefined,
    rules_dev: cuda.DeviceBuffer = undefined,
    held_dev: cuda.DeviceBuffer = undefined,
    rules_pin: cuda.HostBuffer = undefined,
    held_pin: cuda.HostBuffer = undefined,

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        stream: cuda.Stream,
        raw_bf16: []const u8,
        bf16_head: u64,
        head_scale: f32,
        vocab: usize,
        dims: usize,
    ) !*Head2Bit {
        if (vocab % 32 != 0 or dims % 128 != 0 or raw_bf16.len != vocab * dims * 2) return error.UnsupportedDrafterFormat;
        const h = try gpa.create(Head2Bit);
        errdefer gpa.destroy(h);
        var mod = try cuda.Module.load(d, cuda.kernels.thor_lane);
        errdefer mod.unload();
        const pack_fn = try mod.function("tf_q35d_pack_head2");
        const quant_fn = try mod.function("tf_q35d_quant_groups_e4m3_64");
        const stage1_m8_fn = try mod.function("tf_q35d_head2bit_stage1_m8");
        const stage1_m16_fn = try mod.function("tf_q35d_head2bit_stage1_m16");
        const rescore_fn = try mod.function("tf_q35d_head2bit_rescore");
        const select_fn = try mod.function("tf_q35d_select_chain");
        const gather_dev_fn = try mod.function("tf_q35d_gather_dev");
        const norm_rope_dev_fn = try mod.function("tf_q35d_norm_rope_dev");
        const ring_put_dev_fn = try mod.function("tf_q35d_ring_put_dev");

        const nb = vocab / 32;
        const kc = dims / 128;
        var absorb_dev = try cuda.DeviceBuffer.alloc(d, @sizeOf(AbsorbDevArgs));
        errdefer absorb_dev.free();
        var absorb_pin = try cuda.HostBuffer.alloc(d, 64 * @sizeOf(AbsorbDevArgs));
        errdefer absorb_pin.free();
        var planes = try cuda.DeviceBuffer.alloc(d, nb * kc * 64 * 16);
        errdefer planes.free();
        var scales = try cuda.DeviceBuffer.alloc(d, nb * kc * 8 * 8);
        errdefer scales.free();
        var rs = try cuda.DeviceBuffer.alloc(d, vocab * 4);
        errdefer rs.free();
        var x_q = try cuda.DeviceBuffer.alloc(d, max_rows * dims);
        errdefer x_q.free();
        var x_sc = try cuda.DeviceBuffer.alloc(d, max_rows * (dims / 64) * 4);
        errdefer x_sc.free();
        var part_v = try cuda.DeviceBuffer.alloc(d, max_rows * max_parts_per_row * 4);
        errdefer part_v.free();
        var part_i = try cuda.DeviceBuffer.alloc(d, max_rows * max_parts_per_row * 4);
        errdefer part_i.free();

        // Pack BF16 lm_head.weight on GPU in 16,384-row chunks (~64 MB temp staging, ~70 ms total).
        const chunk_rows: usize = 16384;
        var stage = try cuda.DeviceBuffer.alloc(d, chunk_rows * dims * 2);
        defer stage.free();
        var row0: usize = 0;
        while (row0 < vocab) {
            const n = @min(chunk_rows, vocab - row0);
            const byte_off = row0 * dims * 2;
            try stage.upload(0, raw_bf16[byte_off..][0 .. n * dims * 2]);
            var a: cuda.Args = .{};
            a.add(stage.ptr);
            a.add(@as(c_int, @intCast(n)));
            a.add(@as(c_int, @intCast(dims)));
            a.add(planes.ptr);
            a.add(scales.ptr);
            a.add(rs.ptr);
            a.add(@as(c_int, @intCast(row0 / 32)));
            try cuda.launch.launch(pack_fn, .{ .grid = .{ .x = @intCast((n + 31) / 32) }, .block = .{ .x = 32 } }, stream, &a);
            try stream.synchronize();
            row0 += n;
        }

        h.* = .{
            .gpa = gpa,
            .d = d,
            .mod = mod,
            .pack_fn = pack_fn,
            .quant_fn = quant_fn,
            .stage1_m8_fn = stage1_m8_fn,
            .stage1_m16_fn = stage1_m16_fn,
            .rescore_fn = rescore_fn,
            .select_fn = select_fn,
            .gather_dev_fn = gather_dev_fn,
            .norm_rope_dev_fn = norm_rope_dev_fn,
            .ring_put_dev_fn = ring_put_dev_fn,
            .absorb_dev = absorb_dev,
            .absorb_pin = absorb_pin,
            .planes = planes,
            .scales = scales,
            .rs = rs,
            .bf16_head = bf16_head,
            .head_scale = head_scale,
            .x_q = x_q,
            .x_sc = x_sc,
            .part_v = part_v,
            .part_i = part_i,
        };
        std.log.info("flashnext(thor): 2-bit draft lm_head packed on GPU ({d} MB planes+scales+rs)", .{(planes.len + scales.len + rs.len) >> 20});
        return h;
    }

    pub fn enableGpuSelect(h: *Head2Bit, pred_host: []const u16, succ_host: []const u16) !void {
        if (h.gpu_select or pred_host.len == 0 or succ_host.len == 0) return;
        var pred_cb = try cuda.DeviceBuffer.fromHost(h.d, std.mem.sliceAsBytes(pred_host));
        errdefer pred_cb.free();
        var succ_cb = try cuda.DeviceBuffer.fromHost(h.d, std.mem.sliceAsBytes(succ_host));
        errdefer succ_cb.free();
        var rules_dev = try cuda.DeviceBuffer.alloc(h.d, max_streams * @sizeOf(SelectRule));
        errdefer rules_dev.free();
        var held_dev = try cuda.DeviceBuffer.alloc(h.d, max_rows * 4);
        errdefer held_dev.free();
        var rules_pin = try cuda.HostBuffer.alloc(h.d, max_streams * @sizeOf(SelectRule));
        errdefer rules_pin.free();
        var held_pin = try cuda.HostBuffer.alloc(h.d, max_rows * 4);
        errdefer held_pin.free();
        h.pred_cb = pred_cb;
        h.succ_cb = succ_cb;
        h.rules_dev = rules_dev;
        h.held_dev = held_dev;
        h.rules_pin = rules_pin;
        h.held_pin = held_pin;
        h.gpu_select = true;
    }

    pub fn deinit(h: *Head2Bit) void {
        if (h.gpu_select) {
            h.held_pin.free();
            h.rules_pin.free();
            h.held_dev.free();
            h.rules_dev.free();
            h.succ_cb.free();
            h.pred_cb.free();
        }
        h.part_i.free();
        h.part_v.free();
        h.x_sc.free();
        h.x_q.free();
        h.rs.free();
        h.scales.free();
        h.planes.free();
        h.absorb_pin.free();
        h.absorb_dev.free();
        h.mod.unload();
        h.gpa.destroy(h);
    }

    pub fn stageAbsorb(h: *Head2Bit, stream: cuda.Stream, tap_ring: u64, ctx_ring: u64, start: u64, rs: ?[]const u32) !void {
        const slot = h.absorb_slot & 63;
        h.absorb_slot +%= 1;
        const off = slot * @sizeOf(AbsorbDevArgs);
        const dst: *AbsorbDevArgs = @ptrCast(@alignCast(h.absorb_pin.bytes.ptr + off));
        dst.* = .{ .tap_ring = tap_ring, .ctx_ring = ctx_ring, .start = @intCast(start), .has_rows = @intFromBool(rs != null) };
        if (rs) |list| {
            for (list, 0..) |r, i| dst.rows[i] = @intCast(r);
        }
        try h.d.check(h.d.api.cuMemcpyHtoDAsync_v2(h.absorb_dev.ptr, h.absorb_pin.bytes.ptr + off, @sizeOf(AbsorbDevArgs), stream.handle), "cuMemcpyHtoDAsync");
    }

    /// Quantize x -> 2-bit Stage-1 -> Top-64 exact BF16 rescore -> write global IDs + exact logits into out_words.
    pub fn projectTopk(
        h: *const Head2Bit,
        stream: cuda.Stream,
        x: u64,
        rows: usize,
        dims: usize,
        vocab: usize,
        narrow_only: bool,
        shortlist_n: usize,
        topk: usize,
        out_words: u64,
    ) !void {
        if (rows == 0 or rows > max_rows) return error.BadDraftFrame;
        {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(h.x_q.ptr);
            a.add(h.x_sc.ptr);
            a.add(@as(c_int, @intCast(rows)));
            a.add(@as(c_int, @intCast(dims)));
            try cuda.launch.launch(h.quant_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
        }

        const use_short = narrow_only and shortlist_n < tail_col0 and vocab >= tail_col0;
        const first_blocks: usize = if (use_short) (shortlist_n / 32) else (vocab / 32);
        const tail_block0: usize = if (use_short) (tail_col0 / 32) else 0;
        const tail_blocks: usize = if (use_short) ((vocab - tail_col0) / 32) else 0;

        const n_parts: usize = if (rows <= 8) (stage1_m8_ctas * 4 * 16) else (stage1_m16_ctas * 4 * 16);
        if (rows <= 8) {
            var a: cuda.Args = .{};
            a.add(h.x_q.ptr);
            a.add(h.x_sc.ptr);
            a.add(h.planes.ptr);
            a.add(h.scales.ptr);
            a.add(h.rs.ptr);
            a.add(h.part_v.ptr);
            a.add(h.part_i.ptr);
            a.add(@as(c_int, @intCast(rows)));
            a.add(@as(c_int, @intCast(dims)));
            a.add(@as(c_int, @intCast(first_blocks)));
            a.add(@as(c_int, @intCast(tail_blocks)));
            a.add(@as(c_int, @intCast(tail_block0)));
            a.add(@as(c_int, @intCast(vocab)));
            try cuda.launch.launch(h.stage1_m8_fn, .{ .grid = .{ .x = @intCast(stage1_m8_ctas) }, .block = .{ .x = 128 } }, stream, &a);
        } else {
            var m_off: usize = 0;
            while (m_off < rows) {
                const chunk = @min(16, rows - m_off);
                var a: cuda.Args = .{};
                a.add(h.x_q.ptr + m_off * dims);
                a.add(h.x_sc.ptr + m_off * (dims / 64) * 4);
                a.add(h.planes.ptr);
                a.add(h.scales.ptr);
                a.add(h.rs.ptr);
                a.add(h.part_v.ptr + m_off * n_parts * 4);
                a.add(h.part_i.ptr + m_off * n_parts * 4);
                a.add(@as(c_int, @intCast(chunk)));
                a.add(@as(c_int, @intCast(dims)));
                a.add(@as(c_int, @intCast(first_blocks)));
                a.add(@as(c_int, @intCast(tail_blocks)));
                a.add(@as(c_int, @intCast(tail_block0)));
                a.add(@as(c_int, @intCast(vocab)));
                try cuda.launch.launch(h.stage1_m16_fn, .{ .grid = .{ .x = @intCast(stage1_m16_ctas) }, .block = .{ .x = 128 } }, stream, &a);
                m_off += chunk;
            }
        }

        {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(@as(c_int, @intCast(dims)));
            a.add(h.bf16_head);
            a.add(h.head_scale);
            a.add(h.part_v.ptr);
            a.add(h.part_i.ptr);
            a.add(@as(c_int, @intCast(n_parts)));
            a.add(@as(c_int, @intCast(topk)));
            a.add(out_words);
            try cuda.launch.launch(h.rescore_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } }, stream, &a);
        }
    }

    pub fn stageRules(h: *Head2Bit, stream: cuda.Stream, items: []const lanes.drafter.Hold) !void {
        const dst: []SelectRule = @alignCast(std.mem.bytesAsSlice(SelectRule, h.rules_pin.bytes[0 .. items.len * @sizeOf(SelectRule)]));
        for (items, dst) |it, *r| {
            if (it.sampling) |s| {
                r.* = .{ .seed = s.seed, .pos0 = it.position, .inv_t = @floatCast(1.0 / @max(s.temperature, 1e-6)), .sampled = 1 };
            } else {
                r.* = .{ .seed = 0, .pos0 = 0, .inv_t = 1.0, .sampled = 0 };
            }
        }
        try h.d.check(h.d.api.cuMemcpyHtoDAsync_v2(h.rules_dev.ptr, h.rules_pin.bytes.ptr, items.len * @sizeOf(SelectRule), stream.handle), "cuMemcpyHtoDAsync");
    }

    pub fn launchSelect(h: *const Head2Bit, stream: cuda.Stream, ids: u64, words: u64, hp: u64, streams: usize, blk: usize, topk: usize, rank: usize) !void {
        var a: cuda.Args = .{};
        a.add(ids);
        a.add(words);
        a.add(hp);
        a.add(h.pred_cb.ptr);
        a.add(h.succ_cb.ptr);
        a.add(h.rules_dev.ptr);
        a.add(h.held_dev.ptr);
        a.add(@as(c_int, @intCast(blk)));
        a.add(@as(c_int, @intCast(topk)));
        a.add(@as(c_int, @intCast(rank)));
        try cuda.launch.launch(h.select_fn, .{ .grid = .{ .x = @intCast(streams) }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn downloadHeld(h: *Head2Bit, stream: cuda.Stream, rows: usize) !void {
        try h.d.check(h.d.api.cuMemcpyDtoHAsync_v2(h.held_pin.bytes.ptr, h.held_dev.ptr, rows * 4, stream.handle), "cuMemcpyDtoHAsync");
    }

    pub fn publishHeld(h: *const Head2Bit, blk: usize, items: []const lanes.drafter.Hold, contexts: []const *q35.draft.Ctx) void {
        const per = blk - 1;
        const held: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h.held_pin.bytes[0 .. items.len * per * 4]));
        for (items, contexts, 0..) |it, ctx, i| {
            @memcpy(ctx.held[0..per], held[i * per ..][0..per]);
            ctx.grown = 0;
            ctx.held_n = @min(it.depth, per);
        }
    }
};
