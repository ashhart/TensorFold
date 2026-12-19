// Admission precedes weights, state allocates last, and post-write failures poison until reset; no rollback.
const std = @import("std");
const vk = @import("vulkan");
const pinned = @import("../../config.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const fwd = @import("forward.zig");

const Allocator = std.mem.Allocator;
const View = vk.tensor.View;

pub const max_prefill_rows = fwd.max_prefill_rows;

// Chunk cut = min(done+64,total), pure; the host tests cover totals 64, 65, 127, 128 and 129.
pub fn chunkEnd(done: usize, total: usize) usize {
    return @min(done +| max_prefill_rows, total);
}

// The staged-transfer buffer: 8 MiB so the load's ~27k tensors stream in large chunks instead of one 64 KiB fence each.
pub const staging_bytes: u64 = 8 << 20;
// The 16 MiB scratch arena holds persistent windows (~2.6 MB) and worst-layer prefill transients (~11.1 MB at 64 rows).
pub const arena_bytes: u64 = 16 << 20;

pub fn arenaBytes(capacity: u64) u64 {
    return if (capacity > vk.attention.shared_visible_keys) 32 << 20 else arena_bytes;
}

// Step errors include dispatch.Error; Timeout exits 124 and InFlight exits 1 inside `vk.orExit`, before teardown.
pub const Error = vk.dispatch.Error ||
    error{ ContextTooLong, NonFinite, UnsupportedPrompt, Poisoned, WrongVendor };
// Engine.init has no explicit error set: inferred platform I/O/config errors pass through; steps do no filesystem I/O.

/// Pure vendor admission predicate: checks requested Vulkan vendorID immediately after device selection.
pub fn admitVendor(got: u32, want: ?u32) error{WrongVendor}!void {
    if (want) |expected| if (got != expected) return error.WrongVendor;
}

// Build-supplied SPIR-V variants (norm/swiglu/rope use ORACLE_QWEN35 Metal oracle); engine checks and pipelines them.
pub const ShaderBundle = struct {
    ops: vk.ops.Shaders,
    norm: vk.norm_mlp.Shaders,
    attention: vk.attention.Shaders,
    gdn: vk.gdn.Shaders,
    greedy: vk.greedy.Shaders,
};

// The plan is checked before GPU work: `steps` draws need `rows + steps - 1` positions; checked sums refuse overflow.
pub fn planFor(capacity: usize, visible: u64, rows: usize, steps: usize) Error!void {
    if (rows == 0 or steps == 0) return error.UnsupportedPrompt;
    if (capacity > state.max_capacity) return error.ContextTooLong;
    const need = std.math.add(u64, visible, rows) catch return error.ContextTooLong;
    const total = std.math.add(u64, need, steps) catch return error.ContextTooLong;
    if (total - 1 > capacity) return error.ContextTooLong;
}

// Shared logits readiness: poison, zero prefix, or an intermediate prefill chunk refuses draw/readback before GPU work.
pub fn logitsReady(poisoned: bool, visible: u64, ready: bool) Error!void {
    if (poisoned) return error.Poisoned;
    if (visible == 0 or !ready) return error.Invalid;
}

// Intermediate prefill chunks skip the final layer's post-state tail and lm_head; only the final chunk needs logits.
pub fn skipPostStateTail(layer_index: usize, layer_count: usize, want_logits: bool) bool {
    return !want_logits and layer_index + 1 == layer_count;
}

// The arena stores four f32 hidden-row buffers, ids, and full logits; it also fits the worst transient layer.
pub fn persistentBytes() u64 {
    const rows: u64 = max_prefill_rows;
    return 4 * rows * pinned.hidden * 4 + rows * 4 + pinned.vocab * 2;
}

pub const Engine = struct {
    gpa: Allocator,
    timeout_ns: u64,
    rt: *vk.Runtime,
    dev: *vk.Device,
    cmds: *vk.Commands,
    staging: vk.Buffer,
    ops: vk.ops.Ops,
    norm: vk.norm_mlp.NormMlp,
    attn: vk.Attention,
    gdn: vk.Gdn,
    greedy: vk.Greedy,
    arena: vk.arena.Arena,
    model: weights.Model,
    state: state.State,
    // The residual ring: h[0]/h[1] alternate as the add's input and output, so no add ever writes the buffer it reads.
    h: [2]View,
    r: View,
    x: View,
    ids: View,
    logits: View,
    base_mark: u64,
    logits_ready: bool,
    poisoned: bool,

    // Pinned-model admission runs inside the weights load before GPU work; SDPA arm limit is 8192; probe uses 256.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        bundle: ShaderBundle,
        model_dir: []const u8,
        context: usize,
        timeout_ns: u64,
    ) !*Engine {
        return initWithVendor(gpa, io, bundle, model_dir, context, timeout_ns, null, null);
    }

    // Checks optional vendor admission immediately after Device.open, before pipeline creation or weight upload.
    pub fn initWithVendor(
        gpa: Allocator,
        io: std.Io,
        bundle: ShaderBundle,
        model_dir: []const u8,
        context: usize,
        timeout_ns: u64,
        vendor: ?u32,
        got_vendor: ?*u32,
    ) !*Engine {
        const cap = try state.capacityFor(context);
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.timeout_ns = timeout_ns;
        e.logits_ready = false;
        e.poisoned = false;

        e.rt = try gpa.create(vk.Runtime);
        errdefer gpa.destroy(e.rt);
        e.rt.* = try vk.Runtime.open();
        errdefer e.rt.close();
        e.dev = try gpa.create(vk.Device);
        errdefer gpa.destroy(e.dev);
        e.dev.* = try vk.Device.open(e.rt, .{
            .features = .{ .storage16 = true, .int16 = true },
            .preferred = .{ .subgroup_size_control = true, .compute_full_subgroups = true },
        });
        errdefer e.dev.close();
        if (got_vendor) |slot| slot.* = e.dev.properties.vendorID;
        try admitVendor(e.dev.properties.vendorID, vendor);
        e.cmds = try gpa.create(vk.Commands);
        errdefer gpa.destroy(e.cmds);
        e.cmds.* = try vk.Commands.init(e.dev);
        errdefer e.cmds.deinit();
        e.staging = try vk.Buffer.init(e.dev, .staging, staging_bytes);
        errdefer e.staging.deinit();

        // device gates first: every operator refuses a lacking device before a single weight byte is read
        e.ops = try vk.ops.Ops.init(e.dev, bundle.ops);
        errdefer e.ops.deinit();
        e.norm = try vk.norm_mlp.NormMlp.init(e.dev, bundle.norm);
        errdefer e.norm.deinit();
        e.attn = try vk.Attention.initForCapacity(e.dev, bundle.attention, &e.ops, cap);
        errdefer e.attn.deinit();
        e.gdn = try vk.Gdn.init(e.dev, bundle.gdn);
        errdefer e.gdn.deinit();
        e.greedy = try vk.Greedy.init(e.dev, bundle.greedy, pinned.vocab);
        errdefer e.greedy.deinit();

        e.arena = try vk.arena.Arena.init(e.dev, arenaBytes(cap));
        errdefer e.arena.deinit();
        // h/r/x hold f32 bytes at their widest; per-layer views re-kind the same span (see ringView).
        const rows: u64 = max_prefill_rows;
        e.h[0] = try e.arena.alloc(.f32, rows * pinned.hidden);
        e.h[1] = try e.arena.alloc(.f32, rows * pinned.hidden);
        e.r = try e.arena.alloc(.f32, rows * pinned.hidden);
        e.x = try e.arena.alloc(.f32, rows * pinned.hidden);
        e.ids = try e.arena.alloc(.u32, rows);
        e.logits = try e.arena.alloc(.bf16, pinned.vocab);
        e.base_mark = e.arena.mark();

        e.model = try vk.orExit(weights.Model.load(gpa, e.dev, e.cmds, io, model_dir, e.staging, timeout_ns));
        errdefer e.model.deinit();
        e.state = try vk.orExit(state.State.init(gpa, e.dev, e.cmds, cap, e.staging, timeout_ns));
        return e;
    }

    // Reverse teardown is legal only with no pending submission; `orExit` ensures Timeout/InFlight never return here.
    pub fn deinit(e: *Engine) void {
        e.state.deinit();
        e.model.deinit();
        e.arena.deinit();
        e.greedy.deinit();
        e.gdn.deinit();
        e.attn.deinit();
        e.norm.deinit();
        e.ops.deinit();
        e.staging.deinit();
        e.cmds.deinit();
        e.dev.close();
        e.rt.close();
        const gpa = e.gpa;
        gpa.destroy(e.cmds);
        gpa.destroy(e.dev);
        gpa.destroy(e.rt);
        gpa.destroy(e);
    }

    // Reset zeroes all state on GPU; commits length/parities after fences; clears poison and rewinds scratch to base.
    pub fn reset(e: *Engine) Error!void {
        try vk.orExit(e.state.reset(e.cmds, e.staging, e.timeout_ns));
        e.arena.reset(e.base_mark) catch {};
        e.logits_ready = false;
        e.poisoned = false;
    }

    // Check ids/bounds, commit 64-row chunks. Failure poisons (partial RNN state never reused); refusals touch nothing.
    pub fn prefill(e: *Engine, tokens: []const u32) Error!void {
        if (e.poisoned) return error.Poisoned;
        if (tokens.len == 0) return error.UnsupportedPrompt;
        try vk.ops_q4.checkIds(tokens, e.model.embed.n);
        try planFor(@intCast(e.state.capacity), e.state.visible(), tokens.len, 1);
        var done: usize = 0;
        while (done < tokens.len) {
            const end = chunkEnd(done, tokens.len);
            try e.prefillStep(tokens[done..end], end == tokens.len);
            done = end;
        }
    }

    // One forward chunk has 1..64 checked rows; its logits give the next-token distribution after the chunk.
    pub fn prefillChunk(e: *Engine, tokens: []const u32) Error!void {
        return e.prefillStep(tokens, true);
    }

    // Stepped prefill chunk: intermediate chunks (`want_logits == false`) update state and skip the discarded tail.
    pub fn prefillStep(e: *Engine, tokens: []const u32, want_logits: bool) Error!void {
        if (e.poisoned) return error.Poisoned;
        if (tokens.len == 0 or tokens.len > max_prefill_rows) return error.UnsupportedPrompt;
        try vk.ops_q4.checkIds(tokens, e.model.embed.n);
        try planFor(@intCast(e.state.capacity), e.state.visible(), tokens.len, 1);
        e.poisoned = true;
        e.logits_ready = false;
        try vk.orExit(vk.commands.updateInBatch(e.cmds, e.ids.buffer.*, e.ids.byte_offset, std.mem.sliceAsBytes(tokens)));
        try vk.orExit(embed(e, ringView(try e.h[0].slice(0, tokens.len * pinned.hidden), .bf16), tokens.len));
        try runLayers(e, tokens.len, want_logits);
        try vk.orExit(e.state.append(tokens.len));
        e.logits_ready = want_logits;
        e.poisoned = false;
    }

    // Decode embeds the fed token, runs all 24 layers and final norm/head; resulting logits cover the next token.
    pub fn decode(e: *Engine, token: u32) Error!void {
        if (e.poisoned) return error.Poisoned;
        try vk.ops_q4.checkIds(&.{token}, e.model.embed.n);
        try planFor(@intCast(e.state.capacity), e.state.visible(), 1, 1);
        e.poisoned = true;
        e.logits_ready = false;
        try vk.orExit(vk.commands.fillInBatch(e.cmds, e.ids.buffer.*, e.ids.byte_offset, 4, token));
        try vk.orExit(embed(e, ringView(try e.h[0].slice(0, pinned.hidden), .bf16), 1));
        try runLayers(e, 1, true);
        try vk.orExit(e.state.append(1));
        e.logits_ready = true;
        e.poisoned = false;
    }

    // The oracle draw picks the largest finite logit; ties (+0/-0) go lowest index. Any NaN/Inf refuses and poisons.
    pub fn draw(e: *Engine) Error!u32 {
        try logitsReady(e.poisoned, e.state.visible(), e.logits_ready);
        return vk.orExit(e.greedy.select(e.cmds, e.staging, e.logits, e.timeout_ns)) catch |err| {
            if (err == error.NonFinite) e.poisoned = true;
            return err;
        };
    }

    // Logits are bytes for receipt readback, never CPU argmax; wrong `out.len` is refused without poisoning.
    pub fn logitsBytes(e: *Engine, out: []u8) Error!void {
        try logitsReady(e.poisoned, e.state.visible(), e.logits_ready);
        if (out.len != e.logits.byteLen()) return error.Invalid;
        try vk.orExit(vk.download(e.cmds, e.logits.buffer.*, e.logits.byte_offset, e.staging, out, e.timeout_ns));
    }

    pub fn visible(e: *Engine) u64 {
        return e.state.visible();
    }

    /// The logits row's byte length, for sizing caller buffers.
    pub fn logitsLen(e: *Engine) u64 {
        return e.logits.byteLen();
    }

    /// The capacity actually allocated (the context request, SDPA-capped).
    pub fn capacity(e: *Engine) usize {
        return @intCast(e.state.capacity);
    }

    /// config.json's max_position_embeddings, as the weights admission read it.
    pub fn modelContext(e: *Engine) usize {
        return e.model.context;
    }

    /// The chosen device's Vulkan vendorID, for the probe's optional guard.
    pub fn vendorId(e: *Engine) u32 {
        return e.dev.properties.vendorID;
    }

    fn embed(e: *Engine, out: View, rows: usize) !void {
        const cx = e.core();
        const mark = e.arena.mark();
        errdefer e.arena.reset(mark) catch {};
        try vk.orExit(vk.ops_q4.embedding(cx.acc.ops, cx.cmds, out, try e.ids.slice(0, rows), e.model.embed.w, e.model.embed.scales, e.model.embed.biases, e.model.embed.k, &e.arena, e.timeout_ns));
        e.arena.reset(mark) catch {};
    }

    fn core(e: *Engine) fwd.Core {
        return .{
            .cmds = e.cmds,
            .staging = e.staging,
            .acc = .{ .ops = &e.ops, .norm = &e.norm, .attn = &e.attn, .gdn = &e.gdn },
            .scratch = &e.arena,
            .timeout_ns = e.timeout_ns,
        };
    }

    // 24 layers, store kinds per fwd.actKind: norm (plain at 0, else add), mixer, post norm, MLP.
    fn runLayers(e: *Engine, rows: usize, want_logits: bool) Error!void {
        const cx = e.core();
        const span = rows * pinned.hidden;
        const base = e.state.visible();
        try vk.orExit(e.attn.setBasePosition(e.cmds, e.staging, @intCast(base), e.timeout_ns));
        var ring: usize = 0;
        for (e.model.layers, 0..) |layer, i| {
            const act = fwd.actKind(i);
            const prev: vk.tensor.Kind = if (i == 0) .bf16 else fwd.actKind(i - 1);
            const x = ringView(try e.x.slice(0, span), act);
            const input_norm, const post_norm, const mlp_q = switch (layer) {
                .full => |fl| .{ fl.input_norm, fl.post_norm, fl.mlp },
                .linear => |ll| .{ ll.input_norm, ll.post_norm, ll.mlp },
            };
            if (i == 0) {
                try cx.plainNorm(x, ringView(try e.h[0].slice(0, span), prev), input_norm, rows);
            } else {
                // the residual keeps the previous kind; layer 4's add rounds the f32 sum to bf16 on the store.
                try cx.addNorm(x, ringView(try e.h[ring ^ 1].slice(0, span), prev), ringView(try e.h[ring].slice(0, span), prev), ringView(try e.r.slice(0, span), prev), input_norm, rows);
                ring ^= 1;
            }
            const r = ringView(try e.r.slice(0, span), act);
            const skip_tail = skipPostStateTail(i, e.model.layers.len, want_logits);
            switch (layer) {
                .full => |fl| if (skip_tail)
                    try cx.fullLayerCacheOnly(x, fl, &e.state, state.fullSlot(i).?, rows, base)
                else
                    try cx.fullLayer(x, fl, &e.state, state.fullSlot(i).?, rows, r, base),
                .linear => |ll| try cx.linearLayer(x, ll, &e.state, state.linearSlot(i).?, rows, r),
            }
            if (skip_tail) break;
            // the sum lands in the current layer's kind; its `a` side still reads the previous sum
            try cx.addNorm(ringView(try e.x.slice(0, span), act), ringView(try e.h[ring ^ 1].slice(0, span), act), ringView(try e.h[ring].slice(0, span), prev), r, post_norm, rows);
            ring ^= 1;
            try cx.mlp(ringView(try e.x.slice(0, span), act), rows, mlp_q, ringView(try e.r.slice(0, span), act));
        }
        if (want_logits) {
            const bf16: vk.tensor.Kind = .bf16;
            try cx.finish(ringView(try e.h[ring ^ 1].slice(0, span), bf16), ringView(try e.h[ring].slice(0, span), bf16), ringView(try e.r.slice(0, span), bf16), ringView(try e.x.slice(0, span), bf16), e.model.final_norm, e.model.outputHead(), e.logits, rows);
        }
    }
};

/// The same span over the arena's f32-backed window, viewed in another element kind.
fn ringView(v: View, kind: vk.tensor.Kind) View {
    return .{ .buffer = v.buffer, .byte_offset = v.byte_offset, .kind = kind, .elements = v.elements };
}

const testing = std.testing;

test "logitsReady admits only a clean engine with a visible prefix and computed logits" {
    try logitsReady(false, 1, true);
    try logitsReady(false, 256, true);
    try testing.expectError(error.Invalid, logitsReady(false, 0, true));
    try testing.expectError(error.Invalid, logitsReady(false, 32, false));
    try testing.expectError(error.Poisoned, logitsReady(true, 7, true));
    try testing.expectError(error.Poisoned, logitsReady(true, 7, false)); // poison wins
    try testing.expectError(error.Poisoned, logitsReady(true, 0, false));
}

test "skipPostStateTail fires only on the final layer of an intermediate prefill chunk" {
    try testing.expect(skipPostStateTail(23, 24, false));
    try testing.expect(!skipPostStateTail(22, 24, false));
    try testing.expect(!skipPostStateTail(0, 24, false));
    try testing.expect(!skipPostStateTail(23, 24, true));
    try testing.expect(!skipPostStateTail(0, 1, true));
    try testing.expect(skipPostStateTail(0, 1, false));
}

test "the plan refuses empty, stepless and overflowing sequences before any GPU work" {
    const cap = 256;
    try planFor(cap, 0, 16, 16);
    try planFor(cap, 240, 16, 1); // exactly fills: 240 + 16 + 1 - 1 = 256
    try testing.expectError(error.UnsupportedPrompt, planFor(cap, 0, 0, 1));
    try testing.expectError(error.UnsupportedPrompt, planFor(cap, 0, 1, 0));
    try testing.expectError(error.ContextTooLong, planFor(cap, 241, 16, 1));
    try testing.expectError(error.ContextTooLong, planFor(0, 0, 1, 1));
    // checked sums: extreme caller inputs refuse instead of wrapping
    try testing.expectError(error.ContextTooLong, planFor(cap, std.math.maxInt(u64), 1, 1));
    try testing.expectError(error.ContextTooLong, planFor(cap, 0, 1, std.math.maxInt(usize)));
    try testing.expectError(error.ContextTooLong, planFor(cap, std.math.maxInt(u64) - 1, 1, 3));
}

test "the canonical cut ends every whole-request length at 64-row boundaries" {
    for ([_]struct { len: usize, cuts: []const usize }{
        .{ .len = 1, .cuts = &.{1} },
        .{ .len = 63, .cuts = &.{63} },
        .{ .len = 64, .cuts = &.{64} },
        .{ .len = 65, .cuts = &.{ 64, 65 } },
        .{ .len = 127, .cuts = &.{ 64, 127 } },
        .{ .len = 128, .cuts = &.{ 64, 128 } },
        .{ .len = 129, .cuts = &.{ 64, 128, 129 } },
    }) |case| {
        var done: usize = 0;
        var at: usize = 0;
        while (done < case.len) : (at += 1) {
            const end = chunkEnd(done, case.len);
            try testing.expect(at < case.cuts.len and end == case.cuts[at]); // exactly the expected schedule
            done = end;
        }
        try testing.expectEqual(case.cuts.len, at);
    }
}

test "the plan admits whole requests up to the capacity ceiling and refuses one past" {
    const cap: usize = 7168;
    for ([_]usize{ 1, 31, 32, 33, 63, 64, 65, 7105, 7168 }) |len| {
        try planFor(cap, 0, len, 1); // a prompt-only request always fits at or under the ceiling
    }
    try testing.expectError(error.ContextTooLong, planFor(cap, 0, 7169, 1)); // one past the ceiling
    try planFor(cap, 0, 7168, 1); // exact fit prompt + one draw reads a written row
    try testing.expectError(error.ContextTooLong, planFor(cap, 0, 7168, 2)); // one past with a decode
    try planFor(cap, 0, 7105, 64); // the frozen long case ends at exactly 7168 writes
    try testing.expectError(error.ContextTooLong, planFor(cap, 0, 7106, 64));
    try testing.expectError(error.ContextTooLong, planFor(state.max_capacity + 1, 0, 1, 1));
    try planFor(cap, 0, 7167, 2); // 7167 + 2 - 1 = 7168: exact fit
    try planFor(8192, 0, 8110, 16);
    try planFor(8192, 0, 8192, 1);
    try testing.expectError(error.ContextTooLong, planFor(8192, 0, 8192, 2));
}

test "the wide store policy covers exactly layers 0-3 of the 24-layer model" {
    for (0..24) |i| {
        const want: vk.tensor.Kind = if (i < 4) .f32 else .bf16;
        try testing.expectEqual(want, fwd.actKind(i));
    }
}

test "the arena holds the persistent windows plus the worst transient layer" {
    const rows: u64 = max_prefill_rows;
    const conv: u64 = pinned.conv_dim;
    const dim: u64 = pinned.linear_heads * pinned.linear_dim;
    // one linear layer at the cap in f32 activations: qkv, z, a, b, soa, g, beta, conv_out, conv_in, y, mix
    const linear = 4 * (rows * (5 * conv + 3 * dim + 4 * pinned.linear_heads) + (rows + state.conv_rows) * conv);
    // one full-attention layer at the cap in f32: qraw, q, qn, k, kn, v, queries, y, mix
    const full = 4 * rows * (2 * 8 * 256 + 5 * 8 * 256 + 3 * 2 * 256);
    // the MLP in f32: gate + up + act
    const mlp = 12 * pinned.intermediate * rows;
    const worst = @max(linear, @max(full, mlp));
    const stream = 4 * 8 * rows * state.max_capacity;
    try testing.expectEqual(@as(u64, 16 << 20), arenaBytes(7168));
    try testing.expectEqual(@as(u64, 32 << 20), arenaBytes(7169));
    try testing.expect(arenaBytes(8192) >= persistentBytes() + @max(linear, @max(full + stream, mlp)) + (1 << 20));
    try testing.expect(worst > 0);
    try testing.expectEqual(fwd.actKind(0), vk.tensor.Kind.f32); // the wide layers the buffers size for
    try testing.expectEqual(fwd.actKind(fwd.wide_layers), vk.tensor.Kind.bf16); // the first narrow layer
    try testing.expect(arena_bytes >= persistentBytes() + worst + (1 << 20));
}

test "admitVendor accepts matching or unconstrained vendors and rejects mismatches before init" {
    try admitVendor(0x106b, null);
    try admitVendor(0x106b, 0x106b);
    try testing.expectError(error.WrongVendor, admitVendor(0x106b, 0x1002));
}
