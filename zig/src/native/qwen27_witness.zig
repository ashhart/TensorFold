//! The execution witness's Qwen3.8-27B-class Metal path: 9B/27B/122B MoE text and drafted 27B + DFlash2.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const q = @import("tensorfold").qwen27;
const q27_eng = @import("qwen27_engine.zig");
const disk_identity = @import("disk_identity.zig");
const weights_witness = @import("weights_witness.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;
const field = weights_witness.field;

/// The path of a qualified Ornith-1.5-122B (`qwen3_5_moe`) Metal load.
pub const moe_122b_path = "qwen3_5-122b-moe/metal/tp1/mlx-q4g64/text";

/// The path of a qualified drafted Qwen3.8-27B Metal load (`text+dflash2`).
pub const drafted_27b_path = "qwen3_5-27b/metal/tp1/mlx-q4g64/text+dflash2";

/// The path of a qualified geometry (`q.model.supported`), every module affine 4-bit in groups of 64; else null.
pub fn pathOf(c: q.config.Config, widths_tag: u64) ?[]const u8 {
    if (widths_tag != 0 or c.looped or c.exl3 or c.tied_head or c.ranks != 1 or c.vocab != 248320) return null;
    if (c.experts == 0 and c.hidden == 4096 and c.layers == 32) return "qwen3_5-9b/metal/tp1/mlx-q4g64/text";
    if (c.experts == 0 and c.hidden == 5120 and c.layers == 64) return "qwen3_5-27b/metal/tp1/mlx-q4g64/text";
    if (c.experts == 256 and c.top_k == 8 and c.moe_intermediate == 1024 and c.intermediate == 1024 and
        c.hidden == 3072 and c.layers == 48 and c.heads == 32 and c.kv_heads == 2 and c.k_heads == 16 and c.v_heads == 64)
        return moe_122b_path;
    return null;
}

/// The path of a qualified drafted Qwen3.8-27B load with a stock DFlash2 drafter; else null.
pub fn draftedPathOf(c: q.config.Config, widths_tag: u64, dc: q.dflash.config.Config) ?[]const u8 {
    if (widths_tag != 0 or c.looped or c.exl3 or c.tied_head or c.ranks != 1 or c.vocab != 248320) return null;
    if (c.experts != 0 or c.hidden != 5120 or c.layers != 64) return null;
    if (dc.variant != .dflash2) return null;
    dc.requireStock() catch return null;
    dc.bind(c.hidden, c.vocab, c.layers) catch return null;
    return drafted_27b_path;
}

/// Loaded DFlash2 head, configuration, preparation, and drafting settings bound by `engine`.
pub const DraftFacts = struct {
    config: q.dflash.config.Config,
    mode: q.dflash.operators.Mode,
    quantization_verified: bool,
    default_proposal_parity: bool,
    preparation_sha256: [32]u8,
    prepared_kind: u8,
    prepared_count: u64,
    head_n: u64,
    head_k: u64,
    head_bits: u64,
    head_group: u64,
    head_tile: u64,
    head_raw: bool,
    head_remapped: bool,
    head_spans: [2][2]u32,
    tree_block: u64,
    absorb_batch: bool,
    nodes: u64,
    draft_slots: u64,
    adaptive_block: bool,
    slot_resume: bool,
    serial_copy_match: i64,
    copy_rows: u64,
};

fn valField(h: *Sha256, v: anytype) void {
    switch (@typeInfo(@TypeOf(v))) {
        .bool => field(h, &.{@intFromBool(v)}),
        .@"enum" => valField(h, @as(u64, @backingInt(v))),
        .float => |f| valField(h, @as(if (f.bits == 32) u32 else u64, @bitCast(v))),
        .int => |i| {
            var buf: [i.bits / 8]u8 = undefined;
            std.mem.writeInt(@TypeOf(v), &buf, v, .little);
            field(h, &buf);
        },
        else => @compileError("unsupported DraftFacts field"),
    }
}

fn hashDraft(h: *Sha256, d: DraftFacts) void {
    field(h, "dflash-v1");
    const c = d.config;
    valField(h, c.variant);
    valField(h, c.hidden);
    valField(h, c.intermediate);
    valField(h, c.layers);
    valField(h, c.vocab);
    valField(h, c.heads);
    valField(h, c.kv_heads);
    valField(h, c.head_dim);
    valField(h, c.target_layers);
    valField(h, c.block);
    valField(h, c.mask);
    valField(h, c.window);
    valField(h, c.group);
    valField(h, c.conv);
    valField(h, c.rank);
    valField(h, c.topk);
    valField(h, c.eps);
    valField(h, c.theta);
    valField(h, c.tap_count);
    for (c.taps) |tap| valField(h, tap);
    for (c.full) |is_full| valField(h, is_full);
    valField(h, c.history);
    valField(h, d.mode);
    valField(h, d.quantization_verified);
    valField(h, d.default_proposal_parity);
    field(h, &d.preparation_sha256);
    valField(h, d.prepared_kind);
    valField(h, d.prepared_count);
    valField(h, d.head_n);
    valField(h, d.head_k);
    valField(h, d.head_bits);
    valField(h, d.head_group);
    valField(h, d.head_tile);
    valField(h, d.head_raw);
    valField(h, d.head_remapped);
    for (d.head_spans) |span| {
        valField(h, span[0]);
        valField(h, span[1]);
    }
    valField(h, d.tree_block);
    valField(h, d.absorb_batch);
    valField(h, d.nodes);
    valField(h, d.draft_slots);
    valField(h, d.adaptive_block);
    valField(h, d.slot_resume);
    valField(h, d.serial_copy_match);
    valField(h, d.copy_rows);
}

/// What the path binds beside the weights: the libraries the load built, the GPU, the profile and the served shape.
pub const Qwen27 = struct {
    pub const domain = "tensorfold qwen27 metal engine witness v1";
    /// Every library and pipeline the load built, each with its compile options (`mtl.built`).
    kernels: [32]u8 = @splat(0),
    /// The chip, hashed with the OS build: the OS's compiler builds the GPU code.
    device: []const u8 = "",
    tensor_units: bool = false,
    profile: disk_identity.Profile = .{ .family = "qwen3_5", .backend = "metal" },
    /// Context, streams, prompt rows, verify window, KV pages/step, copies, lone path, experts, top_k, moe width.
    words: [11]u64 = @splat(0),
    /// Non-null when serving drafted Qwen3.8-27B + DFlash2.
    draft: ?DraftFacts = null,
    /// The load's library builds, watched from before the weights load until `bind`.
    built: ?mtl.built.Built = null,

    /// Nothing beyond the checkpoints: the kernels are source text in the binary, built at load.
    pub fn stamp(_: *Qwen27, _: Allocator, _: std.Io, _: *std.ArrayList([]const u8)) !void {}

    pub fn keep(b: *const Qwen27, h: *Sha256, _: Allocator, _: std.Io) !void {
        field(h, &b.kernels);
        disk_identity.machine(h, b.device);
        field(h, &.{@intFromBool(b.tensor_units)});
        disk_identity.profile(h, b.profile);
        if (b.draft) |d| hashDraft(h, d);
    }

    pub fn tail(b: *const Qwen27) []const u8 {
        return std.mem.sliceAsBytes(&b.words);
    }
};

pub const Witness = weights_witness.Witness(Qwen27);

/// Before weights load: the opt-in flag, one Mac and text (with optional DFlash2 drafter); no SenseNova or steering.
pub fn wanted(o: api.Open) bool {
    return weights_witness.wantedWithDrafter(o) and !q27_eng.isSenseNova(o.model_type);
}

/// Before the load: stamps every weight file and watches the libraries the load builds; null when `o` is off the path.
pub fn begin(gpa: Allocator, io: std.Io, o: api.Open) error{OutOfMemory}!?*Witness {
    if (!wanted(o)) return null;
    const drafter = if (o.drafts) o.drafter else null;
    const w = try Witness.openOrFailedWithExtra(gpa, io, o.dir, drafter, .{ .profile = .{ .family = o.model_type, .backend = "metal" } });
    if (w.stamps.len == 0) return w; // hash_failed already: nothing to watch
    w.backend.built = .init(w.arena.allocator());
    _ = w.backend.built.?.watch(); // refused while another load is watched: then void, and `bind` leaves the path
    return w;
}

/// Stops watching builds, after any report in flight; null when the record is not whole or the watch was lost.
fn stopWatching(w: *Witness) ?[32]u8 {
    const b = if (w.backend.built) |*b| b else return null;
    return b.stop();
}

/// The facts the host gives once loaded, given directly for an undrafted path.
pub fn set(w: *Witness, path: []const u8, kernel_digest: [32]u8, device: []const u8, tensor_units: bool, words: [11]u64) void {
    w.path = path;
    w.backend.kernels = kernel_digest;
    w.backend.device = device;
    w.backend.tensor_units = tensor_units;
    w.backend.words = words;
    w.backend.draft = null;
}

/// The facts the host gives once loaded, given directly for the drafted 27B + DFlash2 path.
pub fn setDrafted(w: *Witness, path: []const u8, kernel_digest: [32]u8, device: []const u8, tensor_units: bool, words: [11]u64, draft: DraftFacts) void {
    set(w, path, kernel_digest, device, tensor_units, words);
    w.backend.draft = draft;
}

fn bindDraft(dm: anytype, h: anytype, dc: q.dflash.config.Config) ?DraftFacts {
    dm.preparation.check() catch return null;
    if (dm.preparation.mode == .python_q4g64) return null;
    const prep_count = dm.backend.prepared.count();
    const tiled_count = dm.backend.tiled.count();
    const kind: u8 = switch (dm.preparation.mode) {
        .bf16_reference => blk: {
            if (prep_count != 0 or tiled_count != 0) return null;
            break :blk 0;
        },
        .prepared_q4_reference => blk: {
            if (prep_count == dc.linearCount() and tiled_count == 0) break :blk 1;
            if (tiled_count == dc.linearCount() and prep_count == 0) break :blk 2;
            return null;
        },
        .python_q4g64 => return null,
    };
    const count: u64 = if (kind == 1) prep_count else if (kind == 2) tiled_count else 0;
    const head = dm.backend.head;
    const remapped = head.ids != null;
    const spans = if (remapped) q.dflash.runtime_head.spans else [2][2]u32{ .{ 0, 0 }, .{ 0, 0 } };
    return .{
        .config = dc,
        .mode = dm.preparation.mode,
        .quantization_verified = dm.preparation.quantization_verified,
        .default_proposal_parity = dm.preparation.default_proposal_parity,
        .preparation_sha256 = dm.preparation.source_sha256,
        .prepared_kind = kind,
        .prepared_count = count,
        .head_n = head.linear.n,
        .head_k = head.linear.k,
        .head_bits = head.linear.bits,
        .head_group = head.linear.group,
        .head_tile = head.linear.tile,
        .head_raw = head.linear.raw != null,
        .head_remapped = remapped,
        .head_spans = spans,
        .tree_block = dm.tree_block,
        .absorb_batch = dm.absorb_batch,
        .nodes = h.back.nodes,
        .draft_slots = h.back.draft_slots,
        .adaptive_block = h.back.draft_block.enabled,
        .slot_resume = h.back.slot_resume,
        .serial_copy_match = h.back.serial_copy_match,
        .copy_rows = h.back.copy_rows,
    };
}

/// After the load: true when host `h` (qwen27_served.zig) serves the path as loaded; the witness then holds its facts.
pub fn bind(w: *Witness, h: anytype) bool {
    const kernels: [32]u8 = if (w.backend.built == null) @splat(0) else stopWatching(w) orelse return false;
    const m = h.model;
    if (m.ane != null or m.idle_release != null or m.steer != null or h.mtp != null or h.sn_mtp != null or h.vision != null) return false;
    const name = w.arena.allocator().dupe(u8, std.mem.span(m.device.name())) catch return false;
    const paged = q.decode_round.pagesOn() catch return false;
    const words = [11]u64{ h.host.info_.context_window, h.runner.slots, h.back.chunk, h.back.window, @intFromBool(paged), h.runner.kv_step orelse 0, @intFromBool(h.back.copies), @intFromBool(h.host.lone != null), @intCast(m.config.experts), @intCast(m.config.top_k), @intCast(m.config.moe_intermediate) };
    if (h.draft) |d| {
        if (!w.has_extra) return false;
        const dm = d.model.dflash() orelse return false;
        const dc = dm.graph.config;
        const path = draftedPathOf(m.config, m.widths_tag, dc) orelse return false;
        const facts = bindDraft(dm, h, dc) orelse return false;
        setDrafted(w, path, kernels, name, m.device.tensorUnits(), words, facts);
        return true;
    }
    if (w.has_extra) return false;
    const path = pathOf(m.config, m.widths_tag) orelse return false;
    set(w, path, kernels, name, m.device.tensorUnits(), words);
    return true;
}

/// A loaded host and the witness it took onto the path, closed together.
const Served = struct {
    gpa: Allocator,
    host: *anyopaque,
    closeHost: *const fn (*anyopaque) void,
    witness: *Witness,

    fn close(ctx: *anyopaque) void {
        const s: *Served = @ptrCast(@alignCast(ctx));
        s.witness.close();
        s.closeHost(s.host);
        s.gpa.destroy(s);
    }
};

/// The engine to serve: with the witness's facts when it is on the path, else `h` alone (unsupported_path).
pub fn serve(gpa: Allocator, h: anytype, closeHost: *const fn (*anyopaque) void, witness: ?*Witness) error{OutOfMemory}!api.Opened {
    const plain: api.Opened = .{ .engine = h.engine(), .close = closeHost, .ctx = h };
    const w = witness orelse return plain;
    if (!bind(w, h)) return plain;
    const s = try gpa.create(Served);
    s.* = .{ .gpa = gpa, .host = h, .closeHost = closeHost, .witness = w };
    h.host.info_.witness = w.source();
    w.adopted = true;
    return .{ .engine = h.engine(), .close = Served.close, .ctx = s };
}

/// A witness the host did not adopt (a refusal, a failure or another path), its watch stopped and freed.
pub fn release(w: ?*Witness) void {
    const x = w orelse return;
    if (x.adopted) return;
    _ = stopWatching(x);
    x.close();
}

test {
    _ = @import("qwen27_witness_test.zig");
}
