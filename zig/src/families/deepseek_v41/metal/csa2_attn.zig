//! DeepSeek V4.1 CSA2 attention on Metal: pipelines and the launch encoders, wired into no forward.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const shape = @import("../attn_shape.zig"); // complete head pairs, refused by config.zig and launched here
pub const sgmm = @import("csa2_sgmm.zig");
pub const nax = @import("csa2_nax.zig");

pub const head_dim = 512;
pub const window = 128;
pub const max_selected = 512;
pub const short_keys = 128;
pub const rope_dims = 64;
/// Heads a simdgroup carries (decode, prompt), and the groups of the two launch shapes.
pub const heads_per_sg = 1;
pub const prompt_heads_per_sg = shape.heads_per_group;
pub const checkPromptHeads = shape.check;
pub const chunks = 5;
pub const prompt_rows = 2;
pub const prompt_head_groups = 4;
pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };

/// One row's launch record: `wbase` -1 reads the window as a ring of 128 slots; decode's RoPE row is pos + rope.
pub const Meta = extern struct { pos: i32, wofs: i32, wbase: i32, cofs: i32, ncomp: i32, rope: i32 = 0, wlo: i32 = 0, pad: i32 = 0 };

pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16 };

/// One DSpark ask's bidirectional block-attention record (matches dspark_attn.metal TfDsparkAttnAsk).
pub const DsparkAsk = extern struct { base: u32, first_mod: u32, ctx_count: u32, start_pos: u32 };
const DsparkArgs = extern struct { asks: u32, n: u32, heads: u32, window: u32, scale: f32, pad: u32 = 0 };

const Args = extern struct { rows: u32, heads: u32, scale: f32, pad: u32 = 0 };
const dec_names = [_][:0]const u8{ "tf_dsv41_attn_dec_f32", "tf_dsv41_attn_dec_bf16" };
const pf_names = [_][:0]const u8{ "tf_dsv41_attn_dec_pf_f32", "tf_dsv41_attn_dec_pf_bf16" };
/// Decode launches of at most this many rows load each step's keys a step ahead (the same math, so the same bits).
pub const prefetch_rows = 64;
const pre_names = [_][:0]const u8{ "tf_dsv41_attn_pre_f32", "tf_dsv41_attn_pre_bf16" };
const seg_names = [_][:0]const u8{ "tf_dsv41_attn_dec_segs_bf16", "tf_dsv41_attn_dec_segs_pf_bf16" };
const swa_names = [_][:0]const u8{ "tf_dsv41_attn_dec_swa_bf16", "tf_dsv41_attn_dec_swa_pf_bf16" };
const seg_swa_names = [_][:0]const u8{ "tf_dsv41_attn_dec_segs_swa_bf16", "tf_dsv41_attn_dec_segs_swa_pf_bf16" };

pub const Pipelines = struct {
    dec: [2]mtl.Pipeline,
    pf: [2]mtl.Pipeline,
    pre: [2]mtl.Pipeline,
    /// bf16 decode rows of several slots (segs.zig's table): without and with the key prefetch
    segs: [2]mtl.Pipeline,
    /// Sliding-window-only bf16 decode (one simdgroup, no threadgroup memory): without and with key prefetch.
    swa: [2]mtl.Pipeline,
    segs_swa: [2]mtl.Pipeline,
    /// Short-context compressed-KV bf16 decode (at most 128 selected keys, two simdgroups, key prefetch).
    dec_2sg: mtl.Pipeline,
    segs_2sg: mtl.Pipeline,
    /// dedicated DSpark bidirectional block attention (null when loaded without DSpark)
    dspark: ?mtl.Pipeline = null,
    /// opt-in pure Metal 3.2 simdgroup_matrix sparse CSA2 attention (TF_DSV41_CSA2_SGMM=1)
    sgmm_pipes: ?sgmm.Pipelines = null,
    nax_pipes: ?nax.Pipelines = null,
    nax_decode: bool = false,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.csa2_attn_dec);
    }

    /// Load CSA2 attention pipelines plus the DSpark bidirectional block-attention kernel.
    pub fn loadWithDspark(device: mtl.Device) !Pipelines {
        var p = try load(device);
        errdefer p.deinit();
        p.dspark = try loadDsparkSource(device, sources.dsv41.dspark_attn);
        return p;
    }

    /// Compile the DSpark bidirectional block-attention pipeline from `text` (used by contract controls).
    pub fn loadDsparkSource(device: mtl.Device, text: []const u8) !mtl.Pipeline {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dspark_bf16", false);
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        for (dec_names, 0..) |name, i| p.dec[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (pf_names, 0..) |name, i| p.pf[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (pre_names, 0..) |name, i| p.pre[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (seg_names, 0..) |name, i| p.segs[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (swa_names, 0..) |name, i| p.swa[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (seg_swa_names, 0..) |name, i| p.segs_swa[i] = try mtl.Pipeline.init(device, lib, name, false);
        p.dec_2sg = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_2sg_pf_bf16", false);
        p.segs_2sg = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_segs_2sg_pf_bf16", false);
        p.dspark = null;
        p.sgmm_pipes = null;
        p.nax_pipes = null;
        p.nax_decode = false;
        return p;
    }

    /// Enable the opt-in pure Metal 3.2 simdgroup_matrix CSA2 kernels on this pipeline bundle.
    pub fn enableSgmm(p: *Pipelines, device: mtl.Device) !void {
        if (p.sgmm_pipes == null) p.sgmm_pipes = try sgmm.Pipelines.load(device);
    }

    /// Load Metal 4 NAX CSA2 pipelines for both prefill and decode launches.
    pub fn enableNax(p: *Pipelines, device: mtl.Device) !void {
        return p.enableNaxWith(device, true);
    }

    /// Load Metal 4 NAX CSA2 pipelines; `decode` also opts ordinary and segmented decode in.
    pub fn enableNaxWith(p: *Pipelines, device: mtl.Device, decode: bool) !void {
        if (p.nax_pipes != null) {
            p.nax_decode = decode;
            return;
        }
        return p.enableNaxSourceMode(device, sources.dsv41.csa2_nax, decode, false);
    }

    /// Load Metal 4 NAX CSA2 pipelines from `text`, refusing explicitly when NAX is unavailable or compile fails.
    pub fn enableNaxSourceWith(p: *Pipelines, device: mtl.Device, text: []const u8, decode: bool) !void {
        return p.enableNaxSourceMode(device, text, decode, false);
    }

    /// Load Metal 4 NAX CSA2 pipelines from `text`, optionally suppressing expected compile error logs.
    pub fn enableNaxSourceMode(p: *Pipelines, device: mtl.Device, text: []const u8, decode: bool, comptime quiet: bool) !void {
        if (!nax.available(device)) return error.Unsupported;
        const next = if (quiet) try nax.Pipelines.loadSourceQuiet(device, text) else try nax.Pipelines.loadSource(device, text);
        if (p.nax_pipes) |*prev| prev.deinit();
        p.nax_pipes = next;
        p.nax_decode = decode;
    }

    /// Try to load Metal 4 NAX CSA2 pipelines from `text`, falling back to baseline attention on failure.
    pub fn tryEnableNaxSourceWith(p: *Pipelines, device: mtl.Device, text: []const u8, decode: bool) bool {
        p.enableNaxSourceMode(device, text, decode, true) catch {
            if (p.nax_pipes) |*prev| prev.deinit();
            p.nax_pipes = null;
            p.nax_decode = false;
            return false;
        };
        return true;
    }

    /// NAX attention pipelines for ordinary/segmented decode, or null when decode NAX is disabled.
    pub fn decodeNax(p: *const Pipelines) ?*const nax.Pipelines {
        if (!p.nax_decode) return null;
        return if (p.nax_pipes) |*np| np else null;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.dec) |x| x.deinit();
        for (p.pf) |x| x.deinit();
        for (p.pre) |x| x.deinit();
        for (p.segs) |x| x.deinit();
        for (p.swa) |x| x.deinit();
        for (p.segs_swa) |x| x.deinit();
        p.dec_2sg.deinit();
        p.segs_2sg.deinit();
        if (p.dspark) |d| d.deinit();
        if (p.sgmm_pipes) |*s| s.deinit();
        if (p.nax_pipes) |*n| n.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.heads == 0 or c.heads % heads_per_sg != 0) return error.BadAttnShape;
}

/// The softmax scale, head_dim^-0.5 in fp32.
pub fn scale() f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

/// Q [rows][heads][512] bf16 (RoPE'd), W and C bf16 rows, I [rows][512] selected, M Meta, SK sinks, CS [pos][64] fp32.
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

pub fn sgmmBind(b: Bind) sgmm.Bind {
    return .{
        .q = .{ .buf = b.q.buf, .off = b.q.off },
        .w = .{ .buf = b.w.buf, .off = b.w.off },
        .c = .{ .buf = b.c.buf, .off = b.c.off },
        .i = .{ .buf = b.i.buf, .off = b.i.off },
        .m = .{ .buf = b.m.buf, .off = b.m.off },
        .sk = .{ .buf = b.sk.buf, .off = b.sk.off },
        .cs = .{ .buf = b.cs.buf, .off = b.cs.off },
        .o = .{ .buf = b.o.buf, .off = b.o.off },
    };
}

pub fn sgmmCall(c: Call) sgmm.Call {
    return .{ .rows = c.rows, .heads = c.heads, .out = if (c.out == .f32) .f32 else .bf16 };
}

pub fn naxBind(b: Bind) nax.Bind {
    return .{
        .q = .{ .buf = b.q.buf, .off = b.q.off },
        .w = .{ .buf = b.w.buf, .off = b.w.off },
        .c = .{ .buf = b.c.buf, .off = b.c.off },
        .i = .{ .buf = b.i.buf, .off = b.i.off },
        .m = .{ .buf = b.m.buf, .off = b.m.off },
        .sk = .{ .buf = b.sk.buf, .off = b.sk.off },
        .cs = .{ .buf = b.cs.buf, .off = b.cs.off },
        .o = .{ .buf = b.o.buf, .off = b.o.off },
    };
}

pub fn naxCall(c: Call) nax.Call {
    return .{ .rows = c.rows, .heads = c.heads, .out = if (c.out == .f32) .f32 else .bf16 };
}

fn bind(e: mtl.ComputeEncoder, b: Bind, c: Call) void {
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale() }, 8);
}

/// Decode rows: any positions and windows, ring or linear; a threadgroup is one row by 2 heads, a simdgroup a chunk.
pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    return encodeDecodeAs(p, e, b, c, c.rows <= prefetch_rows);
}

/// `encodeDecode` with the key prefetch chosen by the caller.
pub fn encodeDecodeAs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, prefetch: bool) !void {
    try check(c);
    e.setPipeline((if (prefetch) p.pf else p.dec)[@backingInt(c.out)]);
    bind(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32 * chunks, 1, 1));
}

/// Sliding-window-only decode (no compressed rows): one simdgroup per head for bf16 outputs.
pub fn encodeDecodeSwa(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    return encodeDecodeSwaAs(p, e, b, c, c.rows <= prefetch_rows);
}

/// `encodeDecodeSwa` with the key prefetch chosen by the caller.
pub fn encodeDecodeSwaAs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, prefetch: bool) !void {
    try check(c);
    if (c.out != .bf16) return encodeDecodeAs(p, e, b, c, prefetch);
    e.setPipeline(p.swa[@intFromBool(prefetch)]);
    bind(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
}

/// Short-context compressed-KV bf16 decode (at most 128 selected keys): two simdgroups with key prefetch.
pub fn encodeDecode2Sg(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.dec_2sg);
    bind(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(64, 1, 1));
}

/// Compressed-KV decode: 1-SG SWA at zero keys, 2-SG at most 128 keys with prefetch, else 5-SG.
pub fn encodeDecodeComp(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, max_keys: u32) !void {
    try check(c);
    const prefetch = c.rows <= prefetch_rows;
    if (c.out == .bf16) {
        if (max_keys == 0) return encodeDecodeSwaAs(p, e, b, c, prefetch);
        if (prefetch and max_keys <= short_keys) return encodeDecode2Sg(p, e, b, c);
    }
    return encodeDecodeAs(p, e, b, c, prefetch);
}

/// Decode rows of several slots, bf16 out: row r over its slot's window and compressed rows (`segs`, `slots` [rows]).
pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs[@intFromBool(prefetch)]);
    bind(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32 * chunks, 1, 1));
}

/// Sliding-window-only decode of several slots, bf16 out: one simdgroup per head.
pub fn encodeDecodeSegsSwa(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs_swa[@intFromBool(prefetch)]);
    bind(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
}

/// Short-context compressed-KV decode of several slots, bf16 out (at most 128 selected keys): two simdgroups.
pub fn encodeDecodeSegs2Sg(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs_2sg);
    bind(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(64, 1, 1));
}

/// Multi-slot compressed-KV decode: 1-SG SWA at zero keys, 2-SG at most 128 keys with prefetch, else 5-SG.
pub fn encodeDecodeSegsComp(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool, max_keys: u32) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    if (max_keys == 0) return encodeDecodeSegsSwa(p, e, b, segs, slots, c, prefetch);
    if (prefetch and max_keys <= short_keys) return encodeDecodeSegs2Sg(p, e, b, segs, slots, c);
    return encodeDecodeSegs(p, e, b, segs, slots, c, prefetch);
}

/// Prompt rows: consecutive positions of one stream over a linear window buffer (`wbase` >= 0); bits equal decode's.
pub fn encodePrompt(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    try checkPromptHeads(c.heads);
    e.setPipeline(p.pre[@backingInt(c.out)]);
    bind(e, b, c);
    const per = prompt_heads_per_sg * prompt_head_groups;
    e.dispatchGroups(mtl.Size.of((c.rows + prompt_rows - 1) / prompt_rows, (c.heads + per - 1) / per, 1), mtl.Size.of(32 * prompt_rows * prompt_head_groups, 1, 1));
}

/// DSpark bidirectional block attention: `asks` blocks of `n` rows sharing each block's ring+block KV rows.
pub fn encodeDspark(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, ring: Ref, asks_ref: Ref, sk: Ref, cs: Ref, o: Ref, asks: u32, n: u32, heads: u32, win: u32) !void {
    const dp = p.dspark orelse return error.BadAttnShape;
    try encodeDsparkPipe(dp, e, q, ring, asks_ref, sk, cs, o, asks, n, heads, win);
}

/// Encode `tf_dsv41_attn_dspark_bf16` on an explicit pipeline handle (shared by runtime and contract tests).
pub fn encodeDsparkPipe(dp: mtl.Pipeline, e: mtl.ComputeEncoder, q: Ref, ring: Ref, asks_ref: Ref, sk: Ref, cs: Ref, o: Ref, asks: u32, n: u32, heads: u32, win: u32) !void {
    if (asks == 0 or n == 0 or n > 16 or heads == 0 or win == 0) return error.BadAttnShape;
    e.setPipeline(dp);
    for ([_]Ref{ q, ring, asks_ref, sk, cs, o }, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
    e.setValue(DsparkArgs{ .asks = asks, .n = n, .heads = heads, .window = win, .scale = scale() }, 6);
    e.dispatchGroups(mtl.Size.of(heads, asks, 1), mtl.Size.of(32 * n, 1, 1));
}

test "prompt accepts complete pairs of checkpoint heads" {
    const Config = @import("dsv41").config.Config;
    const release = try Config.parseMetadata(std.testing.allocator, @embedFile("../fixtures/flash1017-config.json"));
    try shape.check(release.heads);
    try shape.check(2);
    try std.testing.expectError(error.UnsupportedAttentionHeadCount, shape.check(0));
    try std.testing.expectError(error.UnsupportedAttentionHeadCount, shape.check(1));
    try std.testing.expectError(error.UnsupportedAttentionHeadCount, shape.check(release.heads - 1));
}
