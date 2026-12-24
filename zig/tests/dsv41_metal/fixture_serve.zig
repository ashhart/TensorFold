//! The tiny model served on Metal: prompt split, Engram before it, a DSpark drafter; its serve.Metal over the rig.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const fixture = @import("fixture.zig");
const ff = @import("fixture_fwd.zig");

pub const limit = 1280;

/// The prompt model (ced's split at layer 4, Engram at 1 and 3) with fixture.dsparkConfig's drafter.
pub fn config() host.config.Config {
    var c = fixture.promptConfig();
    const d = fixture.dsparkConfig();
    c.mtp_layers = d.mtp_layers;
    c.dspark_block = d.dspark_block;
    c.dspark_noise_token = d.dspark_noise_token;
    c.dspark_markov_rank = d.dspark_markov_rank;
    c.dspark_experts = d.dspark_experts;
    c.dspark_topk = d.dspark_topk;
    return c;
}

/// The rig (weights, Engram rows and hashes) and the drafter's weights the served model borrows.
const Held = struct {
    a: std.mem.Allocator,
    f: *ff.Fwd,
    w: pkg.dspark.Weights,
    /// a residency owner as the weights' (Opts.resident), its own buffer and the bytes it held before the target's
    res: ?mtl.resident.Resident = null,
    own: ?mtl.Buffer = null,
    base: u64 = 0,

    fn close(ctx: *anyopaque) void {
        const h: *Held = @ptrCast(@alignCast(ctx));
        if (h.res) |*r| {
            resident_left = r.held.bytes == h.base;
            r.deinit();
        }
        if (h.own) |b| b.deinit();
        h.w.deinit();
        h.f.deinit();
        h.a.destroy(h);
    }
};

/// `pool`: TF_DSV41_POOL_TOKENS (null: `limit` positions a slot); `mixed`: an EXL3 target, release-format drafter.
pub const Opts = struct { mixed: bool = false, slots: u32 = 4, drafts: bool = true, cache_bytes: u64 = 0, chunk: u32 = 64, solo_chunk: u32 = 0, resident: bool = false, steps: bool = false, decode_share: ?f64 = null, early: bool = true, block: ?u32 = null, rank: ?u32 = null, gpu_chain: bool = false, narrow: u32 = 0, round_prof: bool = false, pool: ?u64 = null };

/// Set when a model opened with a residency owner closes: every buffer the target joined to it had left.
pub var resident_left: ?bool = null;

/// The tiny model from `seed` served on this GPU; the returned model owns the rig (closed with it).
pub fn open(a: std.mem.Allocator, io: std.Io, seed: u64, o: Opts) !*pkg.serve.Metal {
    const h = try a.create(Held);
    errdefer a.destroy(h);
    h.* = .{ .a = a, .f = undefined, .w = undefined };
    var cfg = config();
    if (o.block) |b| cfg.dspark_block = b;
    if (o.rank) |k| cfg.dspark_markov_rank = k;
    if (o.mixed) cfg.format = .exl3;
    h.f = try ff.Fwd.initWith(a, io, cfg, limit, seed);
    errdefer h.f.deinit();
    const r = h.f.r;
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const img = try fixture.imageStored(a, &r.c, seed, if (o.mixed) .release_fp8 else r.c.format);
        defer a.free(img);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        var pack = try host.pack.Pack.open(a, io, dir);
        defer pack.deinit();
        h.w = try pkg.dspark.loadWeights(a, io, r.device, &pack, &r.c);
    }
    errdefer h.w.deinit();
    if (o.resident) {
        h.own = try r.device.buffer(64, mtl.ResourceOptions.shared);
        h.res = try mtl.resident.Resident.hold(a, io, r.device, r.queue, &.{h.own.?}, "dsv41 fixture");
        if (h.res) |*x| h.base = x.held.bytes;
    }
    const env: pkg.target.Env = .{ .device = r.device, .queue = r.queue, .c = &r.c, .p = &r.p, .tables = &r.tables, .s = &r.s, .model = h.f.model(), .lookup = h.f.lookup() };
    const parts: pkg.serve.Parts = .{ .env = env, .top = &r.top.?, .dspark = &h.w, .owner = .{ .ctx = h, .close = Held.close }, .resident = if (h.res) |*x| x else null };
    var why: []const u8 = "";
    var buf: [320]u8 = undefined;
    const ps = try pkg.pool.setting(o.pool, o.slots, limit, &why, &buf);
    return pkg.serve.Metal.open(a, parts, .{ .slots = o.slots, .limit = limit, .drafts = o.drafts, .cache_bytes = o.cache_bytes, .prompt = .{ .chunk = o.chunk, .solo_chunk = o.solo_chunk }, .steps = o.steps, .decode_share = o.decode_share, .early = o.early, .gpu_chain = o.gpu_chain, .narrow = o.narrow, .round_prof = o.round_prof, .pool = ps });
}

/// Closes a model `open` made (the served engine closes its own through serve_lanes).
pub fn close(m: *pkg.serve.Metal) void {
    const md = m.model();
    md.close(md.ptr);
}
