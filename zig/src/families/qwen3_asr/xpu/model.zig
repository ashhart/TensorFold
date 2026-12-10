//! Qwen3-ASR on the Intel GPU: the shared tower and Qwen3 schedules over this directory's bindings, one store.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const cfg = @import("../config.zig");
const mel = @import("../mel.zig");
const tower = @import("../tower.zig");
const lm = @import("../lm.zig");
const store = @import("store.zig");
const xtower = @import("tower.zig");
const xlm = @import("lm.zig");

const arena = core.phase_arena;

pub const Dump = xtower.Dump;
pub const Splice = lm.Splice;

pub const Options = struct {
    group: usize = 16, // chunks a convolution pass (4 gives the same bits and 45 MiB less scratch, 7 % slower tower)
    audio_rows: usize, // the longest clip's tower rows
    pass_rows: usize, // the most ids a language model pass takes
    positions: usize, // the most positions the caches hold
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    c: cfg.Config,
    st: store.Store,
    weight_bytes: u64,
    tw: tower.Weights,
    lw: lm.Weights,
    tb: tower.Buffers,
    lb: lm.Buffers,
    tr: xtower.Tower,
    lr: xlm.Lm,
    arena_bytes: usize, // the tower's and the language model's pass scratch, one allocation

    /// The checkpoint at `dir` on the device (every tensor used, unmapped once put), scratch for `o`'s clips, passes.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, r: *xpu.rt.Runtime, dir: []const u8, c: cfg.Config, o: Options) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.c = c;
        m.st = .{ .gpa = gpa, .r = r };
        errdefer m.st.deinit();
        {
            var ck = try core.Checkpoint.openModelLazy(gpa, io, dir);
            defer ck.close();
            const src: store.Source = .{ .ck = &ck };
            var up: store.Unmapping(store.Store) = .{ .st = &m.st, .ck = &ck };
            m.tw = try tower.Weights.load(gpa, c.audio, src, &up, o.group);
            errdefer m.tw.deinit(gpa);
            m.lw = try lm.Weights.load(gpa, c.text, src, &up);
            errdefer m.lw.deinit(gpa);
            if (ck.unused() != 0) return error.UnexpectedTensors;
        }
        errdefer m.tw.deinit(gpa);
        errdefer m.lw.deinit(gpa);
        m.weight_bytes = m.st.bytes;
        var tw: arena.Phase = .{};
        var la: arena.Phase = .{};
        _ = try scratch(c, o, &tw, &la);
        m.arena_bytes = @max(tw.bytes(), la.bytes());
        tw = .{ .base = try m.st.alloc(m.arena_bytes) };
        la = .{ .base = tw.base };
        const s = try scratch(c, o, &tw, &la);
        m.tb = s.tb;
        m.lb = s.lb;
        m.tr = try xtower.Tower.init(r, &m.st);
        errdefer m.tr.deinit();
        m.lr = try xlm.Lm.init(gpa, r, c.text, o.pass_rows, o.positions, &m.st, s.sc);
        return m;
    }

    pub fn deinit(m: *Model) void {
        m.lr.deinit(m.gpa);
        m.tr.deinit();
        m.lw.deinit(m.gpa);
        m.tw.deinit(m.gpa);
        m.st.deinit();
        m.gpa.destroy(m);
    }

    /// The tower over `feats` into `out` [rows, audio.out] bf16, each stage to `sink` when given; the rows returned.
    pub fn encode(m: *Model, feats: mel.Features, out: u64, sink: ?Dump) !usize {
        m.tr.sink = sink;
        defer m.tr.sink = null;
        return tower.encode(&m.tr, m.gpa, m.c.audio, &m.tw, m.tb, feats, out);
    }

    /// One language model pass over `ids` at [pos, pos + ids.len), `audio` spliced in: the greedy next id.
    pub fn forward(m: *Model, ids: []const u32, pos: usize, audio: ?Splice) !u32 {
        return m.forwardDump(ids, pos, audio, null);
    }

    /// A planted fault for tf-qwen3-asr-xpu-forced: every layer's q_norm and k_norm swapped (again: back).
    pub fn swapQkNorms(m: *Model) void {
        for (m.lw.layers) |*l| std.mem.swap(u64, &l.q_norm, &l.k_norm);
    }

    /// forward with its stages (lm_embed, lm_layer{i}, lm_norm) to `sink`.
    pub fn forwardDump(m: *Model, ids: []const u32, pos: usize, audio: ?Splice, sink: ?Dump) !u32 {
        m.lr.sink = sink;
        defer m.lr.sink = null;
        return lm.forward(&m.lr, m.c.text, &m.lw, m.lb, ids, pos, audio);
    }
};

const Scratch = struct { tb: tower.Buffers, lb: lm.Buffers, sc: xlm.Scratch };

/// The pass scratch, the tower's from `tw` and the language model's from `la`: encode, then passes, never at once.
fn scratch(c: cfg.Config, o: Options, tw: anytype, la: anytype) !Scratch {
    return .{
        .tb = try tower.Buffers.alloc(c.audio, o.group, o.audio_rows, tw),
        .lb = try lm.Buffers.alloc(c.text, o.pass_rows, la),
        .sc = try xlm.Scratch.alloc(c.text, o.pass_rows, o.positions, la),
    };
}

/// Each phase's buffers as [offset, bytes] spans: an allocator for the schedules that records what it hands out.
const Spans = struct {
    ph: arena.Phase = .{},
    list: [24][2]usize = undefined,
    n: usize = 0,

    pub fn alloc(s: *Spans, bytes: usize) !u64 {
        const at = try s.ph.alloc(bytes);
        s.list[s.n] = .{ @intCast(at), bytes };
        s.n += 1;
        return at;
    }
};

test "qwen3-asr xpu arena: each phase's buffers disjoint, the arena their larger phase, under 1 GiB" {
    const a06: cfg.Audio = .{ .d = 896, .layers = 18, .heads = 14, .ffn = 3584, .mels = 128, .conv = 480, .out = 1024, .window = 50, .window_infer = 800, .positions = 1500, .conv_chunks = 500 };
    const t06: cfg.Text = .{ .hidden = 1024, .layers = 28, .heads = 16, .kv_heads = 8, .head_dim = 128, .intermediate = 3072, .vocab = 151936, .eps = 1e-6, .theta = 1e6, .context = 65536 };
    var a17 = a06;
    a17.d = 1024;
    a17.layers = 24;
    a17.heads = 16;
    a17.ffn = 4096;
    a17.out = 2048;
    var t17 = t06;
    t17.hidden = 2048;
    t17.intermediate = 6144;
    // 30 s and 5 min clips (13 rows a second of audio), the prompt one pass, 448 new tokens
    for ([_]cfg.Config{ .{ .audio = a06, .text = t06, .audio_token = 1, .audio_start = 2, .audio_end = 3 }, .{ .audio = a17, .text = t17, .audio_token = 1, .audio_start = 2, .audio_end = 3 } }) |c| {
        for ([_]usize{ 390, 3900 }) |rows| for ([_]usize{ 4, 16 }) |group| {
            const o: Options = .{ .group = group, .audio_rows = rows, .pass_rows = rows + 16, .positions = rows + 16 + 449 };
            var sp: [2]Spans = .{ .{}, .{} };
            _ = try scratch(c, o, &sp[0], &sp[1]);
            const total = @max(sp[0].ph.bytes(), sp[1].ph.bytes());
            try std.testing.expect(total < sp[0].ph.bytes() + sp[1].ph.bytes());
            try std.testing.expect(total < 1 << 30);
            for (&sp) |*s| try arena.expectDisjoint(s.list[0..s.n], total);
        };
    }
}
