//! Muse-Glimmer-1.5-30B ModelOpt NVFP4 (W4A16) text weights: lane-packed projections and a raw NVFP4 embed table.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;
const Proj = cuda.qlinear.Weight;
const part = core.modelopt.part;

/// Rows packed per staging strip: a whole number of the lane's 128-row blocks.
pub const strip_rows: usize = 4096;

/// The kernels NVFP4 serving takes: the lane (decode rows), the prompt GEMM, the packer, the embed and tree KV rows.
pub const Ops = struct {
    lane: cuda.qmmf.Lane,
    prompt: cuda.nvfp4.Prompt,
    pack: cuda.modelopt.Packer,
    mod: cuda.Module,
    embed_fn: cuda.Function,
    kv_rows_fn: cuda.Function,

    pub fn load(ctx: *const cuda.Context) !Ops {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(ctx.d, cuda.kernels.muse_glimmer_nvfp4);
        errdefer mod.unload();
        const embed_fn = try mod.function("tf_mg_embed_nvfp4");
        const kv_rows_fn = try mod.function("tf_mg_kv_rows_write");
        var lane = try cuda.qmmf.Lane.load(ctx.d, (try ctx.capability()) / 10);
        errdefer lane.unload();
        var prompt = try cuda.nvfp4.Prompt.load(ctx.d);
        errdefer prompt.unload();
        const pack = try cuda.modelopt.Packer.load(ctx.d);
        return .{ .lane = lane, .prompt = prompt, .pack = pack, .mod = mod, .embed_fn = embed_fn, .kv_rows_fn = kv_rows_fn };
    }

    pub fn unload(o: *Ops) void {
        o.pack.unload();
        o.prompt.unload();
        o.lane.unload();
        o.mod.unload();
        o.* = undefined;
    }

    pub fn linear(o: *const Ops) cuda.qlinear.Linear {
        return .{ .lane = &o.lane, .nvfp4_prompt = &o.prompt };
    }

    /// Decode rows of projections sharing `in`: one grouped launch for each K-slice count, the bits of separate calls.
    pub fn decodeMany(o: *const Ops, s: cuda.Stream, ws: []const Proj, in: cuda.qlinear.Rows, outs: []const u64, rows: usize) !void {
        if (ws.len > group_max or ws.len != outs.len) return error.ShapeMismatch;
        var done: [group_max]bool = @splat(false);
        for (ws, 0..) |w, i| {
            if (done[i]) continue;
            var members: [group_max]Proj = undefined;
            var into: [group_max]u64 = undefined;
            var n: usize = 0;
            for (ws[i..], outs[i..], i..) |v, out, j| {
                if (done[j] or slices(v) != slices(w)) continue;
                members[n] = v;
                into[n] = out;
                n += 1;
                done[j] = true;
            }
            try o.linear().decodeMany(s, members[0..n], in, into[0..n], rows);
        }
    }

    /// bf16 rows [rows, d] = the NVFP4 table's rows `ids` (i32 or u32 tokens below vocab), dequantized.
    pub fn embedRows(o: *const Ops, s: cuda.Stream, ids: u64, e: Embed, out: u64, rows: usize, d: usize) !void {
        if (d % cfg_mod.nvfp4_group_size != 0) return error.InvalidShape;
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ ids, e.codes, e.scales }) |v| a.add(v);
        a.add(e.scale2);
        a.add(out);
        a.add(@as(c_int, @intCast(d)));
        const groups = d / cfg_mod.nvfp4_group_size;
        const grid: cuda.Dim3 = .{ .x = @intCast(rows), .y = @intCast((groups + 255) / 256), .z = 1 };
        try cuda.launch.launch(o.embed_fn, .{ .grid = grid, .block = .{ .x = 256 } }, s, &a);
    }

    /// Copy `rows` tree rows of K and V (`kv_elems` 16-bit values each) to the slots from the device's `base_dev` on.
    pub fn writeKvRows(o: *const Ops, s: cuda.Stream, rows: u32, k: u64, v: u64, k_cache: u64, v_cache: u64, base_dev: u64, kv_slots: u64, ring_window: u32, kv_elems: u32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ k, v, k_cache, v_cache, base_dev }) |p| a.add(p);
        a.add(@as(i64, @intCast(kv_slots)));
        a.add(@as(i32, @intCast(ring_window)));
        a.add(@as(i32, @intCast(kv_elems)));
        try cuda.launch.launch(o.kv_rows_fn, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Lane slice partials one call over at most `rows` decode rows of `w` needs (0: none).
    pub fn partBytes(o: *const Ops, rows: usize, w: Proj) usize {
        const q = switch (w) {
            .nvfp4 => |q| q,
            else => return 0,
        };
        var most: usize = 0;
        for (1..rows + 1) |m| most = @max(most, o.lane.partBytes(m, q));
        return most;
    }
};

/// Projections one grouped decode launch takes (qmmf_many.zig).
const group_max = 4;

/// An NVFP4 projection's K slices; 0 for any other format, which never shares a grouped launch.
fn slices(w: Proj) u32 {
    return if (w == .nvfp4) cuda.qmmf.slices(w.nvfp4) else 0;
}

/// The NVFP4 embedding table as stored: codes [vocab, hidden / 2], e4m3 scales [vocab, hidden / 16], weight_scale_2.
pub const Embed = struct {
    codes: u64 = 0,
    scales: u64 = 0,
    scale2: f32 = 0,
};

/// One decoder layer: BF16 norms as stored and eight lane-packed NVFP4 projections.
pub const Layer = struct {
    input_layernorm: u64 = 0,
    post_attention_layernorm: u64 = 0,
    pre_feedforward_layernorm: u64 = 0,
    post_feedforward_layernorm: u64 = 0,
    q_proj: Proj = undefined,
    k_proj: Proj = undefined,
    v_proj: Proj = undefined,
    gate_proj: Proj = undefined,
    o_proj: Proj = undefined,
    mlp_gate_proj: Proj = undefined,
    mlp_up_proj: Proj = undefined,
    mlp_down_proj: Proj = undefined,
};

pub const Nvfp4Weights = struct {
    gpa: std.mem.Allocator,
    embed: Embed = .{},
    final_norm: u64 = 0,
    lm_head: Proj = undefined,
    layers: []Layer = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    device_bytes: u64 = 0,

    pub fn deinit(w: *Nvfp4Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }
};

/// Device buffers a load appends to, with their byte count.
pub const Sink = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    buffers: *std.ArrayList(DeviceBuffer),
    bytes: *u64,

    pub fn alloc(k: Sink, len: usize) !u64 {
        var b = try DeviceBuffer.alloc(k.d, @max(len, 256));
        errdefer b.free();
        try k.buffers.append(k.gpa, b);
        k.bytes.* += len;
        return b.ptr;
    }

    pub fn upload(k: Sink, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(k.d, bytes);
        errdefer b.free();
        try k.buffers.append(k.gpa, b);
        k.bytes.* += bytes.len;
        return b.ptr;
    }
};

/// The part of an [n, k] projection a rank packs: rows [row0, row0 + rows), inputs [col0, col0 + cols) (null: all).
pub const Cut = struct { row0: usize = 0, rows: ?usize = null, col0: usize = 0, cols: ?usize = null };

/// Rank `tp.rank`'s cut of module `which` (ModuleNames.suffixes order) at --tp: heads, MLP rows, o and down inputs.
pub fn cutOf(full: *const Config, tp: cfg_mod.Tp, which: usize) Cut {
    if (tp.world == 1) return .{};
    const w: usize = tp.world;
    const r: usize = tp.rank;
    const q = full.heads * full.head_dim / w;
    const i = full.intermediate / w;
    const kv_rows = @max(1, full.kv_heads / w) * full.head_dim;
    const kv0 = tp.kvHead0(full.kv_heads) * full.head_dim;
    return switch (which) {
        0, 3 => .{ .row0 = r * q, .rows = q },
        1, 2 => .{ .row0 = kv0, .rows = kv_rows },
        4 => .{ .col0 = r * q, .cols = q },
        5, 6 => .{ .row0 = r * i, .rows = i },
        else => .{ .col0 = r * i, .cols = i },
    };
}

/// K slices a TP shard pins so decode sums match single-rank (null: unsharded).
pub fn shardSplitK(full_n: usize, full_k: usize, rows: usize, cols: usize) ?u32 {
    if (rows == full_n and cols == full_k) return null;
    const full_sk = cuda.qmmf.splitK(full_n, full_k);
    if (cols == full_k) return full_sk;
    if (cols == 0 or cols > full_k or full_k % cols != 0) return null;
    const world: u32 = @intCast(full_k / cols);
    return if (full_sk >= world and full_sk % world == 0) full_sk / world else 1;
}

/// Packs NVFP4 projections strip by strip through one reusable staging buffer.
pub const Stage = struct {
    gpa: std.mem.Allocator,
    ops: *const Ops,
    s: cuda.Stream,
    buf: DeviceBuffer,
    max_k: usize,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, ops: *const Ops, max_k: usize) !Stage {
        const buf = try DeviceBuffer.alloc(d, strip_rows * (max_k / 2 + max_k / cfg_mod.nvfp4_group_size));
        return .{ .gpa = gpa, .ops = ops, .s = s, .buf = buf, .max_k = max_k };
    }

    pub fn deinit(st: *Stage) void {
        st.buf.free();
        st.* = undefined;
    }

    /// `module` read as NVFP4 [n, k] (input_scale, if stored, read and unused: activations stay BF16), `cut` packed.
    pub fn load(st: *Stage, sink: Sink, ck: *core.Checkpoint, module: []const u8, n: usize, k: usize, cut: Cut) !Proj {
        const p = try part.read(ck, module, .{ .kind = .nvfp4, .n = n, .k = k, .positive = true });
        const blocks = p.blocks orelse return error.UnexpectedTensor;
        const rows = cut.rows orelse n;
        const cols = cut.cols orelse k;
        const g = cfg_mod.nvfp4_lane_inputs;
        if (cols == 0 or cols > st.max_k or cols % g != 0 or cut.col0 % g != 0 or cut.col0 + cols > k or cut.row0 + rows > n) return error.InvalidShape;
        const npad = cuda.nvfp4.padded(rows);
        const words = try sink.alloc(npad * (cols / 2));
        const tiles = try sink.alloc(npad * (cols / cfg_mod.nvfp4_group_size));
        const cb = cols / 2;
        const sb = cols / cfg_mod.nvfp4_group_size;
        var r0: usize = 0;
        while (r0 < rows) : (r0 += strip_rows) {
            const take = @min(strip_rows, rows - r0);
            try st.stageRows(p.weight.bytes, k / 2, cut.row0 + r0, take, cut.col0 / 2, cb, 0);
            try st.stageRows(blocks.bytes, k / cfg_mod.nvfp4_group_size, cut.row0 + r0, take, cut.col0 / cfg_mod.nvfp4_group_size, sb, take * cb);
            const tile = (r0 / 64) * (cols / 64);
            try st.ops.pack.fp4Lane(st.s, st.buf.ptr, st.buf.ptr + take * cb, words + tile * 2048, tiles + tile * 256, take, cols);
            try st.s.synchronize();
        }
        var w = cuda.nvfp4.weight(words, tiles, p.scale, rows, cols);
        if (shardSplitK(n, k, rows, cols)) |sk| w = try cuda.qmmf.pinned(w, sk);
        return .{ .nvfp4 = w };
    }

    /// Rows [row0, row0 + rows) of a [*, pitch]-byte tensor, bytes [col0, col0 + width) of each, to the stage at `at`.
    fn stageRows(st: *Stage, bytes: []const u8, pitch: usize, row0: usize, rows: usize, col0: usize, width: usize, at: usize) !void {
        if (col0 == 0 and width == pitch) return st.buf.upload(at, bytes[row0 * pitch ..][0 .. rows * width]);
        const tmp = try st.gpa.alloc(u8, rows * width);
        defer st.gpa.free(tmp);
        for (0..rows) |r| @memcpy(tmp[r * width ..][0..width], bytes[(row0 + r) * pitch + col0 ..][0..width]);
        try st.buf.upload(at, tmp);
    }
};

/// Load the NVFP4 text weights: raw embed table, final norm, packed lm_head, then each layer's norms and projections.
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, ops: *const Ops, cfg: *const Config, tp: cfg_mod.Tp, ck: *core.Checkpoint) !Nvfp4Weights {
    var w: Nvfp4Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    const sink: Sink = .{ .gpa = gpa, .d = d, .buffers = &w.buffers, .bytes = &w.device_bytes };
    const h = cfg.hidden;
    var stage = try Stage.init(gpa, d, s, ops, @max(@max(h, cfg.intermediate), cfg.heads * cfg.head_dim));
    defer stage.deinit();
    var names = ModuleNames.init(cfg);
    var nb: [256]u8 = undefined;
    const pfx = cfg.tensorPrefix();
    const em = names.next().?;
    const ep = try part.read(ck, em.name(&names.buf), .{ .kind = .nvfp4, .n = em.n, .k = em.k, .positive = true });
    const blocks = ep.blocks orelse return error.UnexpectedTensor;
    w.embed = .{ .codes = try sink.upload(ep.weight.bytes), .scales = try sink.upload(blocks.bytes), .scale2 = ep.scale };
    w.final_norm = try sink.upload((try ck.expect(try std.fmt.bufPrint(&nb, "{s}norm.weight", .{pfx}), .bf16, &.{h})).bytes);
    const hm = names.next().?;
    // the lm_head lives on rank 0, which alone emits logits and drafts; the others mark its tensors read
    if (tp.rank == 0) w.lm_head = try stage.load(sink, ck, hm.name(&names.buf), hm.n, hm.k, .{}) else {
        _ = try part.read(ck, hm.name(&names.buf), .{ .kind = .nvfp4, .n = hm.n, .k = hm.k, .positive = true });
    }
    w.layers = try gpa.alloc(Layer, cfg.layers);
    @memset(w.layers, .{});
    for (w.layers, 0..) |*ly, li| {
        const norms = [_]*u64{ &ly.input_layernorm, &ly.post_attention_layernorm, &ly.pre_feedforward_layernorm, &ly.post_feedforward_layernorm };
        for (norm_names, norms) |nn, dst| {
            const t = try ck.expect(try std.fmt.bufPrint(&nb, "{s}layers.{d}.{s}", .{ pfx, li, nn }), .bf16, &.{h});
            dst.* = try sink.upload(t.bytes);
        }
        const projs = [_]*Proj{ &ly.q_proj, &ly.k_proj, &ly.v_proj, &ly.gate_proj, &ly.o_proj, &ly.mlp_gate_proj, &ly.mlp_up_proj, &ly.mlp_down_proj };
        for (projs) |dst| {
            const m = names.next().?;
            dst.* = try stage.load(sink, ck, m.name(&names.buf), m.n, m.k, cutOf(cfg, tp, m.which));
        }
    }
    return w;
}

/// Fail closed unless every text module a MIXED_PRECISION recipe names is NVFP4 or W4A16_NVFP4 in groups of 16.
pub fn checkRecipes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, cfg: *const Config) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(text);
    if (!try isMixed(gpa, text)) return;
    var why: core.modelopt.Why = .{};
    var r = core.modelopt.admitRecipes(gpa, text, &why) catch |err| switch (err) {
        error.UnsupportedQuant, error.NotModelOpt => return error.UnsupportedDtype,
        else => return err,
    };
    defer r.deinit();
    var names = ModuleNames.init(cfg);
    while (names.next()) |m| {
        const recipe = r.of(m.name(&names.buf)) orelse return error.UnsupportedDtype;
        if (recipe != .nvfp4 and recipe != .w4a16_nvfp4) return error.UnsupportedDtype;
    }
}

/// Whether config.json's ModelOpt block (top level, else text_config's) is MIXED_PRECISION.
fn isMixed(gpa: std.mem.Allocator, text: []const u8) !bool {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    const mo = core.modelopt;
    const top = mo.object(parsed.value) orelse return false;
    for ([_]?std.json.ObjectMap{ top, mo.object(top.get("text_config")) }) |src| {
        const q = mo.object((src orelse continue).get("quantization_config")) orelse continue;
        return std.mem.eql(u8, mo.text(q.get("quant_algo")) orelse "", "MIXED_PRECISION");
    }
    return false;
}

/// The text modules NVFP4 serving reads, in load order, with their [n, k].
pub const ModuleNames = struct {
    cfg: *const Config,
    at: usize = 0,
    buf: [256]u8 = undefined,

    pub const suffixes = [_][]const u8{
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
        "self_attn.o_proj", "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj",
    };

    pub const Module = struct {
        layer: ?usize,
        which: usize,
        n: usize,
        k: usize,
        pfx: []const u8,

        pub fn name(m: Module, buf: *[256]u8) []const u8 {
            const l = m.layer orelse {
                if (m.which == 0) return std.fmt.bufPrint(buf, "{s}embed_tokens", .{m.pfx}) catch unreachable;
                return "lm_head";
            };
            return std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ m.pfx, l, suffixes[m.which] }) catch unreachable;
        }
    };

    pub fn init(cfg: *const Config) ModuleNames {
        return .{ .cfg = cfg };
    }

    pub fn next(it: *ModuleNames) ?Module {
        const c = it.cfg;
        const h = c.hidden;
        const q = c.heads * c.head_dim;
        const kv = c.kv_heads * c.head_dim;
        const i = c.intermediate;
        defer it.at += 1;
        if (it.at < 2) return .{ .layer = null, .which = it.at, .n = c.vocab, .k = h, .pfx = c.tensorPrefix() };
        const j = it.at - 2;
        if (j >= c.layers * suffixes.len) return null;
        const w = j % suffixes.len;
        const nk = [_][2]usize{ .{ q, h }, .{ kv, h }, .{ kv, h }, .{ q, h }, .{ h, q }, .{ i, h }, .{ i, h }, .{ h, i } };
        return .{ .layer = j / suffixes.len, .which = w, .n = nk[w][0], .k = nk[w][1], .pfx = c.tensorPrefix() };
    }
};

/// Validate NVFP4 text tensors and BF16 norms from safetensors headers; returns the ignored vision tensor count.
pub fn validate(cfg: *const Config, ck: *const core.Checkpoint) !usize {
    var ignored: usize = 0;
    for (ck.files.items) |*f| for (f.names.keys()) |name| {
        if (layout.isVisionTensor(name)) ignored += 1;
    };
    var names = ModuleNames.init(cfg);
    var nb: [256]u8 = undefined;
    while (names.next()) |m| {
        const base = m.name(&names.buf);
        try expectMeta(ck, try std.fmt.bufPrint(&nb, "{s}.weight", .{base}), .u8, &.{ m.n, m.k / 2 });
        try expectMeta(ck, try std.fmt.bufPrint(&nb, "{s}.weight_scale", .{base}), .f8_e4m3, &.{ m.n, m.k / cfg_mod.nvfp4_group_size });
        try expectScalar(ck, try std.fmt.bufPrint(&nb, "{s}.weight_scale_2", .{base}));
    }
    const pfx = cfg.tensorPrefix();
    try expectMeta(ck, try std.fmt.bufPrint(&nb, "{s}norm.weight", .{pfx}), .bf16, &.{cfg.hidden});
    for (0..cfg.layers) |li| for (norm_names) |nn| {
        try expectMeta(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.{s}", .{ pfx, li, nn }), .bf16, &.{cfg.hidden});
    };
    return ignored;
}

pub const norm_names = [_][]const u8{
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
};

fn findMeta(ck: *const core.Checkpoint, name: []const u8) ?@TypeOf(ck.files.items[0].names.values()[0]) {
    for (ck.files.items) |*f| if (f.names.get(name)) |m| return m;
    return null;
}

fn expectMeta(ck: *const core.Checkpoint, name: []const u8, dt: core.checkpoint.DType, shape: []const usize) !void {
    const m = findMeta(ck, name) orelse return error.MissingTensor;
    if (m.dtype != dt or m.rank != shape.len) return error.InvalidShape;
    for (shape, 0..) |v, i| if (m.shape[i] != v) return error.InvalidShape;
}

fn expectScalar(ck: *const core.Checkpoint, name: []const u8) !void {
    const m = findMeta(ck, name) orelse return error.MissingTensor;
    if (m.dtype != .f32 or m.rank > 1 or (m.rank == 1 and m.shape[0] != 1)) return error.InvalidShape;
}
