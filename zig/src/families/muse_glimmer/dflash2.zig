//! Muse Glimmer 1.5 DFlash-2 drafter lifecycle, weight sharding, and lanes.Drafter vtable.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const tp = @import("tp.zig");
const dc = @import("dflash2_config.zig");
const run = @import("dflash2_run.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const bfr = core.bf16_round;

pub const DConfig = dc.DConfig;
pub const block = dc.block;
pub const draft_depth = dc.draft_depth;
pub const head_dim = dc.head_dim;
pub const num_layers = dc.num_layers;
pub const num_taps = dc.num_taps;
pub const max_batch = dc.max_batch;
pub const absorb_rows = dc.absorb_rows;
pub const max_pieces = dc.max_pieces;
pub const laneBytesFor = dc.laneBytesFor;
pub const laneBytes = dc.laneBytes;
pub const streamBytesFor = dc.streamBytesFor;
pub const streamBytes = dc.streamBytes;
pub const selWalk = dc.selWalk;

const windows = dc.windows;
const PrepSeg = dc.PrepSeg;
const AttnSeg = dc.AttnSeg;
const DLayer = dc.DLayer;
const DKernels = dc.DKernels;
const Lane = dc.Lane;
const Piece = dc.Piece;

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    m: *mdl.Model,
    tk: *const kern.Kernels,
    s: cuda.Stream,
    cfg: DConfig,
    rank: usize = 0,
    world: usize = 1,
    heads: usize = 32,
    kv_heads: usize = 8,
    inter: usize = c.intermediate,
    dk: DKernels,

    // Weights
    fc: wts.Proj,
    hidden_norm: u64, // bf16 [hidden]
    norm_bf16: u64, // bf16 [hidden] (for candidate_selector)
    norm_head_f32: u64, // f32 [hidden] = norm * output_multiplier (for lm_head)
    sel_proj: wts.Proj, // bf16 [256, 6656]
    layers: [num_layers]DLayer,
    w_bufs: std.ArrayList(DeviceBuffer) = .empty,
    w_bytes: usize = 0,
    pred_cb: []u16, // host bf16 [vocab, 256]
    succ_cb: []u16, // host bf16 [vocab, 256]

    // Scratch buffers (fixed for max_batch streams and absorb_rows)
    inv: u64 = 0, // f32 [64]
    ids: u64 = 0, // i32 [max_batch * block]
    resid: u64 = 0, // bf16 [max_batch * block, hidden]
    x: u64 = 0, // bf16 [max_batch * block, hidden]
    xc: u64 = 0, // bf16 [max_batch * block, hidden]
    y: u64 = 0, // bf16 [max_batch * block, hidden]
    yc: u64 = 0, // bf16 [max_batch * block, hidden]
    dyn: u64 = 0, // bf16 [max_batch * block, 1664]
    q_raw: u64 = 0, // bf16 [max_batch * block, 4096]
    k_raw: u64 = 0, // bf16 [max_batch * block, 1024]
    v_raw: u64 = 0, // bf16 [max_batch * block, 1024]
    kv_pack: u64 = 0, // bf16 [absorb_rows, 2048] (shared for absorb and block k|v pack)
    q_rot: u64 = 0, // bf16 [max_batch * block, 4096]
    att: u64 = 0, // bf16 [max_batch * block, 4096]
    pm: u64 = 0, // f32 [max_batch * 32 * 16 * 18]
    pl: u64 = 0, // f32 [max_batch * 32 * 16 * 18]
    po: u64 = 0, // f32 [max_batch * 32 * 16 * 18 * 128]
    mg: u64 = 0, // bf16 [max_batch * block, inter]
    mu: u64 = 0, // bf16 [max_batch * block, inter]
    act: u64 = 0, // bf16 [max_batch * block, inter]
    tk_head: u64 = 0, // bf16 [max_batch * draft_depth, hidden]
    tk_sel: u64 = 0, // bf16 [max_batch * draft_depth, hidden]
    logits: u64 = 0, // bf16 [max_batch * draft_depth, vocab]
    logits_loc: u64 = 0, // bf16 [max_batch * draft_depth, vocab_local] (TP > 1)
    logits_gather: u64 = 0, // bf16 [world, max_batch * draft_depth, vocab_local] (TP > 1)
    vals: u64 = 0, // f32 [max_batch * draft_depth, 16]
    top_ids: u64 = 0, // u32 [max_batch * draft_depth, 16]
    hid: u64 = 0, // bf16 [max_batch * draft_depth, 256]
    fcx: u64 = 0, // bf16 [absorb_rows, hidden]
    hctx: u64 = 0, // bf16 [absorb_rows, hidden]
    k_abs: u64 = 0, // bf16 [absorb_rows, 1024]
    v_abs: u64 = 0, // bf16 [absorb_rows, 1024]
    psegs: u64 = 0, // PrepSeg [layers * max_batch]
    asegs: u64 = 0, // AttnSeg [layers * max_batch]
    csegs: u64 = 0, // PrepSeg [layers * max_pieces]
    part: u64 = 0, // qmmf slice partials
    s_bufs: std.ArrayList(DeviceBuffer) = .empty,

    // Runtime state
    lanes: std.AutoHashMapUnmanaged(*const Stream, *Lane) = .empty,
    pool: std.ArrayList(*Lane) = .empty,
    by_id: std.ArrayList(*Lane) = .empty,
    pieces: std.ArrayList(Piece) = .empty,
    abs_rows: usize = 0,
    made: usize = 0,
    step_ms: f64 = 0,
    costs: [windows]lanes.config.Cost = undefined,
    n_costs: usize = 0,
    graphs: [max_batch + 1]?cuda.graph.Exec = @splat(null),

    fn allocS(dr_: *Drafter, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(dr_.d, @max(bytes, 256));
        errdefer {
            var x_ = b;
            x_.free();
        }
        try dr_.s_bufs.append(dr_.gpa, b);
        return b.ptr;
    }

    fn uploadW(dr_: *Drafter, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(dr_.d, bytes);
        errdefer {
            var x_ = b;
            x_.free();
        }
        try dr_.w_bufs.append(dr_.gpa, b);
        dr_.w_bytes += bytes.len;
        return b.ptr;
    }

    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, m: *mdl.Model, tk: *const kern.Kernels, s: cuda.Stream, dir: []const u8) !*Drafter {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_txt = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
        defer gpa.free(cfg_txt);
        const cfg = try DConfig.parse(gpa, cfg_txt);

        const rank = m.w.rank;
        const world = m.w.world;
        const heads_loc = cfg.heads / world;
        const kv_heads_loc = cfg.kv_heads / world;
        const inter_loc = cfg.inter / world;

        const self = try gpa.create(Drafter);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .m = m,
            .tk = tk,
            .s = s,
            .cfg = cfg,
            .rank = rank,
            .world = world,
            .heads = heads_loc,
            .kv_heads = kv_heads_loc,
            .inter = inter_loc,
            .dk = try DKernels.load(d),
            .fc = undefined,
            .hidden_norm = 0,
            .norm_bf16 = 0,
            .norm_head_f32 = 0,
            .sel_proj = undefined,
            .layers = undefined,
            .pred_cb = &.{},
            .succ_cb = &.{},
        };
        errdefer self.deinit();

        var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();

        var stage = try DeviceBuffer.alloc(d, @max(cfg.hidden * num_taps * cfg.hidden / 2, cfg.inter * cfg.hidden * 2) + 4096);
        defer stage.free();

        self.fc = try wts.loadProj(gpa, d, s, tk, &ck, &stage, "fc", cfg.hidden, num_taps * cfg.hidden, &self.w_bufs, &self.w_bytes);
        self.hidden_norm = try self.uploadW((try ck.expect("hidden_norm.weight", .bf16, &.{cfg.hidden})).bytes);
        const nt = try ck.expect("norm.weight", .bf16, &.{cfg.hidden});
        self.norm_bf16 = try self.uploadW(nt.bytes);
        {
            const f = try gpa.alloc(f32, cfg.hidden);
            defer gpa.free(f);
            const mult = m.w.config.output_multiplier;
            for (f, 0..) |*o, i| o.* = bfr.value(std.mem.readInt(u16, nt.bytes[2 * i ..][0..2], .little)) * mult;
            self.norm_head_f32 = try self.uploadW(std.mem.sliceAsBytes(f));
        }
        self.sel_proj = try wts.loadProj(gpa, d, s, tk, &ck, &stage, "candidate_selector.hidden_projection", cfg.sel_rank, cfg.hidden, &self.w_bufs, &self.w_bytes);

        const pc = try ck.expect("candidate_selector.predecessor_codebook", .bf16, &.{ cfg.vocab, cfg.sel_rank });
        const sc = try ck.expect("candidate_selector.successor_codebook", .bf16, &.{ cfg.vocab, cfg.sel_rank });
        self.pred_cb = try gpa.alloc(u16, cfg.vocab * cfg.sel_rank);
        self.succ_cb = try gpa.alloc(u16, cfg.vocab * cfg.sel_rank);
        @memcpy(std.mem.sliceAsBytes(self.pred_cb), pc.bytes);
        @memcpy(std.mem.sliceAsBytes(self.succ_cb), sc.bytes);

        const q_w_full = cfg.heads * cfg.head_dim;
        const kv_w_full = cfg.kv_heads * cfg.head_dim;
        const q_w = heads_loc * cfg.head_dim;
        const kv_w = kv_heads_loc * cfg.head_dim;
        const dyn_w = 2 * cfg.conv_k * (cfg.hidden / cfg.conv_g);
        const row_kind: wts.ShardKind = if (world > 1) .row else .full;
        const col_kind: wts.ShardKind = if (world > 1) .col else .full;
        var nb: [160]u8 = undefined;
        for (0..cfg.layers) |i| {
            var L: DLayer = undefined;
            L.in_norm = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{i}), .bf16, &.{cfg.hidden})).bytes);
            L.post_norm = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{i}), .bf16, &.{cfg.hidden})).bytes);
            L.q_norm = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{i}), .bf16, &.{cfg.head_dim})).bytes);
            L.k_norm = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{i}), .bf16, &.{cfg.head_dim})).bytes);
            L.q = try wts.loadProjSharded(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj", .{i}), q_w_full, cfg.hidden, row_kind, rank, world, &self.w_bufs, &self.w_bytes);
            L.k = try wts.loadProjSharded(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj", .{i}), kv_w_full, cfg.hidden, row_kind, rank, world, &self.w_bufs, &self.w_bytes);
            L.v = try wts.loadProjSharded(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj", .{i}), kv_w_full, cfg.hidden, row_kind, rank, world, &self.w_bufs, &self.w_bytes);
            L.o = try wts.loadProjSharded(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj", .{i}), cfg.hidden, q_w_full, col_kind, rank, world, &self.w_bufs, &self.w_bytes);
            L.gate = try wts.loadProjSharded(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj", .{i}), cfg.inter, cfg.hidden, row_kind, rank, world, &self.w_bufs, &self.w_bytes);
            L.up = try wts.loadProjSharded(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj", .{i}), cfg.inter, cfg.hidden, row_kind, rank, world, &self.w_bufs, &self.w_bytes);
            L.down = try wts.loadProjSharded(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj", .{i}), cfg.hidden, cfg.inter, col_kind, rank, world, &self.w_bufs, &self.w_bytes);
            L.aconv.proj = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection", .{i}), dyn_w, cfg.hidden, &self.w_bufs, &self.w_bytes);
            L.aconv.base = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{i}), .bf16, &.{ 2, cfg.conv_k, cfg.hidden })).bytes);
            L.mconv.proj = try wts.loadProj(gpa, d, s, tk, &ck, &stage, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection", .{i}), dyn_w, cfg.hidden, &self.w_bufs, &self.w_bytes);
            L.mconv.base = try self.uploadW((try ck.expect(try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{i}), .bf16, &.{ 2, cfg.conv_k, cfg.hidden })).bytes);
            self.layers[i] = L;
        }

        // Allocate scratch buffers
        const max_r = max_batch * block;
        const max_n1 = max_batch * draft_depth;
        const parts = max_batch * heads_loc * block * cfg.attnChunks();
        self.inv = try self.allocS(head_dim / 2 * 4);
        const inv = mdl.inverseFrequencies(cfg.theta);
        try (DeviceBuffer{ .d = d, .ptr = self.inv, .len = inv.len * 4, .borrowed = true }).upload(0, std.mem.sliceAsBytes(&inv));

        self.ids = try self.allocS(max_r * 4);
        self.resid = try self.allocS(max_r * cfg.hidden * 2);
        self.x = try self.allocS(max_r * cfg.hidden * 2);
        self.xc = try self.allocS(max_r * cfg.hidden * 2);
        self.y = try self.allocS(max_r * cfg.hidden * 2);
        self.yc = try self.allocS(max_r * cfg.hidden * 2);
        self.dyn = try self.allocS(max_r * dyn_w * 2);
        self.q_raw = try self.allocS(max_r * q_w * 2);
        self.k_raw = try self.allocS(max_r * kv_w * 2);
        self.v_raw = try self.allocS(max_r * kv_w * 2);
        self.kv_pack = try self.allocS(@as(usize, @max(absorb_rows, max_r)) * 2 * kv_w * 2);
        self.q_rot = try self.allocS(max_r * q_w * 2);
        self.att = try self.allocS(max_r * q_w * 2);
        self.pm = try self.allocS(parts * 4);
        self.pl = try self.allocS(parts * 4);
        self.po = try self.allocS(parts * head_dim * 4);
        self.mg = try self.allocS(max_r * inter_loc * 2);
        self.mu = try self.allocS(max_r * inter_loc * 2);
        self.act = try self.allocS(max_r * inter_loc * 2);
        self.tk_head = try self.allocS(max_n1 * cfg.hidden * 2);
        self.tk_sel = try self.allocS(max_n1 * cfg.hidden * 2);
        self.logits = try self.allocS(max_n1 * cfg.vocab * 2);
        if (world > 1) {
            self.logits_loc = try self.allocS(max_n1 * m.w.vocab_local * 2);
            self.logits_gather = try self.allocS(max_n1 * cfg.vocab * 2);
        }
        self.vals = try self.allocS(max_n1 * cfg.sel_top_k * 4);
        self.top_ids = try self.allocS(max_n1 * cfg.sel_top_k * 4);
        self.hid = try self.allocS(max_n1 * cfg.sel_rank * 2);
        self.fcx = try self.allocS(absorb_rows * cfg.hidden * 2);
        self.hctx = try self.allocS(absorb_rows * cfg.hidden * 2);
        self.k_abs = try self.allocS(absorb_rows * kv_w * 2);
        self.v_abs = try self.allocS(absorb_rows * kv_w * 2);
        self.psegs = try self.allocS(cfg.layers * max_batch * @sizeOf(PrepSeg));
        self.asegs = try self.allocS(cfg.layers * max_batch * @sizeOf(AttnSeg));
        self.csegs = try self.allocS(cfg.layers * max_pieces * @sizeOf(PrepSeg));

        var max_part: usize = 0;
        for (1..@as(usize, @max(max_r, absorb_rows)) + 1) |rows| {
            if (rows <= max_r) {
                max_part = @max(max_part, partOf(tk, rows, m.w.head));
                max_part = @max(max_part, partOf(tk, rows, self.sel_proj));
                for (self.layers) |L| {
                    for ([_]wts.Proj{ L.q, L.k, L.v, L.o, L.gate, L.up, L.down, L.aconv.proj, L.mconv.proj }) |p| {
                        max_part = @max(max_part, partOf(tk, rows, p));
                    }
                }
            }
            if (rows <= 128) {
                max_part = @max(max_part, partOf(tk, rows, self.fc));
            }
        }
        self.part = try self.allocS(max_part);
        try self.pieces.ensureTotalCapacity(gpa, max_pieces);
        try s.synchronize();
        std.log.info("Muse Glimmer 1.5 DFlash-2 drafter loaded ({d:.2} GiB weights, 5 layers, block 16, window {d}, rank {d}/{d})", .{
            @as(f64, @floatFromInt(self.w_bytes)) / (1 << 30), cfg.window, rank, world,
        });
        return self;
    }

    pub fn deinit(self: *Drafter) void {
        for (&self.graphs) |*g| {
            if (g.*) |*ex| ex.deinit();
            g.* = null;
        }
        var it = self.lanes.valueIterator();
        while (it.next()) |lp| {
            lp.*.ring.free();
            self.gpa.destroy(lp.*);
        }
        self.lanes.deinit(self.gpa);
        for (self.pool.items) |l| {
            l.ring.free();
            self.gpa.destroy(l);
        }
        self.pool.deinit(self.gpa);
        self.by_id.deinit(self.gpa);
        self.pieces.deinit(self.gpa);
        for (self.s_bufs.items) |*b| b.free();
        self.s_bufs.deinit(self.gpa);
        for (self.w_bufs.items) |*b| b.free();
        self.w_bufs.deinit(self.gpa);
        if (self.pred_cb.len > 0) self.gpa.free(self.pred_cb);
        if (self.succ_cb.len > 0) self.gpa.free(self.succ_cb);
        self.dk.unload();
        self.gpa.destroy(self);
    }

    pub fn reserve(self: *Drafter, asked: u32) !void {
        if (self.m.tp_comm) |tc| if (tc.rank == 0) {
            try tc.sendOp(self.s, .{ .op = @backingInt(tp.Op.df_reserve), .a = asked }, &.{});
        };
        const want = @min(@as(usize, asked), self.m.slots);
        try self.pool.ensureTotalCapacity(self.gpa, want);
        try self.by_id.ensureTotalCapacity(self.gpa, want);
        while (self.made < want) {
            var ring = try DeviceBuffer.alloc(self.d, laneBytesFor(self.cfg, self.kv_heads));
            errdefer ring.free();
            try ring.fill8(0, self.s.handle);
            const l = try self.gpa.create(Lane);
            l.* = .{ .id = @intCast(self.made), .ring = ring };
            self.pool.appendAssumeCapacity(l);
            self.by_id.appendAssumeCapacity(l);
            self.made += 1;
        }
        try self.s.synchronize();
    }

    pub fn ringK(self: *const Drafter, l: *const Lane, layer: usize) u64 {
        const layer_bytes = 2 * self.cfg.ringRows() * self.kv_heads * head_dim * 2;
        return l.ring.ptr + layer * layer_bytes;
    }

    pub fn ringV(self: *const Drafter, l: *const Lane, layer: usize) u64 {
        return self.ringK(l, layer) + self.cfg.ringRows() * self.kv_heads * head_dim * 2;
    }

    pub fn drafter(self: *Drafter) dr.Drafter {
        return .{
            .kind = "DFlash2",
            .ptr = self,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = run.absorbFn,
                .hold = run.holdFn,
                .held = heldFn,
                .release = releaseFn,
            },
        };
    }

    pub fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return &cast(ptr).cfg.taps;
    }

    pub fn facts(self: *const Drafter) dr.Facts {
        const cs = self.costs[0..self.n_costs];
        return .{
            .depth = draft_depth,
            .step_ms = self.step_ms,
            .fixed_block = true,
            .plain_guard = true,
            .batched = true,
            .stream_bytes = streamBytesFor(self.cfg, self.kv_heads),
            .window_costs = cs,
            .lane_costs = cs,
        };
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        return cast(ptr).facts();
    }

    fn openFn(ptr: *anyopaque, st: *Stream) anyerror!void {
        const self = cast(ptr);
        if (self.lanes.contains(st)) return error.DraftStreamOpen;
        if (self.pool.items.len == 0) try self.reserve(@intCast(self.made + 1));
        const l = self.pool.pop() orelse return error.DraftStreamsPastReserve;
        errdefer self.pool.appendAssumeCapacity(l);
        l.* = .{ .id = l.id, .ring = l.ring };
        try self.lanes.put(self.gpa, st, l);
    }

    fn releaseFn(ptr: *anyopaque, st: *Stream) void {
        const self = cast(ptr);
        if (self.lanes.fetchRemove(st)) |e| self.pool.appendAssumeCapacity(e.value);
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const self = cast(ptr);
        for (streams, out) |st, o| {
            const l = self.lanes.get(st) orelse return error.DraftStreamUnknown;
            if (o.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(o, l.held[0..o.len]);
        }
    }

    pub fn workerAbsorb(self: *Drafter, wires: []const tp.AbsorbWire) !void {
        return run.workerAbsorb(self, wires);
    }

    pub fn workerBlock(self: *Drafter, wires: []const tp.BlockWire) !void {
        return run.workerBlock(self, wires);
    }

    pub fn calibrate(self: *Drafter) !dr.Facts {
        return run.calibrate(self);
    }
};

fn partOf(k: *const kern.Kernels, rows: usize, p: wts.Proj) usize {
    return switch (p) {
        .nvfp4, .bf16, .fp8g, .fp8, .mxfp8 => |q| k.lane.partBytes(rows, q),
        else => 0,
    };
}
