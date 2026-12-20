//! Hy4-flash text model on CUDA for EXL3 routed experts with BF16 elsewhere; one sequence, causal or windowed keys.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const config = @import("config.zig");
const ihc = @import("ihc.zig");
const ihc_cuda = @import("ihc_cuda.zig");
const mla = @import("mla_cuda.zig");
const m = @import("mla_weights.zig");
const attn = @import("mla_attention.zig");
const engram = @import("engram.zig");
const engram_cuda = @import("engram_cuda.zig");
const lin = @import("cuda_exl3_linear.zig");
const load = @import("cuda_model_load.zig");

const H = load.H;
const S = load.S;
const L = load.L;
const D = load.D;
const E = load.E;
const K = load.K;
const Q = load.Q;
const sparse_stride = load.sparse_stride;
const sliding_stride = load.sliding_stride;

pub const Kernels = struct {
    gemm: cuda.vit.Gemms,
    norms: cuda.norms.Norms,
    project: mla.Projections,
    attention: mla.Attention,
    ihc: ihc_cuda.Kernels,
    experts: cuda.exl3_experts.Experts,
    dense: cuda.exl3.Dense,
    act: cuda.act_rows.ActRows,
    glue: cuda.moe_glue.MoeGlue,
    router: cuda.route_rows.RouteRows,
    engram: engram_cuda.Kernels,

    /// The kernel images embedded in this build (`-Dnvcc` or `-Dprebuilt`); a later failure unloads the earlier ones.
    pub fn load(a: std.mem.Allocator, d: *const cuda.Driver) !Kernels {
        var k: Kernels = undefined;
        k.gemm = try cuda.vit.Gemms.init(a, d);
        errdefer k.gemm.deinit();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.project = try mla.Projections.load(d);
        errdefer k.project.deinit();
        k.attention = try mla.Attention.load(d);
        errdefer k.attention.deinit();
        k.ihc = try ihc_cuda.Kernels.load(d);
        errdefer k.ihc.deinit();
        k.experts = try cuda.exl3_experts.Experts.load(d);
        errdefer k.experts.unload();
        k.dense = try cuda.exl3.Dense.load(d);
        errdefer k.dense.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        errdefer k.act.unload();
        k.glue = try cuda.moe_glue.MoeGlue.load(d);
        errdefer k.glue.unload();
        k.router = try cuda.route_rows.RouteRows.load(d);
        errdefer k.router.unload();
        k.engram = try engram_cuda.Kernels.load(d);
        return k;
    }

    /// `load`'s counterpart: every image this build loaded, unloaded once.
    pub fn deinit(self: *Kernels) void {
        self.engram.deinit();
        self.router.unload();
        self.glue.unload();
        self.act.unload();
        self.dense.unload();
        self.experts.unload();
        self.ihc.deinit();
        self.attention.deinit();
        self.project.deinit();
        self.norms.unload();
        self.gemm.deinit();
        self.* = undefined;
    }
};

pub const Model = struct {
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *Kernels,
    text: config.Text,
    own: cuda.exl3_upload.Uploader,
    layers: []load.Layer,
    embed: u64,
    head_hc: load.Hc,
    final_norm: u64,
    lm_head: lin.Linear,
    scratch: load.Scratch,
    max_rows: usize,
    capacity: usize,
    history: std.ArrayList(u32) = .empty,
    weight_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *Kernels, dir: []const u8, capacity: usize, max_rows: usize) !*Model {
        const cfg = try config.parse(a, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(64 << 20)));
        const t = cfg.value.text_config;
        if (t.hidden_size != H or t.hc_mult != S or t.routed_expert_hidden_size != L or t.moe_intermediate_size != L or
            t.intermediate_size != D or t.n_routed_experts != E or t.num_experts_per_tok != K or t.q_lora_rank != Q)
            return error.BadHy4ModelShape;
        if (capacity > sparse_stride or max_rows == 0 or max_rows > 1024) return error.BadHy4RunnerCapacity;
        const ck = try a.create(core.Checkpoint);
        ck.* = try core.Checkpoint.openModel(a, io, dir);
        defer ck.close(); // the model keeps no checkpoint: every weight is on the device once open returns
        const self = try a.create(Model);
        self.* = .{
            .a = a,
            .d = d,
            .s = s,
            .k = k,
            .text = t,
            // Upload tables and staging go through a freeing allocator: the arena would keep them all.
            .own = .{ .d = d, .gpa = std.heap.page_allocator, .max_buffers = 1 << 20, .slab = 256 << 20 },
            .layers = try a.alloc(load.Layer, t.num_hidden_layers),
            .embed = undefined,
            .head_hc = undefined,
            .final_norm = undefined,
            .lm_head = undefined,
            .scratch = undefined,
            .max_rows = max_rows,
            .capacity = capacity,
        };
        errdefer self.own.deinit();
        const V: usize = t.vocab_size;
        var cx: load.Context = .{
            .a = a,
            .io = io,
            .d = d,
            .s = s,
            .text = t,
            .own = &self.own,
            .dense = &k.dense,
            .max_rows = max_rows,
            .capacity = capacity,
            .dir = dir,
        };
        self.embed = try load.upload(&cx, ck, "model.embed_tokens.weight", .{}, .bf16, &.{ V, H });
        self.head_hc = .{
            .project = try load.upload(&cx, ck, "model.hc_head.hc_head_fn", .{}, .f32, &.{ S, S * H }),
            .bias = try load.upload(&cx, ck, "model.hc_head.hc_head_base", .{}, .f32, &.{S}),
            .scale = try load.upload(&cx, ck, "model.hc_head.hc_head_scale", .{}, .f32, &.{1}),
        };
        self.final_norm = try load.upload(&cx, ck, "model.norm.weight", .{}, .bf16, &.{H});
        self.lm_head = try lin.load(&self.own, ck, "lm_head", .{}, H, V);
        try self.lm_head.reserve(s, &k.dense);
        ck.release();
        // UMA guard: device memory is not charged to the cgroup, so stop before the system runs dry.
        const floor_gib = try @import("sys").environment.read(usize, "TF_HY4_MEM_FLOOR_GIB", 10);
        var loaded: usize = 0;
        errdefer load.deinitLayers(self.layers, loaded);
        for (self.layers, 0..) |*layer, i| {
            const avail = memAvailable();
            std.debug.print("layer {d:>2}: device {d:.2} GiB, MemAvailable {d:.2} GiB\n", .{ i, gib(self.own.bytes), gib(avail) });
            if (avail < floor_gib << 30) {
                std.debug.print("stopping: MemAvailable below the {d} GiB floor\n", .{floor_gib});
                return error.Hy4MemoryFloor;
            }
            layer.* = try load.loadLayer(&cx, ck, i);
            loaded += 1;
            // The layer is on the device: its mapped shard pages (and page cache) would otherwise stay resident.
            ck.release();
        }
        // the checkpoint's last read: `ck` is this open's own — a name never taken is a stray tensor
        try @import("loader.zig").finishCuda(ck, cfg.value);
        std.debug.print("all layers: device {d:.2} GiB, MemAvailable {d:.2} GiB\n", .{ gib(self.own.bytes), gib(memAvailable()) });
        self.weight_bytes = self.own.bytes;
        self.scratch = try load.allocScratch(&cx);
        return self;
    }

    /// Release every device buffer, table and vocabulary the model owns; the kernels and stream stay with the caller.
    pub fn deinit(self: *Model) void {
        self.scratch.deinit();
        load.deinitLayers(self.layers, self.layers.len);
        self.own.deinit();
        self.* = undefined;
    }

    fn gib(bytes: usize) f64 {
        return @as(f64, @floatFromInt(bytes)) / (1 << 30);
    }

    /// MemAvailable from /proc/meminfo in bytes (0 when unreadable, which trips the floor).
    fn memAvailable() usize {
        var buf: [4096]u8 = undefined;
        const fd = std.c.open("/proc/meminfo", .{});
        if (fd < 0) return 0;
        defer _ = std.c.close(fd);
        const got = std.c.read(fd, &buf, buf.len);
        if (got <= 0) return 0;
        const n: usize = @intCast(got);
        var it = std.mem.tokenizeScalar(u8, buf[0..n], '\n');
        while (it.next()) |line| if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var f = std.mem.tokenizeScalar(u8, line["MemAvailable:".len..], ' ');
            const kb = std.fmt.parseInt(usize, f.next() orelse return 0, 10) catch return 0;
            return kb * 1024;
        };
        return 0;
    }

    fn hcShape(self: *const Model, rows: usize, gates: u32) ihc.Shape {
        return .{ .rows = @intCast(rows), .width = H, .gates = gates, .eps = self.text.rms_norm_eps, .gate_eps = self.text.hc_eps, .post_magnitude = self.text.hc_magnitude };
    }

    /// Run `tokens` (appended at the current history length) through the model; returns the last row's logits.
    pub fn pass(self: *Model, tokens: []const u32, logits_out: []f32) !void {
        const rows = tokens.len;
        const start = self.history.items.len;
        if (rows == 0 or rows > self.max_rows or start + rows > self.capacity) return error.BadHy4PassRows;
        try self.history.appendSlice(self.a, tokens);
        const sc = self.scratch;
        const s = self.s;
        const k = self.k;
        const eps = self.text.rms_norm_eps;
        // Embedding into four identical streams.
        var x = sc.streams[0].ptr;
        for (tokens, 0..) |tok, r| for (0..S) |st| {
            try sc.streams[0].copyFrom((r * S + st) * H * 2, self.embed + @as(u64, tok) * H * 2, H * 2, s.handle);
        };
        // Positions (text: t = h = w), write slots and key lists for both attention kinds.
        const positions = try self.a.alloc(i32, rows * 3);
        defer self.a.free(positions);
        const writes = try self.a.alloc(u32, rows);
        defer self.a.free(writes);
        for (0..rows) |r| {
            const p: i32 = @intCast(start + r);
            positions[r * 3 ..][0..3].* = .{ p, p, p };
            writes[r] = @intCast(start + r);
        }
        try sc.positions.uploadAsync(0, std.mem.sliceAsBytes(positions), s.handle);
        try sc.write_slots.uploadAsync(0, std.mem.sliceAsBytes(writes), s.handle);
        const keys_sparse = try self.a.alloc(u32, rows * sparse_stride);
        defer self.a.free(keys_sparse);
        const keys_sliding = try self.a.alloc(u32, rows * sliding_stride);
        defer self.a.free(keys_sliding);
        const counts_sparse = try self.a.alloc(u32, rows);
        defer self.a.free(counts_sparse);
        const counts_sliding = try self.a.alloc(u32, rows);
        defer self.a.free(counts_sliding);
        @memset(keys_sparse, 0);
        @memset(keys_sliding, 0);
        for (0..rows) |r| {
            const pos = start + r;
            counts_sparse[r] = @intCast(pos + 1);
            for (0..pos + 1) |j| keys_sparse[r * sparse_stride + j] = @intCast(j);
            const first = if (pos + 1 > sliding_stride) pos + 1 - sliding_stride else 0;
            counts_sliding[r] = @intCast(pos + 1 - first);
            for (first..pos + 1, 0..) |j, n| keys_sliding[r * sliding_stride + n] = @intCast(j);
        }
        // Engram windows from the committed history.
        const windows = try self.a.alloc([engram.order]u32, rows);
        defer self.a.free(windows);
        const pad = self.text.engram_pad_id;
        for (windows, 0..) |*w, r| {
            const pos = start + r;
            for (w, 0..) |*v, back| v.* = if (pos >= back) self.history.items[pos - back] else pad;
        }
        const raw_rows = try self.a.alloc(u16, rows * engram_cuda.input);
        defer self.a.free(raw_rows);

        var slot: usize = 0; // index of the stream buffer x lives in
        for (self.layers) |*layer| {
            // Engram residual into the streams.
            if (layer.engram) |*e| {
                try e.table.gather(self.a, windows, raw_rows);
                // Only a BF16 shard reaches here; a trellis sidecar is refused at load, so its FP8 bypass is gone.
                const fp8 = self.text.engram_fp8_embedding;
                try sc.e_raw.uploadAsync(0, std.mem.sliceAsBytes(raw_rows), s.handle);
                const out = sc.streams[(slot + 1) % 3].ptr;
                try k.engram.forward(s, &k.gemm, e.w, .{
                    .raw = sc.e_raw.ptr,
                    .normalized = sc.e_normalized,
                    .keys = sc.e_keys,
                    .value = sc.e_value,
                    .media = sc.media,
                    .state = x,
                    .output = out,
                }, @intCast(rows), @intCast(rows), H, fp8);
                slot = (slot + 1) % 3;
                x = out;
            }
            // Attention half.
            const at = &layer.attention;
            const hh: usize = at.heads;
            try k.ihc.collapse(s, .{ .hidden = x, .projection = at.hc.project, .bias = at.hc.bias, .scale = at.hc.scale, .output = sc.collapsed, .post = sc.post }, self.hcShape(rows, 2 * S));
            try k.norms.addRmsTail(s, sc.collapsed, null, at.input_norm, sc.norm_tmp, sc.hidden, null, rows, H, eps, .{ .round = true });
            try at.q_a.run(self.d, s, &k.gemm, &k.dense, 0, sc.hidden, sc.q_raw, rows, H, Q, .bf16);
            try k.norms.addRmsTail(s, sc.q_raw, null, at.q_norm, sc.q_tmp, sc.q_resid, null, rows, Q, eps, .{ .round = true });
            try at.q_b.run(self.d, s, &k.gemm, &k.dense, 0, sc.q_resid, sc.q, rows, Q, hh * m.query_stride, .bf16);
            try at.kv_a.run(self.d, s, &k.gemm, &k.dense, sc.kv_pad, sc.hidden, sc.kv, rows, H, m.absorbed_stride, .bf16);
            try at.gate.run(self.d, s, &k.gemm, &k.dense, 0, sc.hidden, sc.gate, rows, H, hh * m.value_width, .bf16);
            const stride: usize = if (at.sliding) sliding_stride else sparse_stride;
            try sc.slots.uploadAsync(0, std.mem.sliceAsBytes(if (at.sliding) keys_sliding else keys_sparse), s.handle);
            try sc.counts.uploadAsync(0, std.mem.sliceAsBytes(if (at.sliding) counts_sliding else counts_sparse), s.handle);
            const shape = try attn.Shape.init(@intCast(rows), at.heads, @intCast(stride));
            try mla.forward(k.project, k.attention, s, .{
                .query = sc.q,
                .key_weights = at.key,
                .value_weights = at.value,
                .value_logits = sc.gate,
                .positions = sc.positions.ptr,
                .rotary_table = sc.table,
                .kv = .{ .projection = sc.kv, .gain = at.kv_norm, .write_slots = sc.write_slots.ptr, .capacity = @intCast(self.capacity), .epsilon = eps },
                .attention = .{
                    .query = sc.absorb,
                    .cache = at.cache.ptr,
                    .slots = sc.slots.ptr,
                    .counts = sc.counts.ptr,
                    .sinks = at.sinks,
                    .scratch = sc.attn_scratch,
                    .scratch_bytes = sc.attn_scratch_bytes,
                    .output = sc.latent_out,
                },
                .values = sc.values,
            }, shape, try self.text.rotary(if (at.sliding) .sliding_attention else .deepseek_sparse_attention));
            try at.output.run(self.d, s, &k.gemm, &k.dense, 0, sc.values, sc.branch, rows, hh * m.value_width, H, .bf16);
            try k.norms.addRmsTail(s, sc.branch, null, at.output_norm, sc.norm_tmp, sc.branch_norm, null, rows, H, eps, .{ .round = true });
            const after_attn = sc.streams[(slot + 1) % 3].ptr;
            try k.ihc.add(s, .{ .residual = x, .branch = sc.branch_norm, .post = sc.post, .output = after_attn }, self.hcShape(rows, 2 * S));
            slot = (slot + 1) % 3;
            x = after_attn;
            // Feed-forward half.
            const f = &layer.feed;
            try k.ihc.collapse(s, .{ .hidden = x, .projection = f.hc.project, .bias = f.hc.bias, .scale = f.hc.scale, .output = sc.collapsed, .post = sc.post }, self.hcShape(rows, 2 * S));
            try k.norms.addRmsTail(s, sc.collapsed, null, f.input_norm, sc.norm_tmp, sc.hidden, null, rows, H, eps, .{ .round = true });
            switch (f.mlp) {
                .dense => |dn| {
                    try dn.gate.run(self.d, s, &k.gemm, &k.dense, 0, sc.hidden, sc.ff_gate, rows, H, D, .bf16);
                    try dn.up.run(self.d, s, &k.gemm, &k.dense, 0, sc.hidden, sc.ff_up, rows, H, D, .bf16);
                    try k.act.swiglu(s, sc.ff_gate, D, sc.ff_up, D, sc.ff_inner, null, rows, D);
                    try dn.down.run(self.d, s, &k.gemm, &k.dense, 0, sc.ff_inner, sc.shared, rows, D, H, .bf16);
                    try k.norms.addRmsTail(s, sc.shared, null, f.output_norm, sc.norm_tmp, sc.branch_norm, null, rows, H, eps, .{ .round = true });
                },
                .sparse => |sp| {
                    try sp.latent_in.run(self.d, s, &k.gemm, &k.dense, 0, sc.hidden, sc.latent, rows, H, L, .bf16);
                    try k.router.logits(s, sc.hidden, H, sp.router, sc.logits, rows, H, E);
                    try k.glue.topk(s, sc.logits, sp.router_bias, .{ .experts = E, .topk = K, .shared = false, .score = true, .normalize = true, .scale = self.text.routed_scaling_factor }, sc.picks, sc.probabilities, rows);
                    const y = try sp.routed.run(&k.experts, s, sc.latent, sc.picks, rows);
                    try k.glue.combine(s, y, .f32, sc.probabilities, sc.mix, .bf16, rows, K, L);
                    try sp.latent_out.run(self.d, s, &k.gemm, &k.dense, 0, sc.mix, sc.route_out, rows, L, H, .bf16);
                    try sp.shared_gate.run(self.d, s, &k.gemm, &k.dense, 0, sc.hidden, sc.ff_gate, rows, H, L, .bf16);
                    try sp.shared_up.run(self.d, s, &k.gemm, &k.dense, 0, sc.hidden, sc.ff_up, rows, H, L, .bf16);
                    try k.act.swiglu(s, sc.ff_gate, L, sc.ff_up, L, sc.ff_inner, null, rows, L);
                    try sp.shared_down.run(self.d, s, &k.gemm, &k.dense, 0, sc.ff_inner, sc.shared, rows, L, H, .bf16);
                    try k.norms.addRmsTail(s, sc.route_out, sc.shared, f.output_norm, sc.norm_tmp, sc.branch_norm, null, rows, H, eps, .{ .round = true });
                },
            }
            const after_ff = sc.streams[(slot + 1) % 3].ptr;
            try k.ihc.add(s, .{ .residual = x, .branch = sc.branch_norm, .post = sc.post, .output = after_ff }, self.hcShape(rows, 2 * S));
            slot = (slot + 1) % 3;
            x = after_ff;
        }
        // Hyper head, final norm and LM head on the last row.
        const last = x + (rows - 1) * S * H * 2;
        try k.ihc.collapse(s, .{ .hidden = last, .projection = self.head_hc.project, .bias = self.head_hc.bias, .scale = self.head_hc.scale, .output = sc.head_hidden, .post = 0 }, self.hcShape(1, S));
        try k.norms.addRmsTail(s, sc.head_hidden, null, self.final_norm, sc.norm_tmp, sc.head_norm, null, 1, H, eps, .{ .round = true });
        try self.lm_head.run(self.d, s, &k.gemm, &k.dense, sc.lm_pad, sc.head_norm, sc.lm_logits, 1, H, self.text.vocab_size, .f32);
        try s.synchronize();
        try cuda.memory.download(self.d, sc.lm_logits, std.mem.sliceAsBytes(logits_out));
    }
};
