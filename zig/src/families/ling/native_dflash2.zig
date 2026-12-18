//! External DFlash2 block-diffusion drafter for Ling-3.1/3.2 on Apple Silicon Metal 4.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sources = @import("ling_sources");
const dc = @import("native_dflash2_config.zig");
const backend = @import("native_backend.zig");
const Metal = backend.Metal;
const dt = @import("native_dflash2_types.zig");
const absorb = @import("native_dflash2_absorb.zig");
const draft = @import("native_dflash2_draft.zig");

const dr = lanes.drafter;
const A = std.mem.Allocator;
const absorb_rows = dt.absorb_rows;
const max_batch = dt.max_batch;
const default_snap_rows = dt.default_snap_rows;
const coupled_top_p_slack = dt.coupled_top_p_slack;
const default_gumbel_alpha = dt.default_gumbel_alpha;
const q8_head_chunks = dt.q8_head_chunks;
const nax_head_chunks = dt.nax_head_chunks;
const max_head_chunks = dt.max_head_chunks;
const df_names = dt.df_names;
const DfKernel = dt.DfKernel;
const q_names = dt.q_names;
const QKernel = dt.QKernel;
const scratch_fields = dt.scratch_fields;
const QuantArgs = dt.QuantArgs;
const QArgs = dt.QArgs;
const HeadTopkArgs = dt.HeadTopkArgs;
const NormArgs = dt.NormArgs;
const ConvNormArgs = dt.ConvNormArgs;
const PrepArgs = dt.PrepArgs;
const ConvArgs = dt.ConvArgs;
const AttnArgs = dt.AttnArgs;
const TopkP2Args = dt.TopkP2Args;
const WalkArgs = dt.WalkArgs;
const default_prior = dt.default_prior;
const QMat = dt.QMat;
const Conv = dt.Conv;
const LayerW = dt.LayerW;
const NaxPipes = dt.NaxPipes;
const ShardReader = dt.ShardReader;
const Lane = dt.Lane;
const BufRef = dt.BufRef;
const configuredSnapRows = dt.configuredSnapRows;
const configuredGumbelAlpha = dt.configuredGumbelAlpha;
const bf16ToF32 = dt.bf16ToF32;
const BatchJob = dt.BatchJob;

pub const Drafter = struct {
    a: A,
    m: *Metal,
    c: dc.Config,
    batch_cap: usize = 1,
    snap_rows: u32 = default_snap_rows,
    gumbel_alpha: f64 = default_gumbel_alpha,
    confidence_floor: ?f64 = null,
    mask_embed_f32: []f32 = &.{},

    df_pipes: [df_names.len]mtl.Pipeline = undefined,
    df_pipes_made: usize = 0,
    q_pipes: [q_names.len]mtl.Pipeline = undefined,
    q_pipes_made: usize = 0,
    nax: ?NaxPipes = null,

    fc: QMat = undefined,
    head: QMat = undefined,
    hidden_norm: mtl.Buffer = undefined,
    norm: mtl.Buffer = undefined,
    hproj: mtl.Buffer = undefined,
    pred: mtl.Buffer = undefined,
    succ: mtl.Buffer = undefined,
    inv_freq: mtl.Buffer = undefined,
    layers: [dc.max_layers]LayerW = undefined,
    allocs: std.ArrayList(mtl.Buffer) = .empty,

    s: [scratch_fields.len]mtl.Buffer = undefined,
    s_made: usize = 0,
    lanes: []Lane = &.{},
    lanes_made: usize = 0,
    resident: ?mtl.ResidencySet = null,

    step_ms: f64 = 0.4,
    window_costs: [dc.max_block]lanes.config.Cost = undefined,
    window_costs_len: usize = 0,

    pub fn load(a: A, io: std.Io, m: *Metal, dir: []const u8, confidence_floor: ?f64, problem: *[]const u8) !*Drafter {
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20)) catch {
            problem.* = "Ling DFlash2: could not read drafter config.json";
            return error.BadDraftConfig;
        };
        defer a.free(cfg_text);
        const c = dc.parse(a, cfg_text, &m.graph.c) catch |err| {
            problem.* = switch (err) {
                error.DraftForAnotherTarget => "Ling DFlash2: drafter targets a different model geometry",
                else => "Ling DFlash2: unsupported drafter config.json",
            };
            return err;
        };

        var reader = ShardReader.open(a, dir) catch |err| {
            problem.* = "Ling DFlash2: failed to open drafter model.safetensors";
            return err;
        };
        defer reader.deinit();

        const batch_cap: usize = @max(@as(usize, 1), @min(m.slots.len, max_batch));
        const snap_rows: u32 = configuredSnapRows(c.window);
        const gumbel_alpha: f64 = configuredGumbelAlpha();
        const d = try a.create(Drafter);
        d.* = .{
            .a = a,
            .m = m,
            .c = c,
            .batch_cap = batch_cap,
            .snap_rows = snap_rows,
            .gumbel_alpha = gumbel_alpha,
            .confidence_floor = confidence_floor,
        };
        errdefer d.deinit();

        const h: usize = c.hidden;
        d.mask_embed_f32 = try a.alloc(f32, h);
        const emb_slice = m.graph.embed.slice(u16, @as(usize, c.vocab) * h);
        const mask_row = emb_slice[@as(usize, c.mask) * h ..][0..h];
        for (mask_row, d.mask_embed_f32) |bf, *dst| dst.* = @bitCast(@as(u32, bf) << 16);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        // Compile DFlash2 kernels.
        {
            const opts: mtl.CompileOptions = .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise };
            const lib_df = try mtl.Library.fromSource(m.device, sources.dflash2, opts);
            defer lib_df.deinit();
            for (df_names, 0..) |name, i| {
                d.df_pipes[i] = try mtl.Pipeline.init(m.device, lib_df, name, false);
                d.df_pipes_made += 1;
            }
            const lib_q8 = try mtl.Library.fromSource(m.device, sources.dflash2_q8, opts);
            defer lib_q8.deinit();
            for (q_names, 0..) |name, i| {
                d.q_pipes[i] = try mtl.Pipeline.init(m.device, lib_q8, name, false);
                d.q_pipes_made += 1;
            }
            d.nax = NaxPipes.load(m.device);
        }

        // Precompute RoPE inverse frequencies.
        var freqs: [dc.head_dim / 2]f32 = undefined;
        for (&freqs, 0..) |*f, i| {
            const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(dc.head_dim));
            f.* = @floatCast(1.0 / std.math.pow(f64, c.theta, exp_val));
        }
        d.inv_freq = try d.uploadBytes(std.mem.sliceAsBytes(&freqs), &d.allocs);

        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        const ffn: usize = c.intermediate;
        const dyn: usize = c.dynWidth();

        d.hidden_norm = try d.uploadTensor(&reader, &d.allocs, "hidden_norm.weight", &.{h});
        d.norm = try d.uploadTensor(&reader, &d.allocs, "norm.weight", &.{h});
        d.hproj = try d.uploadTensor(&reader, &d.allocs, "candidate_selector.hidden_projection.weight", &.{ c.rank, h });
        d.pred = try d.uploadTensor(&reader, &d.allocs, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank });
        d.succ = try d.uploadTensor(&reader, &d.allocs, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank });

        // Stage BF16 matrices, quantize to Q8 (and Q6 NAX for draft lm_head) on GPU, then free staging.
        var staging: std.ArrayList(mtl.Buffer) = .empty;
        defer {
            for (staging.items) |b| b.deinit();
            staging.deinit(a);
        }
        const fc_bf16 = try d.uploadTensor(&reader, &staging, "fc.weight", &.{ h, c.tapWidth() });
        const LayerStage = struct { q: mtl.Buffer, k: mtl.Buffer, v: mtl.Buffer, o: mtl.Buffer, gate: mtl.Buffer, up: mtl.Buffer, down: mtl.Buffer, ac_p: mtl.Buffer, mc_p: mtl.Buffer };
        var l_stage: [dc.max_layers]LayerStage = undefined;
        var nb: [96]u8 = undefined;
        for (0..c.layers) |i| {
            d.layers[i] = .{
                .in_norm = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "input_layernorm.weight", &.{h}),
                .post_norm = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "post_attention_layernorm.weight", &.{h}),
                .q_norm = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "self_attn.q_norm.weight", &.{c.head_dim}),
                .k_norm = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "self_attn.k_norm.weight", &.{c.head_dim}),
                .q = undefined,
                .k = undefined,
                .v = undefined,
                .o = undefined,
                .gate = undefined,
                .up = undefined,
                .down = undefined,
                .attn_conv = .{
                    .base = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "attention_conv.base_kernel", &.{ 2, c.conv, h }),
                    .proj = undefined,
                },
                .mlp_conv = .{
                    .base = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "mlp_conv.base_kernel", &.{ 2, c.conv, h }),
                    .proj = undefined,
                },
            };
            l_stage[i] = .{
                .q = try d.uploadLayerTensor(&reader, &staging, &nb, i, "self_attn.q_proj.weight", &.{ qw, h }),
                .k = try d.uploadLayerTensor(&reader, &staging, &nb, i, "self_attn.k_proj.weight", &.{ kvw, h }),
                .v = try d.uploadLayerTensor(&reader, &staging, &nb, i, "self_attn.v_proj.weight", &.{ kvw, h }),
                .o = try d.uploadLayerTensor(&reader, &staging, &nb, i, "self_attn.o_proj.weight", &.{ h, qw }),
                .gate = try d.uploadLayerTensor(&reader, &staging, &nb, i, "mlp.gate_proj.weight", &.{ ffn, h }),
                .up = try d.uploadLayerTensor(&reader, &staging, &nb, i, "mlp.up_proj.weight", &.{ ffn, h }),
                .down = try d.uploadLayerTensor(&reader, &staging, &nb, i, "mlp.down_proj.weight", &.{ h, ffn }),
                .ac_p = try d.uploadLayerTensor(&reader, &staging, &nb, i, "attention_conv.kernel_projection.weight", &.{ dyn, h }),
                .mc_p = try d.uploadLayerTensor(&reader, &staging, &nb, i, "mlp_conv.kernel_projection.weight", &.{ dyn, h }),
            };
        }

        {
            const cb = m.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            const qp8 = d.qPipe(.quant_q8);
            const qp6 = if (d.nax) |n| n.quant else null;
            const use_q4 = !(try @import("sys").environment.read(bool, "TF_LING_DFLASH_Q8", false));
            const use_q4_fc = use_q4 and !(try @import("sys").environment.read(bool, "TF_LING_DFLASH_Q8_FC", false));
            const use_q4_attn = use_q4 and !(try @import("sys").environment.read(bool, "TF_LING_DFLASH_Q8_ATTN", false));
            d.fc = if (use_q4_fc)
                try d.quantizeQ4g64(enc, fc_bf16, c.hidden, c.tapWidth())
            else
                try d.quantizeQ8(enc, qp8, fc_bf16, c.hidden, c.tapWidth());
            d.head = try d.quantizeHead(enc, qp6, qp8, m.graph.lm_head.bf16, c.vocab, c.hidden);
            for (0..c.layers) |i| {
                const s = l_stage[i];
                if (use_q4_attn) {
                    d.layers[i].q = try d.quantizeQ4g64(enc, s.q, c.qWidth(), c.hidden);
                    d.layers[i].k = try d.quantizeQ4g64(enc, s.k, c.kvWidth(), c.hidden);
                    d.layers[i].v = try d.quantizeQ4g64(enc, s.v, c.kvWidth(), c.hidden);
                    d.layers[i].o = try d.quantizeQ4g64(enc, s.o, c.hidden, c.qWidth());
                } else {
                    d.layers[i].q = try d.quantizeQ8(enc, qp8, s.q, c.qWidth(), c.hidden);
                    d.layers[i].k = try d.quantizeQ8(enc, qp8, s.k, c.kvWidth(), c.hidden);
                    d.layers[i].v = try d.quantizeQ8(enc, qp8, s.v, c.kvWidth(), c.hidden);
                    d.layers[i].o = try d.quantizeQ8(enc, qp8, s.o, c.hidden, c.qWidth());
                }
                if (use_q4) {
                    d.layers[i].gate = try d.quantizeQ4g64(enc, s.gate, c.intermediate, c.hidden);
                    d.layers[i].up = try d.quantizeQ4g64(enc, s.up, c.intermediate, c.hidden);
                    d.layers[i].down = try d.quantizeQ4g64(enc, s.down, c.hidden, c.intermediate);
                } else {
                    d.layers[i].gate = try d.quantizeQ8(enc, qp8, s.gate, c.intermediate, c.hidden);
                    d.layers[i].up = try d.quantizeQ8(enc, qp8, s.up, c.intermediate, c.hidden);
                    d.layers[i].down = try d.quantizeQ8(enc, qp8, s.down, c.hidden, c.intermediate);
                }
                d.layers[i].attn_conv.proj = try d.quantizeQ8(enc, qp8, s.ac_p, c.dynWidth(), c.hidden);
                d.layers[i].mlp_conv.proj = try d.quantizeQ8(enc, qp8, s.mc_p, c.dynWidth(), c.hidden);
            }
            enc.barrier();
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.LingGpuFailed;
        }

        // Scratch & per-slot ring KV caches.
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        for (scratchSizes(&c, batch_cap), 0..) |sz, i| {
            d.s[i] = try m.device.buffer(@max(sz, 16), buf_opts);
            d.s_made += 1;
        }
        d.lanes = try a.alloc(Lane, m.slots.len);
        const kv_bytes: usize = @as(usize, c.ring()) * c.kvWidth() * 2;
        for (d.lanes) |*l| {
            l.* = .{};
            var made: usize = 0;
            errdefer for (0..made) |i| {
                l.k[i].deinit();
                l.v[i].deinit();
            };
            for (0..c.layers) |i| {
                l.k[i] = try m.device.buffer(kv_bytes, buf_opts);
                l.v[i] = m.device.buffer(kv_bytes, buf_opts) catch |err| {
                    l.k[i].deinit();
                    return err;
                };
                made += 1;
            }
            d.lanes_made += 1;
        }

        // Wire all DFlash2 buffers into a dedicated residency set on m.queue.
        {
            const total_bufs = d.allocs.items.len + d.s_made + d.lanes_made * c.layers * 2;
            const res = try m.device.residencySet(total_bufs);
            errdefer res.deinit();
            for (d.allocs.items) |b| res.add(b);
            for (d.s[0..d.s_made]) |b| res.add(b);
            for (d.lanes[0..d.lanes_made]) |l| {
                for (0..c.layers) |i| {
                    res.add(l.k[i]);
                    res.add(l.v[i]);
                }
            }
            res.commit();
            res.requestResidency();
            m.queue.addResidencySet(res);
            d.resident = res;
            m.addKeepaliveSet(res);
        }

        // Enable target hidden-state tap capture at c.tapIds() with exact reach and snapshot tail.
        try m.enableTapsWithReach(c.tapIds(), d.dfPipe(.tap), c.window + c.block, snap_rows);
        if (snap_rows > 0) {
            m.draft_snap = .{
                .ptr = d,
                .bound = snapBoundFn,
                .save = snapSaveFn,
                .restore = snapRestoreFn,
            };
        }

        try d.warm();
        std.log.info("ling-dflash2: loaded {d}L block={d} window={d} snap_rows={d} batch_cap={d} gumbel_alpha={d:.2} q4_fc={} q4_attn={} q4_mlp={} taps={any} nax_head={} block_ms={d:.2} step_ms={d:.3}", .{
            d.c.layers, d.c.block, d.c.window, d.snap_rows, d.batch_cap, d.gumbel_alpha, d.fc.is_q4, d.layers[0].q.is_q4, d.layers[0].gate.is_q4, d.c.tapIds(), d.usesNax(), d.step_ms * @as(f64, @floatFromInt(d.c.depth())), d.step_ms,
        });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        if (d.m.draft_snap) |ds| if (ds.ptr == @as(*anyopaque, d)) {
            d.m.draft_snap = null;
        };
        if (d.resident) |res| {
            d.m.queue.removeResidencySet(res);
            res.deinit();
            d.resident = null;
        }
        for (d.lanes[0..d.lanes_made]) |*l| {
            for (0..d.c.layers) |i| {
                l.k[i].deinit();
                l.v[i].deinit();
            }
        }
        if (d.lanes.len > 0) d.a.free(d.lanes);
        for (d.s[0..d.s_made]) |b| b.deinit();
        for (d.allocs.items) |b| b.deinit();
        d.allocs.deinit(d.a);
        if (d.nax) |*n| n.deinit();
        for (d.q_pipes[0..d.q_pipes_made]) |p| p.deinit();
        for (d.df_pipes[0..d.df_pipes_made]) |p| p.deinit();
        if (d.mask_embed_f32.len > 0) d.a.free(d.mask_embed_f32);
        d.a.destroy(d);
    }

    pub fn uploadBytes(d: *Drafter, bytes: []const u8, list: *std.ArrayList(mtl.Buffer)) !mtl.Buffer {
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const b = try d.m.device.buffer(@max(bytes.len, 16), buf_opts);
        errdefer b.deinit();
        @memcpy(b.slice(u8, bytes.len), bytes);
        try list.append(d.a, b);
        return b;
    }

    pub fn uploadTensor(d: *Drafter, r: *const ShardReader, list: *std.ArrayList(mtl.Buffer), name: []const u8, dims: []const usize) !mtl.Buffer {
        const bytes = try r.getBf16(name, dims);
        return d.uploadBytes(bytes, list);
    }

    pub fn uploadLayerTensor(d: *Drafter, r: *const ShardReader, list: *std.ArrayList(mtl.Buffer), tmp: []u8, idx: usize, tail: []const u8, dims: []const usize) !mtl.Buffer {
        const name = try std.fmt.bufPrint(tmp, "layers.{d}.{s}", .{ idx, tail });
        return d.uploadTensor(r, list, name, dims);
    }

    pub fn quantizeQ4g64(d: *Drafter, enc: mtl.ComputeEncoder, src: mtl.Buffer, n: u32, k: u32) !QMat {
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const wq = try d.m.device.buffer((@as(usize, n) * k) / 2, buf_opts);
        errdefer wq.deinit();
        try d.allocs.append(d.a, wq);
        const sc = try d.m.device.buffer(@as(usize, n) * (@as(usize, k) / 64) * 4, buf_opts);
        errdefer sc.deinit();
        try d.allocs.append(d.a, sc);
        d.m.k.quantQ4g64(enc, .{ .buf = src }, .{ .buf = wq }, .{ .buf = sc }, n, k);
        return .{ .wq = wq, .sc = sc, .is_q4 = true };
    }

    pub fn quantizeQ8(d: *Drafter, enc: mtl.ComputeEncoder, qp: mtl.Pipeline, src: mtl.Buffer, n: u32, k: u32) !QMat {
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const wq = try d.m.device.buffer(@as(usize, n) * k, buf_opts);
        errdefer wq.deinit();
        try d.allocs.append(d.a, wq);
        const sc = try d.m.device.buffer(@as(usize, n) * (@as(usize, k) / 64) * 4, buf_opts);
        errdefer sc.deinit();
        try d.allocs.append(d.a, sc);
        const args: QuantArgs = .{ .n = n, .k = k };
        enc.setPipeline(qp);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(wq, 0, 1);
        enc.setBuffer(sc, 0, 2);
        enc.setBytes(std.mem.asBytes(&args), 3);
        enc.dispatchGroups(mtl.Size.of(k / 64, n, 1), mtl.Size.of(32, 1, 1));
        return .{ .wq = wq, .sc = sc };
    }

    pub fn quantizeHead(d: *Drafter, enc: mtl.ComputeEncoder, qp6: ?mtl.Pipeline, qp8: mtl.Pipeline, src: mtl.Buffer, n: u32, k: u32) !QMat {
        if (qp6) |p6| {
            const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
            const nt: usize = (@as(usize, n) + 31) / 32;
            const kg: usize = @as(usize, k) / 64;
            const wlo = try d.m.device.buffer(nt * kg * 64 * 16, buf_opts);
            errdefer wlo.deinit();
            try d.allocs.append(d.a, wlo);
            const whi = try d.m.device.buffer(nt * kg * 32 * 16, buf_opts);
            errdefer whi.deinit();
            try d.allocs.append(d.a, whi);
            const sc = try d.m.device.buffer(nt * kg * 8 * 8, buf_opts);
            errdefer sc.deinit();
            try d.allocs.append(d.a, sc);
            const args: QuantArgs = .{ .n = n, .k = k };
            enc.setPipeline(p6);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(wlo, 0, 1);
            enc.setBuffer(whi, 0, 2);
            enc.setBuffer(sc, 0, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(mtl.Size.of(kg, nt, 1), mtl.Size.of(32, 1, 1));
            return .{ .wq = wlo, .sc = sc, .whi = whi };
        }
        return d.quantizeQ8(enc, qp8, src, n, k);
    }

    pub fn scratchSizes(c: *const dc.Config, mb: usize) [scratch_fields.len]usize {
        const h: usize = c.hidden;
        const r: usize = mb * c.block;
        const slots: usize = mb * (c.block - 1);
        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        return .{
            absorb_rows * c.tapWidth() * 2,                   absorb_rows * h * 2,  absorb_rows * h * 2,
            @as(usize, c.layers) * absorb_rows * 2 * kvw * 2, r * h * 4,            r * h * 2,
            r * h * 2,                                        r * c.dynWidth() * 2, r * (qw + 2 * kvw) * 2,
            r * qw * 2,                                       r * qw * 2,           r * h * 2,
            r * c.intermediate * 2,                           slots * c.rank * 2,   slots * max_head_chunks * c.topk * 4,
            slots * max_head_chunks * c.topk * 4,             slots * c.topk * 4,   slots * c.topk * 4,
            mb * dc.max_block * 8,                            slots * h * 2,
        };
    }

    pub fn laneBytes(c: *const dc.Config) usize {
        return @as(usize, c.layers) * @as(usize, c.ring()) * c.kvWidth() * 2 * 2;
    }

    pub fn buf(d: *const Drafter, comptime name: []const u8) mtl.Buffer {
        inline for (scratch_fields, 0..) |f, i| if (comptime std.mem.eql(u8, f, name)) return d.s[i];
        @compileError("no ling dflash2 scratch buffer " ++ name);
    }
    pub fn dfPipe(d: *const Drafter, k: DfKernel) mtl.Pipeline {
        return d.df_pipes[@backingInt(k)];
    }
    pub fn qPipe(d: *const Drafter, k: QKernel) mtl.Pipeline {
        return d.q_pipes[@backingInt(k)];
    }
    pub fn usesNax(d: *const Drafter) bool {
        return d.nax != null and d.head.whi != null;
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .ptr = d, .vtable = &vtable };
    }

    const vtable: dr.Drafter.VTable = .{
        .taps = tapsFn,
        .facts = factsFn,
        .open = openFn,
        .absorb = absorbFn,
        .hold = holdFn,
        .draft_round = draftRoundFn,
        .held = heldFn,
        .chances = chancesFn,
        .release = releaseFn,
    };

    pub fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    pub const tapsFn = absorb.tapsFn;
    pub const factsFn = absorb.factsFn;
    pub const laneOf = absorb.laneOf;
    pub const openFn = absorb.openFn;
    pub const releaseFn = absorb.releaseFn;
    pub const heldFn = absorb.heldFn;
    pub const chancesFn = absorb.chancesFn;
    pub const dispatch = absorb.dispatch;
    pub const dispatchOff = absorb.dispatchOff;
    pub const projectQ8 = absorb.projectQ8;
    pub const guSiluQ8 = absorb.guSiluQ8;
    pub const bf16ToF16 = absorb.bf16ToF16;
    pub const headTopkQ = absorb.headTopkQ;
    pub const encodeAbsorbChunk = absorb.encodeAbsorbChunk;
    pub const encodeAbsorbItem = absorb.encodeAbsorbItem;
    pub const encodeAbsorbRange = absorb.encodeAbsorbRange;
    pub const snapBoundFn = absorb.snapBoundFn;
    pub const snapSaveFn = absorb.snapSaveFn;
    pub const snapRestoreFn = absorb.snapRestoreFn;
    pub const isSampled = draft.isSampled;
    pub const prepareBlockInputs = draft.prepareBlockInputs;
    pub const encodeConvNorm = draft.encodeConvNorm;
    pub const encodeBlockBatch = draft.encodeBlockBatch;
    pub const readHeldGreedy = draft.readHeldGreedy;
    pub const readHeldSampled = draft.readHeldSampled;
    pub const commitAndWait = draft.commitAndWait;
    pub const absorbFn = draft.absorbFn;
    pub const buildJobs = draft.buildJobs;
    pub const finishJobs = draft.finishJobs;
    pub const holdFn = draft.holdFn;
    pub const draftRoundFn = draft.draftRoundFn;
    pub const warm = draft.warm;
};

pub const cast = Drafter.cast;
