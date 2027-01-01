//! Runtime specialization preserves the original M5 group arithmetic and GPU-resident argument buffers.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("core").lane_projection;
const row = @import("core").row_projection;
const projection = @import("projection.zig");
const profile = @import("core").gpu_profile;
const qk = lane.qk;
const quant_source = @import("quant_source.zig");
const quant_simd = @import("quant_simd.zig");
const quant_bytes = @import("quant_bytes.zig");
const quant_stack = @import("quant_stack.zig");
pub const Ref = projection.Ref;
/// Group sums the input's producer wrote: XS[group * stride + row], in the lane projection's order.
pub const Sums = struct { ref: Ref, stride: u32 };
/// Whether plain matrices take qk; off, a reg copy takes tf_lane_reg, else tf_lane_pair: every choice, the same words.
pub var qk_rows: bool = true;
pub const Key = quant_source.Key;
pub const Kind = quant_source.Kind;
pub const longPrompt = @import("quant_schedule.zig").longPrompt;
pub const longKey = @import("quant_schedule.zig").longKey;
const regBlocks = @import("quant_schedule.zig").regBlocks;
const pairedRows = @import("quant_schedule.zig").pairedRows;
const Blocks = @import("quant_schedule.zig").Blocks;

pub const MyelinOpenHook = @import("myelin_open.zig").Hook;
pub const MyelinHook = @import("quant_myelin.zig").Hook;

pub const Kernels = struct {
    allocator: std.mem.Allocator,
    residency: ?mtl.ResidencySet.Follow = null,
    device: mtl.Device,
    profiler: ?*profile.Trace = null,
    row_pipelines: ?row.Pipelines = null,
    simd: ?row.simd.Pipelines = null,
    simd_bits: ?row.simd_bits.Pipelines = null,
    /// Raw matrices take simd_qmm_bits' tiles; off on tensor units, whose raw matrices are runs short of a lane tile.
    raw_tiles: bool = true,
    /// Per [n, k] shape: whether the scalar twin's 1-2 row bits equal the tiles' (checked once on this chip).
    twins: std.AutoHashMapUnmanaged([2]usize, bool) = .empty,
    /// The same for simd_qmm_bits, per [bits, n, k].
    bit_twins: std.AutoHashMapUnmanaged([4]usize, bool) = .empty,
    /// Per [n, k]: whether simd_qmm's chunk pairs give its tiles' bits (checked once on this chip).
    pair_twins: std.AutoHashMapUnmanaged([2]usize, bool) = .empty,
    /// Set around prompt chunks: prompt rows take projection.promptSplit, decoded rows the decode split.
    prompt: bool = false,
    /// Mixed-stack prompt rows share products; TF_Q27_STACK_ROWS=0 gives each its own.
    stack_rows: bool = @import("quant_runs.zig").share_prompt_rows,
    /// Set on `longPrompt` chips: chunks past a short entry's capacity take one dispatch on a separate long key.
    long_prompt: bool = false,
    inline_sums: bool = false,
    lanes: std.AutoHashMapUnmanaged(Key, lane.Projection) = .empty,
    cache: std.AutoHashMapUnmanaged(Key, mtl.Pipeline) = .empty,
    /// Per [n, k]: whether simd_qmm's half operands give its tiles' bits (checked once on this chip).
    half_twins: std.AutoHashMapUnmanaged([2]usize, bool) = .empty,
    /// Per [n, k]: whether chunk pairs on tf_sq_prep_s's sums give simd_qmm's tiles' bits (checked once on this chip).
    sum_twins: std.AutoHashMapUnmanaged([2]usize, bool) = .empty,
    /// Per [n, k]: whether chunk pairs through half operands give simd_qmm's tiles' bits (checked once on this chip).
    pair_half_twins: std.AutoHashMapUnmanaged([2]usize, bool) = .empty,
    /// Per [n, k]: whether tf_sq_glu's fused silu·mul staging keeps `mlp` + the scalar twin's bits.
    glu_twins: std.AutoHashMapUnmanaged([2]usize, bool) = .empty,
    /// Per [n, k, shift, has_r]: whether tf_sq_nrm's staged norm_xs row keeps normShift + the scalar twin's bits.
    nrm_twins: std.AutoHashMapUnmanaged([4]usize, bool) = .empty,
    /// The last norm's output, its tf_sq_fits words and tf_sq_prep_h output, while no later norm writes over it.
    fits: ?Fits = null,
    fits_words: ?mtl.Buffer = null,
    prep_words: ?mtl.Buffer = null,
    /// tf_sq_prep_s's sums for a chunk-pair projection's prompt rows, written just before it.
    sum_words: ?mtl.Buffer = null,
    sn: ?(if (@hasDecl(@import("core"), "sensenova_loop")) @import("core").sensenova_loop.linear_gpu.LinearGpu else void) = null,
    sn_xs128_mode: bool = false,
    exlr8: ?(if (@hasDecl(@import("core"), "exlr8")) @import("exlr8_gpu.zig").Runtime else void) = null,
    sn_xs128: ?(if (@hasDecl(@import("core"), "sensenova_loop")) struct { x: Ref, sums: @import("core").sensenova_loop.linear_gpu.Sums } else void) = null,
    exl3: ?(if (@hasDecl(@import("core"), "exl3_projection")) @import("exl3.zig").Gpu else void) = null,
    /// qk's pipelines, made at the first plain matrix's quant.
    qks: ?qk.Pipelines = null,
    /// TF_Q27_PATH_ROWS: qk.Pipelines.single for decode dispatches; prompts keep the shared pipeline.
    single_qk: u2 = 0,
    /// Optional --myelin hot-swap dispatch hook; null leaves static baseline execution byte-for-byte unchanged.
    myelin: ?MyelinHook = null,
    myelin_open: ?MyelinOpenHook = null,
    /// A stack's lane member writes its rows here; `stack_pipeline` places them at the stack's stride.
    stage: ?mtl.Buffer = null,
    stage_bytes: usize = 0,
    staged: usize = 0, // widths.Widths.staged: the columns the decoded rows' stage is sized for
    stack_pipeline: ?mtl.Pipeline = null,
    /// Byte-code matrices' kernels per [n, k, sk], their row sums' kernel, and the sums' buffer.
    byte_pipelines: std.AutoHashMapUnmanaged([3]u32, mtl.Pipeline) = .empty,
    byte_sums: ?mtl.Pipeline = null,
    sums_stage: ?mtl.Buffer = null,
    sums_bytes: usize = 0,

    pub fn setResident(k: *Kernels, hook: ?mtl.ResidencySet.Follow) void {
        var it = k.lanes.valueIterator();
        while (it.next()) |p| {
            if (k.residency) |f| mtl.resident.fields.apply(p, f, false);
            if (hook) |f| mtl.resident.fields.apply(p, f, true);
        }
        if (comptime @hasDecl(@import("core"), "exlr8")) if (k.exlr8) |r| r.resident(k.residency, hook);
        quant_stack.follow(k, hook);
        k.residency = hook;
    }

    pub fn joined(k: *Kernels, p: *const lane.Projection) void {
        if (k.residency) |f| mtl.resident.fields.apply(p, f, true);
    }
    pub fn deinit(k: *Kernels) void {
        k.setResident(null);
        if (comptime @hasDecl(@import("core"), "exlr8")) {
            if (k.exlr8) |*r| r.deinit();
        }
        if (k.row_pipelines) |*pipelines| pipelines.deinit();
        if (k.simd) |*pipelines| pipelines.deinit();
        if (k.simd_bits) |*pipelines| pipelines.deinit();
        k.twins.deinit(k.allocator);
        k.bit_twins.deinit(k.allocator);
        k.pair_twins.deinit(k.allocator);
        k.half_twins.deinit(k.allocator);
        k.sum_twins.deinit(k.allocator);
        k.pair_half_twins.deinit(k.allocator);
        k.glu_twins.deinit(k.allocator);
        k.nrm_twins.deinit(k.allocator);
        if (k.fits_words) |b| b.deinit();
        if (k.prep_words) |b| b.deinit();
        if (k.sum_words) |b| b.deinit();
        var lane_it = k.lanes.valueIterator();
        while (lane_it.next()) |p| p.deinit();
        k.lanes.deinit(k.allocator);
        if (k.qks) |*q| q.deinit();
        var it = k.cache.valueIterator();
        while (it.next()) |p| p.deinit();
        k.cache.deinit(k.allocator);
        if (comptime @hasDecl(@import("core"), "sensenova_loop")) if (k.sn) |*s| s.deinit();
        if (comptime @hasDecl(@import("core"), "exl3_projection")) if (k.exl3) |*ex| ex.deinit();
        if (k.stage) |b| b.deinit();
        if (k.stack_pipeline) |p| p.deinit();
        var byte_it = k.byte_pipelines.valueIterator();
        while (byte_it.next()) |p| p.deinit();
        k.byte_pipelines.deinit(k.allocator);
        if (k.byte_sums) |p| p.deinit();
        if (k.sums_stage) |b| b.deinit();
    }
    fn get(k: *Kernels, key: Key) !mtl.Pipeline {
        var cache_key = key;
        if (!cache_key.xs) cache_key.xs_group = 0;
        if (k.cache.get(cache_key)) |p| return p;
        const source = try specializedSource(k.allocator, cache_key);
        defer k.allocator.free(source);
        const library = try mtl.Library.fromSource(k.device, source, mtl.CompileOptions.mlx());
        defer library.deinit();
        const name: [:0]const u8 = switch (cache_key.kind) {
            .projection => unreachable,
            .xsum => "custom_kernel_q27_xsum_bfloat16_t_int32_t_float",
            .norm => "custom_kernel_q27_norm_xs_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float",
            .input_norm => "custom_kernel_q27_norm_input_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float",
            .mlp => "custom_kernel_q27_mlp_xs_bfloat16_t_bfloat16_t_int32_t_bfloat16_t_float",
            .mlp_rows => "q27_mlp_rows",
            .ane_input => "q27_ane_input",
            .mlp_ane => "q27_mlp_ane",
            .add_ane => "q27_add_ane",
        };
        const p = try mtl.Pipeline.init(k.device, library, name, false);
        errdefer p.deinit();
        try k.cache.put(k.allocator, cache_key, p);
        return p;
    }

    fn getOpen(k: *Kernels, key: Key, rows: u32) !@import("myelin_open.zig").Dispatch {
        return @import("quant_myelin.zig").open(k.myelin_open, key, try k.get(key), rows);
    }

    fn xsGroup(k: *const Kernels, width: u32) u16 {
        if (!k.device.tensorUnits()) return 0;
        if (k.sn_xs128_mode) return if (width % 128 == 0) 128 else 0;
        return 64;
    }
    /// Encodes the product without ordering its output; the caller barriers before dependent reads or writes.
    pub fn quant(k: *Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, x: Ref, xs: ?Sums, dims: Ref, y: Ref, rows: u32) !void {
        return k.quantSkip(input_encoder, p, x, xs, dims, y, rows, 0);
    }
    /// `quant` over input groups [cut[0], cut[0] + cut[1]) only, into fp32 partial sums.
    pub fn quantCut(k: *Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, x: Ref, xs: Sums, dims: Ref, y: Ref, rows: u32, cut: [2]u32) !void {
        return k.quantImpl(input_encoder, p, x, xs, dims, y, rows, 0, cut);
    }
    /// `quant` over a fused two-half projection (the MLP's gate_up) without the first `skip` tiles of each half.
    pub fn quantSkip(k: *Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, x: Ref, xs: ?Sums, dims: Ref, y: Ref, rows: u32, skip: u32) !void {
        return k.quantImpl(input_encoder, p, x, xs, dims, y, rows, skip, .{ 0, 0 });
    }
    fn quantImpl(k: *Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, x: Ref, xs: ?Sums, dims: Ref, y: Ref, rows: u32, skip: u32, cut: [2]u32) !void {
        if (comptime @hasDecl(@import("core"), "sensenova_loop")) {
            if (p.sn) |s| {
                if (skip > 0 or cut[1] > 0) return error.BadCoreProjectionRows;
                const sn_xs = if (k.sn_xs128) |xs128| if (std.meta.eql(xs128.x.buffer, x.buffer) and xs128.x.offset == x.offset) xs128.sums else null else null;
                return @import("loop.zig").encodeSn(&k.sn.?, k.profiler, input_encoder, s, x, sn_xs, y, rows, k.prompt);
            }
        }
        if (comptime @hasDecl(@import("core"), "exl3_projection")) if (p.exl3) |ex| {
            if (skip > 0 or cut[1] > 0) return error.BadCoreProjectionRows;
            return k.exl3.?.encode(k.profiler, input_encoder, ex, x, y, rows);
        };
        if (p.runs.len > 0) return @import("quant_runs.zig").encode(k, input_encoder, p, x, xs, dims, y, rows, skip, cut);
        return k.quantOne(input_encoder, p, x, xs, dims, y, rows, skip, cut);
    }
    /// The lane projection a launch of `p` takes, compiled from source and cached the first time its key is seen.
    fn laneEntry(
        k: *Kernels,
        p: projection.Linear,
        sk: u32,
        skip: u32,
        cut: [2]u32,
        long: bool,
        /// A plain matrix with no reg copy: tf_lane_pair, which reads weight_layout and writes tf_lane_reg's words.
        cooperative: bool,
        standalone_sums: bool,
        /// 16-row blocks a threadgroup; two come with the grid turned where a tile's next pair finds its codes cached.
        blocks: Blocks,
    ) !std.AutoHashMapUnmanaged(Key, lane.Projection).GetOrPutResult {
        const reg = (p.bits == 4 or p.bits == 5 or p.bits == 6 or p.bits == 8) and p.group == 64 and !cooperative;
        var key = Key{
            .kind = .projection,
            .n = p.n,
            .k = p.k,
            .slices = if (reg or cooperative) sk else p.slices,
            .skip = skip,
            .cut = cut,
            .bits = p.bits,
            .group = p.group,
            .long = long,
            .cooperative = cooperative,
            .blocks = blocks.n,
            .lone_block = blocks.lone,
            .tile_y = blocks.n > 1 and k.long_prompt,
        };
        const half = p.n / 64;
        const ranges = [_][2]usize{ .{ skip, half - skip }, .{ half + skip, half - skip } };
        var layout = lane.Layout{ .n = p.n, .k = p.k, .format = .{ .bits = p.bits, .group = p.group }, .sk = key.slices, .ranges = if (skip > 0) &ranges else &.{}, .groups = if (cut[1] > 0) .{ cut[0], cut[1] } else null, .output = if (cut[1] > 0) .f32 else .bf16, .precompute_sums = reg or (p.bits == 8 and p.group == 64), .reg = reg, .cooperative = cooperative, .row_blocks = long and !reg, .rows = if (long) lane.max_reg_rows else if (reg or cooperative) lane.reg_rows else 16, .blocks = key.blocks, .lone_block = key.lone_block, .tile_y = key.tile_y };
        layout.inline_sums = blocks.n == 1 and k.inline_sums and p.bits == 4 and !k.prompt and standalone_sums and layout.inlineSumsFit();
        key.inline_sums = layout.inline_sums;
        const entry = try k.lanes.getOrPut(k.allocator, key);
        if (!entry.found_existing) {
            errdefer _ = k.lanes.remove(key);
            entry.value_ptr.* = try lane.Projection.init(k.allocator, k.device, layout);
            k.joined(entry.value_ptr);
        }
        return entry;
    }
    /// Whether `p`'s rows from a 128-row boundary take the dispatches a whole pass makes there (the prompt tail).
    pub fn blockRows(k: *const Kernels, p: projection.Linear) bool {
        if (p.exlr8 != null) return false;
        if (k.long_prompt) return false;
        for (p.runs) |run| if (run.linear.raw) |raw| if (!k.tiled(raw)) return false;
        if (p.runs.len > 0) return true;
        if (p.raw) |raw| return raw.bits != 4 and k.tiled(raw);
        return true;
    }
    /// Compiles at load the decode-row pipeline a later `quant` of `p` takes (for shapes no target layer uses).
    pub fn prepareDecode(k: *Kernels, p: projection.Linear) !void {
        if (p.exlr8 != null or p.sn != null or p.exl3 != null or p.runs.len > 0 or p.raw != null or p.tile != 32 or k.prompt) return;
        // decoded rows never take the long key (longKey needs prompt rows)
        if (p.plain and qk_rows) {
            if (k.qks == null) k.qks = qk.Pipelines.init(k.allocator, k.device);
            for ([_]u32{ 8, 16 }) |block| _ = try k.qks.?.get(p.slices, block);
            return;
        }
        const cooperative = p.plain and p.reg_copy == null;
        _ = try k.laneEntry(p, p.slices, 0, .{ 0, 0 }, false, cooperative, true, .{});
        if (p.group == 64) for ([_]u32{ 32, 48 }) |rows| { // both kinds of pairs
            const blocks = regBlocks(k.long_prompt, false, p.bits, rows);
            if (blocks.n > 1) _ = try k.laneEntry(p, p.slices, 0, .{ 0, 0 }, false, false, true, blocks);
        };
    }

    pub fn quantOne(k: *Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, x: Ref, xs: ?Sums, dims: Ref, y: Ref, rows: u32, skip: u32, cut: [2]u32) !void {
        if (comptime @hasDecl(@import("core"), "exlr8")) if (p.exlr8) |w| {
            if (skip != 0 or cut[1] != 0) return error.QwenExlr8PartialProjection;
            return k.exlr8.?.encode(input_encoder, w, .{ .buf = x.buffer, .off = x.offset }, .{ .buf = y.buffer, .off = y.offset }, rows, p.n);
        };
        if (p.bytes) {
            if (skip > 0 or cut[1] > 0) return error.BadCoreProjectionRows;
            return quant_bytes.product(k, input_encoder, p, x, y, rows, p.n);
        }
        if ((skip > 0 or cut[1] > 0) and p.raw != null) return error.BadCoreProjectionRows;
        if (skip > 0 and (p.raw != null or skip >= p.n / 64)) return error.BadCoreProjectionRows;
        if (p.raw) |raw| if (raw.bits != 4 and k.tiled(raw)) {
            if (rows == 0 or p.tile != 32) return error.BadCoreProjectionRows;
            // A raw matrix takes at most 128 rows a dispatch; a prompt pass can hand it up to the frame's 2,048.
            const stride: u32 = @intCast(raw.n);
            var done: u32 = 0;
            while (done < rows) : (done += 128) {
                const take = @min(rows - done, 128);
                try k.strided(input_encoder, raw, .{
                    .buffer = x.buffer,
                    .offset = x.offset + @as(usize, done) * raw.k * 2,
                }, .{
                    .buffer = y.buffer,
                    .offset = y.offset + @as(usize, done) * @as(usize, stride) * 2,
                }, take, stride, p.gn);
            }
            return;
        };
        const on_reg = p.raw == null and (p.bits == 4 or p.bits == 5 or p.bits == 6 or p.bits == 8) and p.group == 64 and (!p.plain or p.reg_copy != null);
        const whole = if (on_reg and rows <= @import("gpu_frame.zig").max_rows) pairedRows(k.long_prompt, k.prompt, p.bits, rows) else 0;
        if (whole > 0) { // the rows after the last whole dispatch are a call of their own, in single blocks
            const xr = Ref{ .buffer = x.buffer, .offset = x.offset + @as(usize, whole) * p.k * 2 };
            const yr = Ref{ .buffer = y.buffer, .offset = y.offset + @as(usize, whole) * p.n * @as(usize, if (cut[1] > 0) 4 else 2) };
            const rest: ?Sums = if (xs) |s| .{ .ref = .{ .buffer = s.ref.buffer, .offset = s.ref.offset + @as(usize, whole) * 4 }, .stride = s.stride } else null;
            try k.quantOne(input_encoder, p, x, xs, dims, y, whole, skip, cut);
            return k.quantOne(input_encoder, p, xr, rest, dims, yr, rows - whole, skip, cut);
        }
        var span = profile.begin(k.profiler, input_encoder, .dense);
        // Prompt rows take the checkpoint matrix's split, as decoded rows already do through `p.slices`.
        const gn = if (p.gn != 0) p.gn else p.n;
        const sk = if (k.prompt) projection.promptSlices(p.bits, p.group, gn, p.k, p.slices) else p.slices;
        span.shape = .{ .n = p.n, .k = p.k, .sk = sk, .bits = p.bits };
        errdefer span.cancel();
        const e = span.encoder;
        if (rows == 0 or rows > @import("gpu_frame.zig").max_rows or p.tile != 32) return error.BadCoreProjectionRows;
        if (p.raw) |raw| {
            if (raw.bits == 4 and raw.group == 64 and raw.sum == .f32 and raw.n % 8 == 0) {
                const m = row.simd.Matrix{ .w = raw.w, .w_off = raw.w_off, .scales = raw.scales, .s_off = raw.s_off, .biases = raw.biases, .b_off = raw.b_off, .n = raw.n, .k = raw.k };
                const scalar = try quant_simd.twin(k, m); // loads the tiles before they're read
                const paired = try quant_simd.pairTwin(k, m);
                if (try quant_simd.halfCall(k, m, x, rows, gn)) |half| {
                    row.simd.encodeHalf(e, half, m, x.buffer, x.offset, y.buffer, y.offset, k.fits_words.?, 0, k.prep_words.?, 0);
                } else {
                    const c = try row.simd.call(&k.simd.?, raw.n, raw.k, rows, scalar, paired, gn);
                    if (try quant_simd.pairHalfCall(k, m, c, x, rows)) |ph| {
                        if (!ph.reuse) {
                            row.simd.encodePrepHalf(e, &k.simd.?, raw.k, rows, x.buffer, x.offset, k.fits_words.?, 0, k.prep_words.?, 0);
                            e.barrier();
                        }
                        row.simd.encodeHalf(e, ph.call, m, x.buffer, x.offset, y.buffer, y.offset, k.fits_words.?, 0, k.prep_words.?, 0);
                    } else if (try quant_simd.sumsCall(k, m, c, rows)) |summed| {
                        // prompt rows' chunk pairs read their group sums from a prepass, not each tile's shuffles
                        row.simd.encodePrep(e, &k.simd.?, raw.k, rows, x.buffer, x.offset, k.sum_words.?, 0);
                        e.barrier();
                        row.simd.encodeSums(e, summed, m, x.buffer, x.offset, y.buffer, y.offset, k.sum_words.?, 0);
                    } else row.simd.encode(e, c, m, x.buffer, x.offset, y.buffer, y.offset);
                }
                try span.end();
                return;
            }
            if (k.row_pipelines == null) k.row_pipelines = try row.Pipelines.load(k.device);
            const call = try row.call(&k.row_pipelines.?, raw, rows, false);
            e.setPipeline(call.pipeline);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(raw.w, raw.w_off, 1);
            e.setBuffer(raw.scales, raw.s_off, 2);
            e.setBuffer(raw.biases, raw.b_off, 3);
            e.setValue(call.dims, 4);
            e.setBuffer(y.buffer, y.offset, 5);
            e.dispatchGroups(.{ .width = call.groups }, .{ .width = call.threads });
            try span.end();
            return;
        }
        const reg = (p.bits == 4 or p.bits == 5 or p.bits == 6 or p.bits == 8) and p.group == 64;
        // 8-bit g64 has no skip or cut launch under the kernel contract, so it keeps the refusal it had off reg.
        if ((!reg or p.bits == 8) and (skip > 0 or cut[1] > 0)) return error.BadCoreProjectionRows;
        if (reg and p.plain and qk_rows and skip == 0 and cut[1] == 0) {
            try k.quantQk(e, p, x, xs, y, rows, sk);
            try span.end();
            return;
        }
        // A plain matrix off qk: tf_lane_reg on its reg copy when it has one, else the cooperative kernel.
        const words = if (p.plain) p.reg_copy orelse p.words else p.words;
        // Long keys: reg rows past 128 on Ultras; non-reg rows past 16 on tensor units; cooperative stays short.
        const long = if (on_reg) longKey(k.long_prompt, k.prompt, rows) else !reg and k.prompt and rows > 16 and (k.long_prompt or k.device.tensorUnits());
        const sums: ?Sums = if (on_reg or (p.bits == 8 and p.group == 64)) xs else null;
        const entry = try k.laneEntry(p, sk, skip, cut, long, reg and !on_reg, sums == null, if (on_reg) regBlocks(k.long_prompt, k.prompt, p.bits, rows) else .{});
        const w = lane.Ref{ .buf = words.buffer, .off = words.offset };
        const sb = lane.Ref{ .buf = p.pairs.buffer, .off = p.pairs.offset };
        const active: *const lane.Projection = if (k.myelin) |mh| blk: {
            if (on_reg) {
                const chosen = mh.dispatch(mh.ctx, p.n, p.k, p.bits, @intCast(p.group), @intCast(sk), skip, cut, cut[1] > 0, k.prompt, sums != null, rows, k.long_prompt, w, sb, entry.value_ptr);
                break :blk if (rows > chosen.max_rows and chosen.max_rows < entry.value_ptr.max_rows) entry.value_ptr else chosen;
            }
            break :blk entry.value_ptr;
        } else entry.value_ptr;
        const step = active.max_rows;
        var first: u32 = 0;
        while (first < rows) : (first += step) {
            const xr = lane.Ref{ .buf = x.buffer, .off = x.offset + @as(usize, first) * p.k * 2 };
            const yr = lane.Ref{ .buf = y.buffer, .off = y.offset + @as(usize, first) * p.n * @as(usize, if (cut[1] > 0) 4 else 2) };
            if (sums) |s| try active.encodeSums(e, xr, w, sb, .{ .ref = .{ .buf = s.ref.buffer, .off = s.ref.offset + @as(usize, first) * 4 }, .stride = s.stride }, yr, @min(rows - first, step)) else try active.encode(e, xr, w, sb, yr, @min(rows - first, step));
        }
        try span.end();
    }

    /// qk on a plain matrix, 128 rows a dispatch, on the producer's group sums or else the reg entry's tf_lane_sums.
    fn quantQk(k: *Kernels, e: mtl.ComputeEncoder, p: projection.Linear, x: Ref, xs: ?Sums, y: Ref, rows: u32, sk: u32) !void {
        if (k.qks == null) k.qks = qk.Pipelines.init(k.allocator, k.device);
        k.qks.?.single = if (k.prompt) 0 else k.single_qk;
        const own = if (xs == null) try k.laneEntry(p, sk, 0, .{ 0, 0 }, false, false, false, .{}) else null;
        return @import("quant_qk.zig").encode(&k.qks.?, e, p, x, xs, y, rows, sk, own);
    }

    /// simd_qmm's tiles at any width (4-bit: its bits), else the row kernel; output row m at y + m * stride values.
    pub fn strided(k: *Kernels, input_encoder: mtl.ComputeEncoder, raw: row.Weights, x: Ref, y: Ref, rows: u32, stride: u32, whole: usize) !void {
        // `whole` is the checkpoint matrix's rows (0: the staged rows), so a rank splits K as one Mac does.
        var span = profile.begin(k.profiler, input_encoder, .dense);
        span.shape = .{ .n = @intCast(raw.n), .k = @intCast(raw.k), .sk = 1, .bits = raw.bits };
        errdefer span.cancel();
        const e = span.encoder;
        if (k.tiled(raw)) {
            if (k.simd_bits == null) k.simd_bits = try row.simd_bits.Pipelines.load(k.device);
            const m = row.simd_bits.Matrix{ .w = raw.w, .w_off = raw.w_off, .scales = raw.scales, .s_off = raw.s_off, .biases = raw.biases, .b_off = raw.b_off };
            const scalar = rows <= row.simd.max_scalar_rows and try quant_simd.bitTwin(k, m, raw, whole); // loads the tiles before they're read
            const call = try row.simd_bits.call(&k.simd_bits.?, raw.bits, raw.n, raw.k, rows, stride, scalar, whole);
            row.simd_bits.encode(e, call, m, x.buffer, x.offset, y.buffer, y.offset);
            try span.end();
            return;
        }
        if (k.row_pipelines == null) k.row_pipelines = try row.Pipelines.load(k.device);
        const call = try row.callStrided(&k.row_pipelines.?, raw, rows, stride);
        e.setPipeline(call.pipeline);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(raw.w, raw.w_off, 1);
        e.setBuffer(raw.scales, raw.s_off, 2);
        e.setBuffer(raw.biases, raw.b_off, 3);
        e.setValue(call.dims, 4);
        e.setBuffer(y.buffer, y.offset, 5);
        e.dispatchGroups(.{ .width = call.groups }, .{ .width = call.threads });
        try span.end();
    }

    /// Groups of 64 with fp32 sums at a width the tiles unpack, where raw matrices take the tiles.
    fn tiled(k: *const Kernels, raw: row.Weights) bool {
        return k.raw_tiles and raw.group == 64 and raw.sum == .f32 and raw.n % 8 == 0 and std.mem.indexOfScalar(u8, &row.simd_bits.bit_widths, raw.bits) != null;
    }

    pub fn sum(k: *Kernels, input_encoder: mtl.ComputeEncoder, x: Ref, dims: Ref, xs: Ref, width: u32, rows: u32) !void {
        var span = profile.begin(k.profiler, input_encoder, .xsum);
        errdefer span.cancel();
        const e = span.encoder;

        const d = try k.getOpen(.{ .kind = .xsum, .k = width }, rows);
        d.bind(e);
        bind(e, .{ x, dims, xs });
        e.dispatchThreads(mtl.Size.of(width / 64, padded(rows), 1), d.tg(@min(width / 64, 256), 1, 1));
        try span.end();
    }
    pub fn norm(k: *Kernels, input_encoder: mtl.ComputeEncoder, h: Ref, residual: ?Ref, weight: Ref, eps: Ref, dims: Ref, combined: Ref, out: Ref, xs: Ref, width: u32, rows: u32) !void {
        return k.normShift(input_encoder, h, residual, weight, eps, dims, combined, out, xs, width, rows, false);
    }
    pub fn normShift(k: *Kernels, input_encoder: mtl.ComputeEncoder, h: Ref, residual: ?Ref, weight: Ref, eps: Ref, dims: Ref, combined: Ref, out: Ref, xs: Ref, width: u32, rows: u32, shift: bool) !void {
        var span = profile.begin(k.profiler, input_encoder, .norm);
        errdefer span.cancel();
        const e = span.encoder;
        const xs_group = k.xsGroup(width);
        const xs_on = xs_group != 0;
        const d = try k.getOpen(.{ .kind = if (residual != null) .norm else .input_norm, .k = width, .xs = xs_on, .xs_group = xs_group, .shift = shift }, rows);
        d.bind(e);
        if (residual) |r| bind(e, .{ h, r, weight, eps, dims, combined, out, xs }) else bind(e, .{ h, weight, eps, dims, out, xs });
        e.dispatchGroups(mtl.Size.of(1, if (xs_on) padded(rows) else rows, 1), d.tg(width / 16, 1, 1));
        if (comptime @hasDecl(@import("core"), "sensenova_loop")) {
            k.sn_xs128 = if (xs_group == 128) .{ .x = out, .sums = .{ .ref = .{ .buf = xs.buffer, .off = xs.offset }, .stride = padded(rows) } } else null;
        }
        k.fits = null;
        // tf_sq_fits's words and tf_sq_prep_h's sums and halves for this output: its prompt rows may take half operands
        if (k.raw_tiles and rows >= half_rows) {
            if (k.simd == null) k.simd = try row.simd.Pipelines.load(k.device);
            try quant_simd.ensureBuf(k, &k.fits_words, row.simd.fitsBytes(width, @import("gpu_frame.zig").max_rows));
            try quant_simd.ensureBuf(k, &k.prep_words, row.simd.prepBytes(width, @import("gpu_frame.zig").max_rows, true));
            e.barrier();
            row.simd.encodePrepHalf(e, &k.simd.?, width, rows, out.buffer, out.offset, k.fits_words.?, 0, k.prep_words.?, 0);
            e.barrier();
            k.fits = .{ .x = out, .rows = rows, .k = width };
        }
        try span.end();
    }

    /// Prompt rows [base, base + 128) into the Neural Engine's fp16 input planes [hidden][128].
    pub fn aneInput(k: *Kernels, input_encoder: mtl.ComputeEncoder, x: Ref, dims: Ref, planes: Ref, hidden: u32, width: u32, columns: u32, base: u32) !void {
        var span = profile.begin(k.profiler, input_encoder, .copy);
        errdefer span.cancel();
        const e = span.encoder;
        e.setPipeline(try k.get(.{ .kind = .ane_input, .k = hidden, .n = width, .tile = columns }));
        bind(e, .{ x, dims, planes });
        e.setValue(@as(i32, @intCast(base)), 3);
        e.dispatchThreads(mtl.Size.of(128, hidden, 1), mtl.Size.of(128, 1, 1));
        try span.end();
    }
    /// `mlp` over 64-column groups from `first`; gate/up below `columns` come from the Neural Engine's planes.
    pub fn mlpAne(k: *Kernels, input_encoder: mtl.ComputeEncoder, gate: Ref, up: Ref, dims: Ref, out: Ref, xs: Ref, planes: Ref, hidden: u32, width: u32, columns: u32, rows: u32, first: u32, groups: u32) !void {
        var span = profile.begin(k.profiler, input_encoder, .activation);
        errdefer span.cancel();
        const e = span.encoder;
        e.setPipeline(try k.get(.{ .kind = .mlp_ane, .k = hidden, .n = width, .tile = columns }));
        bind(e, .{ gate, up, dims, out, xs, planes });
        e.setValue(first, 6);
        e.dispatchGroups(mtl.Size.of(groups, padded(rows), 1), mtl.Size.of(64, 1, 1));
        try span.end();
    }
    /// Add the ANE fp16 partial to the GPU fp32 partial for these rows, rounding once to bf16.
    pub fn addAne(k: *Kernels, input_encoder: mtl.ComputeEncoder, partial: Ref, planes: Ref, y: Ref, hidden: u32, width: u32, columns: u32, rows: u32, base: u32) !void {
        var span = profile.begin(k.profiler, input_encoder, .copy);
        errdefer span.cancel();
        const e = span.encoder;
        e.setPipeline(try k.get(.{ .kind = .add_ane, .k = hidden, .n = width, .tile = columns }));
        bind(e, .{ partial, planes, y });
        e.setValue(@as(i32, @intCast(base)), 3);
        e.dispatchThreads(mtl.Size.of(hidden, rows, 1), mtl.Size.of(256, 1, 1));
        try span.end();
    }
    pub fn mlp(k: *Kernels, input_encoder: mtl.ComputeEncoder, gate: Ref, up: Ref, dims: Ref, out: Ref, xs: Ref, width: u32, rows: u32) !void {
        var span = profile.begin(k.profiler, input_encoder, .activation);
        errdefer span.cancel();
        const e = span.encoder;
        const xs_group = k.xsGroup(width);
        const xs_on = xs_group != 0;
        const grp_w: u32 = if (xs_group == 128) 128 else 64;
        if (@import("core_delta").flat_glue) {
            const pipeline = try k.get(.{ .kind = .mlp_rows, .k = width, .n = width, .xs = xs_on, .xs_group = xs_group });
            if (pipeline.maxThreads() >= 256) {
                e.setPipeline(pipeline);
                bind(e, .{ gate, up, dims, out, xs });
                e.setValue(width, 5);
                e.dispatchGroups(mtl.Size.of(width / 64, padded(rows) / 16, 1), mtl.Size.of(256, 1, 1));
                try span.end();
                return;
            }
        }
        const d = try k.getOpen(.{ .kind = .mlp, .k = width, .n = width, .xs = xs_on, .xs_group = xs_group }, rows);
        d.bind(e);
        bind(e, .{ gate, up, dims, out, xs });
        e.dispatchGroups(mtl.Size.of(width / grp_w, if (xs_on) padded(rows) else rows, 1), d.tg(grp_w, 1, 1));
        if (comptime @hasDecl(@import("core"), "sensenova_loop")) {
            k.sn_xs128 = if (xs_group == 128) .{ .x = out, .sums = .{ .ref = .{ .buf = xs.buffer, .off = xs.offset }, .stride = padded(rows) } } else null;
        }
        try span.end();
    }
    /// The MLP's silu·mul staged inside the down projection's scalar GEMV: one dispatch, `mlp` + `quant`'s bits.
    pub fn gluDown(k: *Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, gate: Ref, up: Ref, y: Ref, width: u32, rows: u32) !bool {
        const enabled = struct {
            var env: ?bool = null;
        };
        comptime @import("sys").environment.registered("TF_Q27_GLU");
        if (enabled.env == null) enabled.env = try @import("sys").environment.read(bool, "TF_Q27_GLU", false);
        if (!enabled.env.?) return false;
        if (p.runs.len > 0) return false; // a composite down projection would need the fused row stride
        const raw = p.raw orelse return false;
        if (raw.bits != 4 or raw.group != 64 or raw.sum != .f32 or raw.n % 8 != 0 or raw.k != width or p.tile != 32) return false;
        if (rows == 0 or rows > row.simd.max_scalar_rows) return false;
        const m = row.simd.Matrix{ .w = raw.w, .w_off = raw.w_off, .scales = raw.scales, .s_off = raw.s_off, .biases = raw.biases, .b_off = raw.b_off, .n = raw.n, .k = raw.k };
        if (!try quant_simd.twin(k, m)) return false; // the fused kernel keeps the scalar twin's shape
        if (!try quant_simd.gluTwin(k, m, width)) return false;
        const gn = if (p.gn != 0) p.gn else p.n;
        const c = row.simd.callGlu(&k.simd.?, raw.n, raw.k, rows, gn) catch return false;
        var span = profile.begin(k.profiler, input_encoder, .dense);
        span.shape = .{ .n = @intCast(raw.n), .k = @intCast(raw.k), .sk = 1, .bits = raw.bits };
        errdefer span.cancel();
        row.simd.encodeGlu(span.encoder, c, m, gate.buffer, gate.offset, up.buffer, up.offset, y.buffer, y.offset);
        try span.end();
        return true;
    }
    /// A normShift's XO folded into the following projection's tf_sq_nrm staging; threadgroup 0 writes HO.
    pub fn nrmQuant(k: *Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, h: Ref, r: ?Ref, wt: Ref, eps: Ref, ho: Ref, y: Ref, width: u32, rows: u32, shift: bool) !bool {
        const enabled = struct {
            var env: ?bool = null;
        };
        comptime @import("sys").environment.registered("TF_Q27_NRM");
        if (enabled.env == null) enabled.env = try @import("sys").environment.read(bool, "TF_Q27_NRM", false);
        if (!enabled.env.?) return false;
        if (rows == 0 or rows > row.simd.max_scalar_rows) return false;
        // A composite (runs) projection: one tf_sq_nrm per member at fused stride p.n; only the first writes HO.
        const single = [1]projection.Run{.{ .linear = p, .first = 0 }};
        const members: []const projection.Run = if (p.runs.len > 0) p.runs else &single;
        for (members) |run| {
            const raw = run.linear.raw orelse return false;
            if (raw.bits != 4 or raw.group != 64 or raw.sum != .f32 or raw.n % 8 != 0 or raw.k != width or run.linear.tile != 32) return false;
        }
        for (members) |run| {
            const raw = run.linear.raw.?;
            const m = row.simd.Matrix{ .w = raw.w, .w_off = raw.w_off, .scales = raw.scales, .s_off = raw.s_off, .biases = raw.biases, .b_off = raw.b_off, .n = raw.n, .k = raw.k };
            if (!try quant_simd.twin(k, m)) return false; // the fused kernel keeps the scalar twin's shape
            if (!try quant_simd.nrmTwin(k, m, width, shift, r != null)) return false;
        }
        var span = profile.begin(k.profiler, input_encoder, .dense);
        span.shape = .{ .n = @intCast(p.n), .k = @intCast(width), .sk = 1, .bits = 4 };
        errdefer span.cancel();
        const rb = if (r) |rr| rr else h; // buffer 6 stays bound for the kernel's signature; has_r gates its reads
        for (members, 0..) |run, ri| {
            const raw = run.linear.raw.?;
            const m = row.simd.Matrix{ .w = raw.w, .w_off = raw.w_off, .scales = raw.scales, .s_off = raw.s_off, .biases = raw.biases, .b_off = raw.b_off, .n = raw.n, .k = raw.k };
            const gn = if (run.linear.gn != 0) run.linear.gn else p.n;
            const yn = if (p.runs.len > 0) p.n else raw.n;
            const c = row.simd.callNrm(&k.simd.?, raw.n, raw.k, rows, gn, shift, r != null, yn, ri == 0 and r != null) catch return false;
            row.simd.encodeNrm(span.encoder, c, m, h.buffer, h.offset, y.buffer, y.offset + @as(usize, run.first) * 2, rb.buffer, rb.offset, wt.buffer, wt.offset, eps.buffer, eps.offset, ho.buffer, ho.offset);
        }
        try span.end();
        k.fits = null; // the staged row replaces the norm's output, so no prompt half words stand
        return true;
    }
};
/// A norm's output of this many rows or more gets tf_sq_fits's words: prompt chunks, not decode or verify rows.
pub const half_rows = 64;
/// A norm's output, its rows and width: the words in `Kernels.fits_words` are its.
const Fits = struct { x: Ref, rows: u32, k: u32 };

pub const padded = quant_source.padded;

const bind = quant_source.bind;

pub const specializedSource = quant_source.specializedSource;
