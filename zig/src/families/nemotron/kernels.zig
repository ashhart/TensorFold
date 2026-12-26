//! Nemotron's pipelines, compiled at run time from the embedded sources with MLX's custom-kernel options.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const simd_attention = @import("simd_attention.zig");
const row = @import("../../core/row_projection.zig");
const lora = @import("lora_zero_skip.zig");

pub const glue_names = [_][:0]const u8{ "tf_embed_q4", "tf_embed_bits", "tf_rms_mlx", "tf_argmax_bf16", "tf_kv_write", "tf_attn_q", "tf_attn_out", "tf_copy_rows", "tf_copy_u32", "tf_coop_combine" };

/// Tree windows (nemotron_tree.metal): Mamba by parent for every forward, tree attention, compaction, gathers, top-k.
pub const tree_names = [_][:0]const u8{ "tf_tree_conv", "tf_tree_scan", "tf_tree_tail", "tf_tree_merge", "tf_kv_compact", "tf_gather_rows", "tf_topk_probs", "tf_lane_tokens", "tf_tree_conv_bolt", "tf_tree_scan_bolt" };

/// A lone stream's GPU-side round (nemotron_round.metal): the verify's arguments, the accept, the stop, a row gather.
pub const round_names = [_][:0]const u8{ "tf_round_args", "tf_round_accept", "tf_round_gather", "tf_round_root", "tf_round_top1", "tf_round_copy", "tf_round_tail", "tf_round_sib", "tf_round_attsel" };

/// The MTP head's fused one-row kernels (nemotron_head.metal).
pub const head_names = [_][:0]const u8{ "tf_head_prep", "tf_head_norm" };

/// Keyed draws over the whole vocabulary for rows whose top_k is off or above tf_gpu_sample's 1,024.
pub const sample_names = [_][:0]const u8{ "tf_sample_full", "tf_sample_full_ids" };

/// Learning in the weights (train.metal, train_mixers.metal): the low-rank change, Adam, and each layer's backward.
pub const train_names = [_][:0]const u8{ "tf_train_head_t", "tf_train_softmax", "tf_train_dequant_t", "tf_train_narrow", "tf_train_add", "tf_train_experts_tiles", "tf_train_experts_mm", "tf_train_rms_back", "tf_train_lora_in", "tf_train_gate", "tf_lesson_latch", "tf_train_project", "tf_train_lora_out", "tf_train_lora_db", "tf_train_lora_dxa", "tf_train_lora_dx", "tf_train_sketch", "tf_train_relu2_back", "tf_train_pairs_in", "tf_train_pairs_out", "tf_train_adam", "tf_train_zero", "tf_train_widen", "tf_residual", "tf_train_route_back", "tf_train_rest_back", "tf_train_nudge", "tf_pocket_relu2", "tf_pocket_relu2_rows", "tf_train_copy_cols", "tf_pocket_in", "tf_train_lora_out_skip" };
pub const mixer_names = [_][:0]const u8{ "tf_train_dt", "tf_train_ssm_fwd", "tf_train_ssm_back", "tf_train_ssm_bc", "tf_train_gate_back", "tf_train_conv_back", "tf_train_dt_back", "tf_train_attn_q", "tf_train_attn_kv" };

/// Routed experts taking member rows 2 or 4 at a time (nemotron_experts.metal); rows2r8: 8 rows a simdgroup.
pub const rows_names = [_][:0]const u8{ "tf_xup_rows2", "tf_xdown_rows2", "tf_xup_rows4", "tf_xdown_rows4", "tf_xup_w3", "tf_xdown_w3", "tf_xup_rows2r8", "tf_xdown_rows2r8" };

/// Routed-expert kernels at other (rows a simdgroup, simdgroups a threadgroup): each row's arithmetic is unchanged.
pub const geometries = [_][2]usize{ .{ 2, 2 }, .{ 8, 2 }, .{ 4, 4 }, .{ 8, 4 }, .{ 4, 1 }, .{ 2, 4 } };

fn geoName(comptime which: []const u8, comptime g: [2]usize) [:0]const u8 {
    return std.fmt.comptimePrint("tf_x{s}_{d}_{d}", .{ which, g[0], g[1] });
}

pub const geo_names = blk: {
    var names: [2 * geometries.len][:0]const u8 = undefined;
    for (geometries, 0..) |g, i| {
        names[i] = geoName("up", g);
        names[geometries.len + i] = geoName("down", g);
    }
    break :blk names;
};

fn generated(comptime key: []const u8) sources.nemotron.Kernel {
    for (sources.nemotron.all) |k| if (std.mem.eql(u8, k.key, key)) return k;
    unreachable;
}

/// The generated expert source with explicit instantiations at each geometry (template args after RPS, SG).
fn geoSource(comptime key: []const u8, comptime which: []const u8, comptime head: []const u8, comptime tail: []const u8) []const u8 {
    const k = comptime generated(key);
    var text: []const u8 = k.source ++ @import("geo_source.zig").body(k.source, "nemotron_rows_expert");
    for (geometries) |g| {
        const args = std.fmt.comptimePrint("<{s}, {d}, {d}{s}>", .{ head, g[0], g[1], tail });
        const function = if (g[0] == 2) "tf_geo_experts" else "nemotron_rows_expert";
        text = text ++ "\ntemplate [[host_name(\"" ++ geoName(which, g) ++ "\")]] [[kernel]] decltype(" ++ function ++ args ++ ") " ++ function ++ args ++ ";";
    }
    return text ++ "\n";
}

pub const geo_up = geoSource("expert_up", "up", "2688, 1856, 64", ", 6");
pub const geo_down = geoSource("expert_down", "down", "1856, 2688, 64", "");

pub const total = sources.nemotron.all.len + glue_names.len + geo_names.len + rows_names.len + tree_names.len + round_names.len + head_names.len + sample_names.len + train_names.len + mixer_names.len;

/// A pipeline index's kernel key (generated) or function name (glue).
pub fn keyOf(i: usize) []const u8 {
    inline for (sources.nemotron.all, 0..) |k, j| if (i == j) return k.key;
    const g = i - sources.nemotron.all.len;
    if (g < glue_names.len) return glue_names[g];
    if (g < glue_names.len + geo_names.len) return geo_names[g - glue_names.len];
    const r = g - glue_names.len - geo_names.len;
    if (r < rows_names.len) return rows_names[r];
    const t = r - rows_names.len;
    if (t < tree_names.len) return tree_names[t];
    const u = t - tree_names.len;
    if (u < round_names.len) return round_names[u];
    const h = u - round_names.len;
    if (h < head_names.len) return head_names[h];
    const q = h - head_names.len;
    if (q < sample_names.len) return sample_names[q];
    const y = q - sample_names.len;
    return if (y < train_names.len) train_names[y] else mixer_names[y - train_names.len];
}

/// Every source the pipelines compile from and the prebuilt library, hashed: a learned prompt state's identity.
pub fn sourceHash() u64 {
    var h = std.hash.Wyhash.init(0x6e);
    inline for (sources.nemotron.all) |k| h.update(k.source);
    for ([_][]const u8{ sources.nemotron_glue, sources.nemotron_experts, sources.nemotron_tree, sources.nemotron_round, sources.nemotron_head, sources.nemotron_sample, sources.nax, sources.core_row_projection, sources.core_row_projection_legacy, sources.packed_metallib }) |s| h.update(s);
    for (sources.prefill) |f| h.update(f.text);
    return h.final();
}

pub const Kernels = struct {
    pipelines: [total]?mtl.Pipeline = @splat(null), // null: a packed kernel this system could not build (see load)
    rows: ?row.Pipelines = null, // the core's row projections: chips without tensor units, and widths but 4/64
    bits: ?*row.simd_bits.Pipelines = null, // prompt chunks' tiles at widths but 4/64 (the model owns them)
    gathers: []const @import("prefill_w.zig").Gathers = &.{}, // prompt chunks' routed experts at widths but 4/64 (model's)
    paged: ?*const @import("kv_pages.zig").Pipelines = null, // TF_NEMOTRON_METAL_KV_PAGES: the twins (the backend's)
    /// Windows this wide take tf_x*_rows2r8 (two members a pass, 8 rows a simdgroup): 16 on the M1, else never.
    wide_rows: usize = std.math.maxInt(usize),
    zero_skip: bool = false, // TF_LORA_ZERO_SKIP=1 as the kernels loaded: loraOut is lora.sparse (off: main's dense)

    /// The learned change's output kernel: main's dense loop unless TF_LORA_ZERO_SKIP=1 chose the zero-skipping one.
    pub fn loraOut(self: *const Kernels) mtl.Pipeline {
        return if (self.zero_skip) self.get(lora.sparse) else self.get(lora.dense);
    }

    /// The pipeline of a generated kernel (by its generator key) or a glue kernel (by function name).
    pub fn get(self: *const Kernels, comptime key: []const u8) mtl.Pipeline {
        return self.pipelines[comptime index(key)] orelse std.debug.panic("Nemotron kernel {s} did not build here", .{key});
    }

    /// A generated kernel whose Metal function name starts with `prefix` (fixture checks look kernels up by name).
    pub fn byPrefix(self: *const Kernels, prefix: []const u8) ?mtl.Pipeline {
        inline for (sources.nemotron.all, 0..) |k, i| {
            if (std.mem.startsWith(u8, k.function, prefix)) return self.pipelines[i];
        }
        return null;
    }

    /// A glue kernel by function name.
    pub fn glue(self: *const Kernels, name: []const u8) ?mtl.Pipeline {
        inline for (glue_names, 0..) |n, i| {
            if (std.mem.eql(u8, n, name)) return self.pipelines[sources.nemotron.all.len + i];
        }
        return null;
    }

    pub fn deinit(self: *Kernels) void {
        for (self.pipelines) |p| if (p) |q| q.deinit();
        if (self.rows) |*r| r.deinit();
    }
};

fn index(comptime key: []const u8) usize {
    inline for (sources.nemotron.all, 0..) |k, i| if (comptime std.mem.eql(u8, k.key, key)) return i;
    inline for (glue_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return sources.nemotron.all.len + i;
    inline for (geo_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return sources.nemotron.all.len + glue_names.len + i;
    inline for (rows_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return sources.nemotron.all.len + glue_names.len + geo_names.len + i;
    inline for (tree_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return sources.nemotron.all.len + glue_names.len + geo_names.len + rows_names.len + i;
    inline for (round_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return sources.nemotron.all.len + glue_names.len + geo_names.len + rows_names.len + tree_names.len + i;
    inline for (head_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return sources.nemotron.all.len + glue_names.len + geo_names.len + rows_names.len + tree_names.len + round_names.len + i;
    const tail = train_names.len + mixer_names.len;
    inline for (sample_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return total - tail - sample_names.len + i;
    inline for (train_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return total - train_names.len - mixer_names.len + i;
    inline for (mixer_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, key)) return total - mixer_names.len + i;
    @compileError("no Nemotron kernel " ++ key);
}

const Job = struct {
    device: mtl.Device,
    source: []const u8,
    names: []const [:0]const u8,
    out: []?mtl.Pipeline,
    /// The prebuilt metallib for packed sources when the runtime compiler refuses uint4b_format; the loader owns it.
    prebuilt: ?mtl.Library = null,
    /// A packed kernel this chip never dispatches (Forward.rowCall takes its projections): a failure leaves it null.
    optional: bool = false,
    failed: bool = false,
};

/// The packed kernels' tensor-inline construct: macOS 26.3's runtime compiler refuses it, the offline one accepts it.
pub const probe_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void tf_uint4b_probe(device uchar* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    \\  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> w((device uchar*)out, dextents<int32_t, 2>(4, 8));
    \\  if (i > 8) out[i] = out[i] + 1;
    \\}
;

/// Whether this runtime compiler accepts the packed kernels' sources: one probe, compiled now.
pub fn tensorInlineOk(device: mtl.Device) bool {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var lib = mtl.Library.fromSource(device, probe_source, mtl.CompileOptions.mlx()) catch return false;
    lib.deinit();
    return true;
}

/// Whether a source is one of the packed kernels the prebuilt metallib carries.
fn usesPacked(source: []const u8) bool {
    return std.mem.indexOf(u8, source, "uint4b_format") != null;
}

fn compile(job: *Job) void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const owned = job.prebuilt == null;
    const lib = job.prebuilt orelse ((if (job.optional) mtl.Library.fromSourceNoLog(job.device, job.source, mtl.CompileOptions.mlx()) else mtl.Library.fromSource(job.device, job.source, mtl.CompileOptions.mlx())) catch {
        job.failed = true;
        return;
    });
    defer if (owned) lib.deinit();
    for (job.names, job.out) |name, *p| {
        const made = if (job.optional) mtl.Pipeline.initOptional(job.device, lib, name, false) else mtl.Pipeline.init(job.device, lib, name, false);
        p.* = made catch {
            job.failed = true;
            return;
        };
    }
}

/// Compile every source on worker threads, one library each as MLX does; refused packed kernels use the metallib.
pub fn load(allocator: std.mem.Allocator, device: mtl.Device) !Kernels {
    var prebuilt: ?mtl.Library = null;
    defer if (prebuilt) |*l| l.deinit();
    if (!tensorInlineOk(device)) {
        if (sources.packed_metallib.len == 0) {
            if (device.tensorUnits()) return error.PrebuiltMetallibMissing;
        } else if (mtl.Library.fromBytes(device, sources.packed_metallib)) |lib| {
            prebuilt = lib;
            std.log.info("packed kernels from the prebuilt metallib: this runtime compiler refuses uint4b_format", .{});
        } else |e| {
            if (device.tensorUnits()) return e;
            std.log.warn("prebuilt packed metallib unavailable on this OS; this chip takes the row projections instead", .{});
        }
    }
    return loadWith(allocator, device, prebuilt);
}

/// `load` with the packed kernels' library given; without tensor units a packed kernel that fails to build stays null.
fn loadWith(allocator: std.mem.Allocator, device: mtl.Device, prebuilt: ?mtl.Library) !Kernels {
    var k = Kernels{ .zero_skip = try lora.on() }; // read once, as the model opens; a malformed value refuses the load
    errdefer k.deinit(); // every pipeline starts null; errors return only before the workers start or after they join
    const jobs = try allocator.alloc(Job, sources.nemotron.all.len + 10);
    defer allocator.free(jobs);
    const names = try allocator.alloc([:0]const u8, sources.nemotron.all.len);
    defer allocator.free(names);
    inline for (sources.nemotron.all, 0..) |kernel, i| {
        names[i] = kernel.function;
        const packed_kernel = usesPacked(kernel.source);
        jobs[i] = .{ .device = device, .source = kernel.source, .names = names[i .. i + 1], .out = k.pipelines[i .. i + 1], .prebuilt = if (packed_kernel) prebuilt else null, .optional = packed_kernel and !device.tensorUnits() };
    }
    var rewritten: [sources.nemotron.all.len]?[]u8 = @splat(null);
    defer for (rewritten) |r| if (r) |text| allocator.free(text);
    if (!device.tensorUnits()) inline for (sources.nemotron.all, 0..) |kernel, i| {
        if (comptime std.mem.startsWith(u8, kernel.key, "attn_partial")) {
            rewritten[i] = try simd_attention.forGeneration(allocator, device.generation(), kernel.source);
            jobs[i].source = rewritten[i].?;
        }
    };
    if (device.tensorUnits()) {
        std.log.info("nemotron: attention partials compiled as written, tensor ops (applegpu generation {d})", .{device.generation()});
    } else {
        std.log.info("nemotron: attention partials SIMD-rewritten (applegpu generation {d}, no tensor units)", .{device.generation()});
    }
    const n = sources.nemotron.all.len;
    jobs[n] = .{ .device = device, .source = sources.nemotron_glue, .names = &glue_names, .out = k.pipelines[n .. n + glue_names.len] };
    const gp = n + glue_names.len;
    jobs[n + 1] = .{ .device = device, .source = geo_up, .names = geo_names[0..geometries.len], .out = k.pipelines[gp .. gp + geometries.len] };
    jobs[n + 2] = .{ .device = device, .source = geo_down, .names = geo_names[geometries.len..], .out = k.pipelines[gp + geometries.len .. gp + geo_names.len] };
    const xp = gp + geo_names.len;
    jobs[n + 3] = .{ .device = device, .source = sources.nemotron_experts, .names = &rows_names, .out = k.pipelines[xp .. xp + rows_names.len] };
    const tp = xp + rows_names.len;
    // before the M5 the tree tail reads tensor-op results in the simdgroup-matrix layout, like the rewritten attention
    const tree_source = if (device.tensorUnits()) sources.nemotron_tree else "#define TF_SIMD_LAYOUT 1\n" ++ sources.nemotron_tree;
    jobs[n + 4] = .{ .device = device, .source = tree_source, .names = &tree_names, .out = k.pipelines[tp .. tp + tree_names.len] };
    const rp = tp + tree_names.len;
    jobs[n + 5] = .{ .device = device, .source = sources.nemotron_round, .names = &round_names, .out = k.pipelines[rp .. rp + round_names.len] };
    const hp = rp + round_names.len;
    jobs[n + 6] = .{ .device = device, .source = sources.nemotron_head, .names = &head_names, .out = k.pipelines[hp .. hp + head_names.len] };
    const sp = hp + head_names.len + sample_names.len;
    jobs[n + 7] = .{ .device = device, .source = sources.nemotron_sample, .names = &sample_names, .out = k.pipelines[hp + head_names.len .. sp] };
    jobs[n + 8] = .{ .device = device, .source = sources.train, .names = &train_names, .out = k.pipelines[sp .. sp + train_names.len] };
    jobs[n + 9] = .{ .device = device, .source = sources.train_mixers, .names = &mixer_names, .out = k.pipelines[sp + train_names.len ..] };

    const workers = 10;
    var next = std.atomic.Value(usize).init(0);
    const Worker = struct {
        fn run(all: []Job, counter: *std.atomic.Value(usize)) void {
            while (true) {
                const i = counter.fetchAdd(1, .monotonic);
                if (i >= all.len) return;
                compile(&all[i]);
            }
        }
    };
    var threads: [workers]?std.Thread = @splat(null);
    for (&threads) |*t| t.* = std.Thread.spawn(.{}, Worker.run, .{ jobs, &next }) catch null;
    Worker.run(jobs, &next);
    for (threads) |t| if (t) |th| th.join();
    var absent: usize = 0;
    for (jobs) |j| {
        if (!j.failed) continue;
        if (!j.optional) return error.KernelCompile;
        absent += 1;
    }
    if (absent > 0) std.log.warn("{d} packed kernels did not build; this chip takes the row projections instead", .{absent});
    if (!device.tensorUnits()) k.rows = try row.Pipelines.load(device);
    if (device.generation() == 13) k.wide_rows = 16;
    return k;
}

test "the full-vocabulary sampler compiles at this macOS's Metal language with 1,024 threads a row" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const lib = try mtl.Library.fromSource(device, sources.nemotron_sample, mtl.CompileOptions.mlx());
    defer lib.deinit();
    for (sample_names) |name| {
        const p = try mtl.Pipeline.init(device, lib, name, false);
        defer p.deinit();
        try std.testing.expect(p.maxThreads() >= 1024);
    }
}

test "tf_pocket_in gives tf_train_lora_in then tf_pocket_relu2's bits at 1 and 16 rows over 1, 6 and 64 neurons and two widths" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromSource(device, sources.train, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var pipes: [3]mtl.Pipeline = undefined;
    for (&pipes, [_][:0]const u8{ "tf_train_lora_in", "tf_pocket_relu2", "tf_pocket_in" }) |*p, name| p.* = try mtl.Pipeline.init(device, lib, name, false);
    defer for (pipes) |p| p.deinit();
    const opts = mtl.ResourceOptions.shared;
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    var zeros: usize = 0;
    var positive: usize = 0;
    // the hidden size, as the MoE layers read x, and a width that leaves every lane a tail after its batches
    for ([_]usize{ 2688, 2728 }) |d| for ([_]usize{ 1, 16 }) |rows| for ([_]usize{ 1, 6, 64 }) |n| {
        const bufs = [_]mtl.Buffer{ try device.buffer(rows * d * 2, opts), try device.buffer(n * d * 4, opts), try device.buffer(rows * n * 4, opts), try device.buffer(rows * n * 4, opts), try device.buffer(rows * 4, opts) };
        defer for (bufs) |b| b.deinit();
        for (bufs[0].slice(u16, rows * d)) |*v| v.* = @intCast(@as(u32, @bitCast(rnd.floatNorm(f32))) >> 16);
        for (bufs[1].slice(f32, n * d)) |*v| v.* = rnd.floatNorm(f32) / 64;
        // unlike fills: a value either kernel leaves unwritten differs
        @memset(bufs[2].slice(u8, rows * n * 4), 0xff);
        @memset(bufs[3].slice(u8, rows * n * 4), 0x7f);
        const dims = [4]u32{ @intCast(rows), @intCast(d), @intCast(n), 0 };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        // as layers.pocket() dispatches its first two, then as pocketIn() its one (Enc.run: the group at most the grid)
        enc.setPipeline(pipes[0]);
        for ([_]mtl.Buffer{ bufs[0], bufs[1], bufs[2] }, 0..) |b, i| enc.setBuffer(b, 0, i);
        enc.setValue(dims, 3);
        enc.setBuffer(bufs[4], 0, 4);
        enc.dispatchThreads(mtl.Size.of(32 * n, rows, 1), mtl.Size.of(@min(256, 32 * n), 1, 1));
        enc.setPipeline(pipes[1]);
        enc.setBuffer(bufs[2], 0, 0);
        enc.setValue(@as(u32, @intCast(rows * n)), 1);
        enc.dispatchThreads(mtl.Size.of(rows * n, 1, 1), mtl.Size.of(@min(256, rows * n), 1, 1));
        enc.setPipeline(pipes[2]);
        for ([_]mtl.Buffer{ bufs[0], bufs[1], bufs[3] }, 0..) |b, i| enc.setBuffer(b, 0, i);
        enc.setValue(dims, 3);
        enc.dispatchThreads(mtl.Size.of(32 * n, rows, 1), mtl.Size.of(@min(256, 32 * n), 1, 1));
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
        try std.testing.expectEqualSlices(u8, bufs[2].slice(u8, rows * n * 4), bufs[3].slice(u8, rows * n * 4));
        for (bufs[3].slice(f32, rows * n)) |v| {
            if (v == 0) zeros += 1;
            if (v > 0) positive += 1;
        }
    };
    try std.testing.expect(zeros > 0 and positive > 0); // relu's both sides were met
}

test "the packed selection flags exactly the generated sources with uint4b_format" {
    var packed_count: usize = 0;
    for (sources.nemotron.all) |kernel| {
        if (usesPacked(kernel.source)) {
            packed_count += 1;
            try std.testing.expect(std.mem.startsWith(u8, kernel.key, "coop") or std.mem.startsWith(u8, kernel.key, "up_relu2"));
        } else try std.testing.expect(!std.mem.startsWith(u8, kernel.key, "coop") and !std.mem.startsWith(u8, kernel.key, "up_relu2"));
    }
    try std.testing.expect(packed_count >= 30); // the generator's coop and up_relu2 families
}

test "the probe accepts this runtime compiler, or the prebuilt metallib is present" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (tensorInlineOk(device)) return; // the sources compile: no fallback needed here
    if (sources.packed_metallib.len == 0) return skipNoPrebuilt();
}

test "the prebuilt metallib carries every packed kernel function" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (sources.packed_metallib.len == 0) return skipNoPrebuilt();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var lib = try mtl.Library.fromBytes(device, sources.packed_metallib);
    defer lib.deinit();
    for (sources.nemotron.all) |kernel| {
        if (!usesPacked(kernel.source)) continue;
        const id = try lib.function(kernel.function);
        mtl.objc.release(id);
    }
}

fn skipNoPrebuilt() error{SkipZigTest} {
    std.debug.print("no prebuilt nemotron_packed.metallib (built without Xcode's Metal compiler): packed check skipped\n", .{});
    return error.SkipZigTest;
}

test "without tensor units the kernels load when the packed ones cannot link, as on macOS 26.3" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (device.tensorUnits()) return error.SkipZigTest; // chips that dispatch the packed kernels still fail the load
    const gpa = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    // the library loads, then every packed pipeline fails to link, as on macOS 26.3
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try text.appendSlice(gpa, "#include <metal_stdlib>\nusing namespace metal;\n[[visible]] void tf_absent_for_test(device uchar* o);\n");
    for (sources.nemotron.all) |kernel| {
        if (usesPacked(kernel.source)) try text.print(gpa, "kernel void {s}(device uchar* o [[buffer(0)]]) {{ tf_absent_for_test(o); }}\n", .{kernel.function});
    }
    var stubs = try mtl.Library.fromSource(device, text.items, mtl.CompileOptions.mlx());
    defer stubs.deinit();
    var k = try loadWith(gpa, device, stubs);
    defer k.deinit();
    try std.testing.expect(k.rows != null);
    for (sources.nemotron.all) |kernel| try std.testing.expectEqual(!usesPacked(kernel.source), k.byPrefix(kernel.function) != null);
}

fn roundBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// `pipe`'s bf16 outputs against a CPU sum over every rank (dense) or over the ranks whose xa is not +-0 (`skip`).
fn runLoraOutCheck(device: mtl.Device, queue: mtl.Queue, pipe: mtl.Pipeline, skip: bool, xas: []const f32, bs: []const f32, y_init: []const u16, rows: usize, n_out: usize, rank: usize, scale: f32) !void {
    const gpa = std.testing.allocator;
    const xa = try device.buffer(@max(rows * rank, 1) * 4, mtl.ResourceOptions.shared);
    defer xa.deinit();
    const b = try device.buffer(@max(rank * n_out, 1) * 4, mtl.ResourceOptions.shared);
    defer b.deinit();
    const y = try device.buffer(rows * n_out * 2, mtl.ResourceOptions.shared);
    defer y.deinit();
    if (rows * rank > 0) @memcpy(xa.slice(f32, rows * rank), xas);
    if (rank * n_out > 0) @memcpy(b.slice(f32, rank * n_out), bs);
    const ys = y.slice(u16, rows * n_out);
    @memcpy(ys, y_init);

    const ref = try gpa.alloc(u16, rows * n_out);
    defer gpa.free(ref);
    for (0..rows) |r| {
        for (0..n_out) |j| {
            var acc: f32 = 0.0;
            for (0..rank) |q| if (!skip or @as(u32, @bitCast(xas[r * rank + q])) & 0x7fffffff != 0) {
                acc += xas[r * rank + q] * bs[q * n_out + j];
            };
            const prev: f32 = @bitCast(@as(u32, y_init[r * n_out + j]) << 16);
            ref[r * n_out + j] = roundBf16(prev + scale * acc);
        }
    }

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    enc.setPipeline(pipe);
    enc.setBuffer(xa, 0, 0);
    enc.setBuffer(b, 0, 1);
    enc.setBuffer(y, 0, 2);
    const dims = [4]u32{ @intCast(rows), @intCast(n_out), @intCast(rank), 0 };
    enc.setValue(dims, 3);
    enc.setValue(scale, 4);
    enc.dispatchThreads(mtl.Size.of(n_out, rows, 1), mtl.Size.of(256, 1, 1));
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
    for (ref, ys) |rv, gv| {
        if ((rv & 0x7fff) > 0x7f80) {
            try std.testing.expect((gv & 0x7fff) > 0x7f80);
        } else {
            try std.testing.expectEqual(rv, gv);
        }
    }
}

test "tf_train_lora_out sparse-skip matches dense accumulation across -0.0, NaN, partial edge and 3-tile ranks" {
    const gpa = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromSource(device, sources.train, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var prng = std.Random.DefaultPrng.init(0x511de_f00d);
    const rng = prng.random();
    const rows: usize = 5;
    const n_out: usize = 300;
    const rank: usize = 600;
    const xas = try gpa.alloc(f32, rows * rank);
    defer gpa.free(xas);
    @memset(xas, 0.0);
    // Row 0 closed, row 1 edge-offset q=200 & tile 2, row 2 active-zero-active, row 3 dense, row 4 NaN propagation.
    xas[1 * rank + 200] = 0.625;
    xas[1 * rank + 540] = -0.375;
    for (16..32) |q| xas[2 * rank + q] = (rng.float(f32) * 2.0 - 1.0) * 0.5;
    xas[2 * rank + 520] = 0.125;
    for (0..rank) |q| xas[3 * rank + q] = (rng.float(f32) * 2.0 - 1.0) * 0.25;
    xas[4 * rank + 199] = std.math.nan(f32);

    const bs = try gpa.alloc(f32, rank * n_out);
    defer gpa.free(bs);
    for (bs) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;

    const y_init = try gpa.alloc(u16, rows * n_out);
    defer gpa.free(y_init);
    for (y_init, 0..) |*v, idx| {
        v.* = if (idx % 7 == 0) 0x8000 else roundBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
    }

    for ([_][:0]const u8{ lora.dense, lora.sparse }, [_]bool{ false, true }) |name, skip| {
        const pipe = try mtl.Pipeline.init(device, lib, name, false);
        defer pipe.deinit();
        try runLoraOutCheck(device, queue, pipe, skip, xas, bs, y_init, rows, n_out, rank, 0.25);
        try runLoraOutCheck(device, queue, pipe, skip, xas, bs, y_init, rows, n_out, rank, -0.25);
        try runLoraOutCheck(device, queue, pipe, skip, xas[0..0], bs[0..0], y_init[0..n_out], 1, n_out, 0, 0.25);
        try runLoraOutCheck(device, queue, pipe, skip, xas[0..rank], bs, y_init[0..n_out], 1, n_out, rank, std.math.nan(f32));
        // the witness: xa 0 against a NaN or infinite learned b, y 1: main's dense kernel gives NaN, the skip keeps 1
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32) }) |bad| for ([_]f32{ 0.0, -0.0 }) |zero| {
            try runLoraOutCheck(device, queue, pipe, skip, &.{zero}, &.{bad}, &.{0x3f80}, 1, 1, 1, 1);
        };
    }
}
