//! The GLM image tower on CUDA as glm5_next/vision.py: patches to the language model's rows (rank 0 encodes).

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const core = @import("core");
const formats = @import("cuda_formats.zig");
const projection = @import("cuda_proj.zig");
const tower_names = @import("vision_names.zig");
const vcfg = @import("vision_config.zig");
const attn = @import("cuda_vision_attn.zig");

const H: i64 = 1024; // hidden
const HEADS = attn.HEADS;
const HD = attn.HD;
const MLP: i64 = 4096;
const PATCH: i64 = 1176; // 3 channels x 2 frames x 14 x 14
const MERGE: i64 = 2;
const PROJ: i64 = 10240; // the merger's SwiGLU width
pub const DEPTH = 24;
const CHUNK = attn.CHUNK;
const ROWS: i64 = 4096; // rows a linear's fp32 product covers (the scratch's bound)
pub const EPS: f32 = 1e-5;

const weights = @import("cuda_vision_weights.zig");
const Lin = weights.Lin;
const staging = @import("cuda_vision_stage.zig");
pub const Room = staging.Room;
const WS = 64 << 20; // cuBLASLt's workspace
pub const home = weights.home;

const Block = struct { n1: u64, n2: u64, qkv_w: Lin, qkv_b: u64, qn: u64, kn: u64, proj_w: Lin, proj_b: u64, g_w: Lin, g_b: u64, u_w: Lin, u_b: u64, d_w: Lin, d_b: u64 };

/// A tensor's module and the MIXED_PRECISION recipe that quantizes it.
const Quant = struct { module: []const u8, recipe: core.modelopt.Recipe };

/// `name`'s module and recipe when the checkpoint's recipes quantize it: its weight and scales are packed together.
fn quantOf(recipes: *const ?core.modelopt.Recipes, name: []const u8) ?Quant {
    const r = if (recipes.*) |*rs| rs else return null;
    inline for (.{ ".weight", ".weight_scale", ".weight_scale_2", ".input_scale" }) |suffix| {
        if (std.mem.endsWith(u8, name, suffix)) {
            const module = name[0 .. name.len - suffix.len];
            return if (r.of(module)) |recipe| .{ .module = module, .recipe = recipe } else null;
        }
    }
    return null;
}

/// A quantized projection as packed: its stored format, shape, packed bytes and NVFP4's global scale.
const Plan = struct { module: []const u8, format: formats.Format, n: usize, k: usize, codes: u64, scales: u64, global: f32 = 0 };

/// `q`'s weight classified against its recipe (formats.of; any other format refused by name) and its packed bytes.
fn plan(ck: *core.Checkpoint, q: Quant) !Plan {
    var nb: [160]u8 = undefined;
    const w = try ck.get(try std.fmt.bufPrint(&nb, "{s}.weight", .{q.module}));
    const scale_name = try std.fmt.bufPrint(&nb, "{s}.weight_scale", .{q.module});
    const s: ?core.checkpoint.Tensor = if (ck.has(scale_name)) try ck.get(scale_name) else null;
    const declared: formats.Declared = .{ .mixed = q.recipe };
    const stored: formats.Stored = .{ .weight = formats.metaOf(&w), .scale = if (s) |*x| formats.metaOf(x) else null };
    const got = formats.of(declared, stored) catch |e| return refuse(q.module, declared, stored, e);
    const n = w.shape[0];
    const k_in = if (got == .nvfp4) 2 * w.shape[1] else w.shape[1];
    if (n > std.math.maxInt(c_int) - 127 or k_in > std.math.maxInt(c_int)) return error.BadVisionShape;
    const padded = (n + 127) / 128 * 128;
    _ = std.math.mul(usize, padded, k_in) catch return error.BadVisionShape;
    if (k_in % 64 != 0) return refuse(q.module, declared, stored, error.BadVisionShape); // the packers' 64-input tiles
    switch (got) {
        .mxfp8 => {
            const k = w.shape[1];
            const npad = cuda.mxfp8.padded(n);
            return .{ .module = q.module, .format = got, .n = n, .k = k, .codes = npad * k, .scales = npad * (k / cuda.mxfp8.group) };
        },
        .nvfp4 => {
            const k = 2 * w.shape[1];
            const npad = cuda.nvfp4.padded(n);
            const g = try ck.get(try std.fmt.bufPrint(&nb, "{s}.weight_scale_2", .{q.module}));
            if (g.dtype != .f32 or g.numel() != 1) return refuse(q.module, declared, stored, error.NoGlobalScale);
            return .{ .module = q.module, .format = got, .n = n, .k = k, .codes = npad / 64 * (k / 64) * 512 * 4, .scales = npad * (k / 16), .global = std.mem.bytesToValue(f32, g.bytes[0..4]) };
        },
        else => return refuse(q.module, declared, stored, error.FormatMismatch),
    }
}

/// The tower holds no lane slice partials: each stored projection must run before any of its bytes upload.
fn fits(ql: cuda.qlinear.Linear, p: Plan) !void {
    if (p.format == .mxfp8) {
        const lane = ql.lane orelse return error.FormatNotLoaded;
        try projection.fits(lane, cuda.mxfp8.weight(0, 0, p.n, p.k));
    } else if (ql.nvfp4_prompt == null) return error.FormatNotLoaded;
}

/// The refusal, by the module's name: what it declares, what it stores and why the tower cannot read it.
fn refuse(module: []const u8, declared: formats.Declared, stored: formats.Stored, e: anyerror) error{UnreadableFormat} {
    var why: [320]u8 = undefined;
    std.log.err("{s} ({t}); the image tower reads MXFP8 and NVFP4 projections", .{ formats.describe(&why, module, declared, stored), e });
    return error.UnreadableFormat;
}

const LinKey = struct { m: u64, n: u64, k: u64, f32_out: bool };

/// glm_vision's kernels and the stream they run on.
pub const Run = struct {
    stream: cuda.Stream,
    f: Funcs,
};

pub const Funcs = struct {
    to_bf16: cuda.Function,
    bias: cuda.Function,
    embed32: cuda.Function,
    rmsnorm: cuda.Function,
    qkv: cuda.Function,
    qk: cuda.Function,
    softmax: cuda.Function,
    head_out: cuda.Function,
    swiglu: cuda.Function,
    ln_gelu: cuda.Function,
    inject: cuda.Function,

    pub fn load(m: cuda.Module) !Funcs {
        var f: Funcs = undefined;
        inline for (@typeInfo(Funcs).@"struct".field_names) |name| @field(f, name) = try m.function("glm_vis_" ++ name);
        return f;
    }
};

pub fn launch(r: *const Run, f: cuda.Function, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda_pdl.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, r.stream, a);
}

pub const Tower = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    lt: cuda.cublaslt.Library,
    out: i64 = vcfg.out_hidden, // the merged rows' width (the language model's)
    limit: f32 = 10, // the SwiGLUs' clamp; infinity: none
    mem: weights.Weights,
    blocks: [DEPTH]Block = undefined,
    patch_w: u64 = 0,
    patch_b: u64 = 0,
    post: u64 = 0,
    down_w: u64 = 0, // [out, 2, 2, 1024]: the conv's taps in the merge block's (row, col) order, then the channels
    down_b: u64 = 0,
    m_proj: Lin = .{ .bf16 = 0 },
    m_ln_w: u64 = 0,
    m_ln_b: u64 = 0,
    m_gate: Lin = .{ .bf16 = 0 },
    m_up: Lin = .{ .bf16 = 0 },
    m_down: Lin = .{ .bf16 = 0 },
    ql: cuda.qlinear.Linear, // the engine's lane and prompt GEMM, for the projections stored MXFP8 or NVFP4
    inv_freq: cuda.DeviceBuffer,
    linears: std.AutoHashMap(LinKey, cuda.cublaslt.Linear),
    ws: cuda.DeviceBuffer,
    ws_len: usize = WS,
    bytes: u64 = 0,
    staged: ?staging.Stage = null, // TF_GLM_VISION_HOST: the units' copies from host memory or the files into one slot
    stages: ?[]f32 = null, // checks: the fp32 stream after the patch embedding and after every block, read back
    full: ?cuda.vit.Attention = null, // TF_GLM_VISION_FUSED=1: vit's full attention, no scores or weights written

    /// The tower's tensors (either prefix) in one allocation: bf16 as stored, MXFP8 and NVFP4 packed for ``ql``.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, ql: cuda.qlinear.Linear, c: *const vcfg.Config, at_home: weights.Home, room: ?Room) !Tower {
        var ck = try core.Checkpoint.openModelPrefixes(gpa, io, dir, &tower_names.prefixes);
        defer core.checkpoint.cache.close(&ck);
        var tally: tower_names.Tally = .{};
        for (ck.files.items) |f| for (f.names.keys()) |name| tally.add(name);
        const pre = try tally.tower();
        var recipes = try formats.readRecipes(gpa, io, dir);
        defer if (recipes) |*r| r.deinit();
        var plans: std.ArrayList(Plan) = .empty;
        defer plans.deinit(gpa);
        var total: u64 = 0;
        for (ck.files.items) |f| for (f.names.keys()) |name| if (std.mem.startsWith(u8, name, pre)) {
            if (quantOf(&recipes, name)) |q| {
                if (!std.mem.endsWith(u8, name, ".weight")) continue; // its scales are packed with its weight
                const p = try plan(&ck, q);
                try fits(ql, p);
                try plans.append(gpa, p);
                total += std.mem.alignForward(u64, p.codes, 256) + std.mem.alignForward(u64, p.scales, 256);
            } else total += std.mem.alignForward(u64, (try ck.get(name)).bytes.len, 256);
        };
        if (at_home != .device and plans.items.len > 0) return error.VisionHostNeedsBf16;
        var t: Tower = .{ .gpa = gpa, .d = d, .out = c.out, .limit = c.limit, .lt = try cuda.cublaslt.Library.open(), .mem = try weights.Weights.alloc(d, total, at_home), .ql = ql, .inv_freq = try cuda.DeviceBuffer.alloc(d, 16 * 4), .linears = .init(gpa), .ws = try cuda.DeviceBuffer.alloc(d, WS) };
        errdefer t.deinit();
        t.bytes = t.mem.deviceBytes();
        if (try attn.wanted()) {
            t.full = try cuda.vit.Attention.load(d);
            std.log.info("glm: the image tower's attention as vit's full attention (TF_GLM_VISION_FUSED)", .{});
        }
        var at: u64 = 0;
        var names = std.StringHashMap(u64).init(gpa);
        defer names.deinit();
        var entries: std.ArrayList(staging.Entry) = .empty; // the host-resident tensors a pass stages
        defer entries.deinit(gpa);
        var quant = std.StringHashMap(cuda.qlinear.Weight).init(gpa);
        defer quant.deinit();
        for (plans.items) |p| try quant.put(p.module[pre.len..], try t.pack(&ck, p, &at));
        for (ck.files.items) |f| for (f.names.keys()) |name| if (std.mem.startsWith(u8, name, pre) and quantOf(&recipes, name) == null) {
            const ten = try ck.get(name);
            if (ten.dtype != .bf16) return error.UnsupportedVisionDType;
            var bytes = ten.bytes;
            var perm: []u16 = &.{};
            defer gpa.free(perm);
            const turn = try tower_names.arrangement(name[pre.len..], ten.shape[0..ten.rank], c.out);
            if (at_home == .file) {
                try entries.append(gpa, .{ .name = name[pre.len..], .len = bytes.len, .file = .{ .at = try ck.locate(name), .turn = turn } });
                continue;
            }
            if (turn) |ab| { // a conv kernel as the tower reads it
                const src = std.mem.bytesAsSlice(u16, @as([]align(1) const u8, bytes));
                perm = try gpa.alloc(u16, src.len);
                tower_names.transposeRows(perm, src, ab[0], ab[1]);
                bytes = std.mem.sliceAsBytes(perm);
            }
            const ptr = t.mem.ptr() + at;
            try cuda.copy_source.synchronousCopy(d, ptr, bytes, std.heap.page_allocator);
            try names.put(name[pre.len..], ptr); // by the name after the prefix
            if (t.mem == .host) try entries.append(gpa, .{ .name = name[pre.len..], .at = ptr, .len = bytes.len });
            at += std.mem.alignForward(u64, bytes.len, 256);
        };
        if (at_home != .device) { // a pass reads them from the slot the stage copies each unit into
            t.staged = try staging.Stage.init(gpa, d, entries.items, &names, DEPTH, room);
            t.bytes = if (t.staged.?.own) |b| b.len else 0;
        }
        const get = weights.tensor;
        const lin = weights.linear;
        t.patch_w = try get(&names, "patch_embed.proj.weight", .{});
        t.patch_b = try get(&names, "patch_embed.proj.bias", .{});
        t.post = try get(&names, "post_layernorm.weight", .{});
        t.down_w = try get(&names, "downsample.weight", .{});
        t.down_b = try get(&names, "downsample.bias", .{});
        t.m_proj = try lin(&names, &quant, "merger.proj", .{});
        t.m_ln_w = try get(&names, "merger.post_projection_norm.weight", .{});
        t.m_ln_b = try get(&names, "merger.post_projection_norm.bias", .{});
        t.m_gate = try lin(&names, &quant, "merger.gate_proj", .{});
        t.m_up = try lin(&names, &quant, "merger.up_proj", .{});
        t.m_down = try lin(&names, &quant, "merger.down_proj", .{});
        for (&t.blocks, 0..) |*bl, i| {
            bl.* = .{
                .n1 = try get(&names, "blocks.{d}.norm1.weight", .{i}),
                .n2 = try get(&names, "blocks.{d}.norm2.weight", .{i}),
                .qkv_w = try lin(&names, &quant, "blocks.{d}.attn.qkv", .{i}),
                .qkv_b = try get(&names, "blocks.{d}.attn.qkv.bias", .{i}),
                .qn = try get(&names, "blocks.{d}.attn.q_norm.weight", .{i}),
                .kn = try get(&names, "blocks.{d}.attn.k_norm.weight", .{i}),
                .proj_w = try lin(&names, &quant, "blocks.{d}.attn.proj", .{i}),
                .proj_b = try get(&names, "blocks.{d}.attn.proj.bias", .{i}),
                .g_w = try lin(&names, &quant, "blocks.{d}.mlp.gate_proj", .{i}),
                .g_b = try get(&names, "blocks.{d}.mlp.gate_proj.bias", .{i}),
                .u_w = try lin(&names, &quant, "blocks.{d}.mlp.up_proj", .{i}),
                .u_b = try get(&names, "blocks.{d}.mlp.up_proj.bias", .{i}),
                .d_w = try lin(&names, &quant, "blocks.{d}.mlp.down_proj", .{i}),
                .d_b = try get(&names, "blocks.{d}.mlp.down_proj.bias", .{i}),
            };
        }
        // the rotary's frequencies: 1 / 10000^(i / 16), i = 0, 2 .. 30 over 32 (head width / 2)
        var inv: [16]f32 = undefined;
        for (&inv, 0..) |*v, i| v.* = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / 32.0);
        try t.inv_freq.upload(0, std.mem.sliceAsBytes(&inv));
        return t;
    }

    pub fn deinit(t: *Tower) void {
        var it = t.linears.valueIterator();
        while (it.next()) |l| l.deinit();
        t.linears.deinit();
        if (t.staged) |*s| s.deinit();
        if (t.full) |*f| f.unload();
        t.mem.free();
        t.inv_freq.free();
        t.ws.free();
        t.lt.close();
    }

    /// TF_GLM_VISION_HOST: copy unit `u` of the pass into the slot before the work that reads it (on the device: none).
    fn bring(t: *const Tower, ru: *const Run, u: usize) !void {
        if (t.staged) |*s| try s.bring(ru.stream, u);
    }

    /// Stage `i`'s fp32 stream (N rows) into `dst` (checks only: it waits for the GPU).
    fn stage(t: *Tower, ru: *const Run, dst: []f32, i: usize, x32: u64, N: i64) !void {
        const n: usize = @intCast(N * H);
        if ((i + 1) * n > dst.len) return;
        try ru.stream.synchronize();
        try cuda.memory.download(t.d, x32, std.mem.sliceAsBytes(dst[i * n ..])[0 .. n * 4]);
    }

    /// D[m, n] = X[m, k] . W[n, k]^T (fp32 or bf16 out), a plan per shape kept for the next image.
    pub fn linear(t: *Tower, ru: *const Run, x: u64, w: u64, d: u64, m: i64, n: i64, kk: i64, f32_out: bool) !void {
        const key: LinKey = .{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(kk), .f32_out = f32_out };
        const gop = try t.linears.getOrPut(key);
        if (!gop.found_existing) {
            gop.value_ptr.* = cuda.cublaslt.Linear.init(&t.lt, key.m, key.n, key.k, if (f32_out) .f32 else .bf16, t.ws_len) catch |e| {
                _ = t.linears.remove(key);
                return e;
            };
        }
        try gop.value_ptr.run(x, w, d, t.ws.ptr, t.ws_len, ru.stream.handle);
    }

    /// D[m, n] = X[m, k] . W^T for a projection's weight: cuBLASLt for bf16, qlinear's prompt rows as stored otherwise.
    fn project(t: *Tower, ru: *const Run, x: u64, w: Lin, d: u64, m: i64, n: i64, kk: i64, f32_out: bool) !void {
        switch (w) {
            .bf16 => |p| return t.linear(ru, x, p, d, m, n, kk, f32_out),
            .q => |q| {
                if (q.outputs() != n or q.inputs() != kk) return error.BadVisionShape;
                const in: cuda.qlinear.Rows = .{ .x = x, .ldx = @intCast(kk) };
                const rows: usize = @intCast(m);
                return if (f32_out) t.ql.promptF32(ru.stream, q, in, d, rows) else t.ql.prompt(ru.stream, q, in, d, rows);
            },
        }
    }

    /// `p`'s weight packed into ``t.mem`` at ``at`` as qlinear reads it: MXFP8 codes and scales, or NVFP4's.
    fn pack(t: *Tower, ck: *core.Checkpoint, p: Plan, at: *u64) !cuda.qlinear.Weight {
        var nb: [160]u8 = undefined;
        const w = try ck.get(try std.fmt.bufPrint(&nb, "{s}.weight", .{p.module}));
        const s = try ck.get(try std.fmt.bufPrint(&nb, "{s}.weight_scale", .{p.module}));
        const scales = try t.gpa.alloc(u8, p.scales);
        defer t.gpa.free(scales);
        switch (p.format) {
            .mxfp8 => {
                const codes = try t.gpa.alloc(u8, p.codes);
                defer t.gpa.free(codes);
                cuda.mxfp8.packCodes(codes, w.bytes, p.n, p.k);
                cuda.mxfp8.packScales(scales, s.bytes, p.n, p.k);
                const c = try t.put(codes, at);
                return .{ .mxfp8 = cuda.mxfp8.weight(c, try t.put(scales, at), p.n, p.k) };
            },
            .nvfp4 => {
                const words = try t.gpa.alloc(u32, p.codes / 4);
                defer t.gpa.free(words);
                cuda.nvfp4.packWords(words, w.bytes, p.n, p.k);
                cuda.nvfp4.packScales(scales, s.bytes, p.n, p.k);
                const c = try t.put(std.mem.sliceAsBytes(words), at);
                return .{ .nvfp4 = cuda.nvfp4.weight(c, try t.put(scales, at), p.global, p.n, p.k) };
            },
            else => unreachable, // plan refused every other format
        }
    }

    /// `bytes` copied into ``t.mem`` at ``at``, which moves past them to the next 256-byte boundary.
    fn put(t: *Tower, bytes: []const u8, at: *u64) !u64 {
        const ptr = t.mem.ptr() + at.*;
        try cuda.copy_source.synchronousCopy(t.d, ptr, bytes, std.heap.page_allocator);
        at.* += std.mem.alignForward(u64, bytes.len, 256);
        return ptr;
    }

    pub fn grid1(n: i64) cuda.Dim3 {
        return .{ .x = @intCast(@min(std.math.divCeil(i64, n, 256) catch unreachable, 65535)) };
    }

    /// out = bf16(x . W^T + bias) (bias 0: none), in row chunks through ``acc``; with ``x32``, x32 += that instead.
    fn dense(t: *Tower, ru: *const Run, x: u64, w: Lin, bias: u64, out: u64, x32: u64, acc: u64, m: i64, n: i64, kk: i64) !void {
        var r: i64 = 0;
        const step = linearRows(n);
        while (r < m) : (r += step) {
            const rows = @min(step, m - r);
            try t.project(ru, x + @as(u64, @intCast(r * kk * 2)), w, acc, rows, n, kk, true);
            var a: cuda.Args = .{};
            a.add(acc);
            a.add(bias);
            a.add(if (out != 0) out + @as(u64, @intCast(r * n * 2)) else 0);
            a.add(if (x32 != 0) x32 + @as(u64, @intCast(r * n * 4)) else 0);
            a.add(@as(i64, rows * n));
            a.add(@as(i32, @intCast(n)));
            try launch(ru, ru.f.bias, grid1(rows * n), 256, &a);
        }
    }

    /// The limited SwiGLU of two linears (biases 0: none) over x [m, kk] -> out [m, n] bf16, in row chunks.
    fn swiglu(t: *Tower, ru: *const Run, x: u64, gw: Lin, gb: u64, uw: Lin, ub: u64, out: u64, acc: u64, acc2: u64, m: i64, n: i64, kk: i64) !void {
        var r: i64 = 0;
        const step = @divFloor(ROWS * MLP, n); // the fp32 products' rows within the scratch
        while (r < m) : (r += step) {
            const rows = @min(step, m - r);
            const xr = x + @as(u64, @intCast(r * kk * 2));
            try t.project(ru, xr, gw, acc, rows, n, kk, true);
            try t.project(ru, xr, uw, acc2, rows, n, kk, true);
            var a: cuda.Args = .{};
            a.add(acc);
            a.add(acc2);
            a.add(gb);
            a.add(ub);
            a.add(out + @as(u64, @intCast(r * n * 2)));
            a.add(@as(i64, rows * n));
            a.add(@as(i32, @intCast(n)));
            a.add(t.limit);
            try launch(ru, ru.f.swiglu, grid1(rows * n), 256, &a);
        }
    }

    fn rmsnorm(ru: *const Run, x32: u64, w: u64, y: u64, rows: i64, cols: i64) !void {
        var a: cuda.Args = .{};
        a.add(x32);
        a.add(w);
        a.add(y);
        a.add(@as(i32, @intCast(cols)));
        a.add(EPS);
        try launch(ru, ru.f.rmsnorm, .{ .x = @intCast(rows) }, 256, &a);
    }

    /// Rows of an `n`-wide linear whose fp32 product fits the scratch.
    fn linearRows(n: i64) i64 {
        return @divFloor(ROWS * MLP, @max(n, MLP));
    }

    /// The bf16 rows a pass holds twice (xn, att): its patches', then the merged ones, wider in all on GLM-5.4.
    fn rowBytes(patches: i64, out: i64) i64 {
        return @max(patches * H, @divFloor(patches, MERGE * MERGE) * out) * 2;
    }

    /// Scratch bytes ``encode`` takes for ``patches`` patches in segments of ``seg``.
    pub fn scratchBytes(patches: i64, seg: i64, out: i64) u64 {
        const N = patches;
        const q = @min(CHUNK, seg);
        return @intCast(N * PATCH * 4 + N * H * 4 + N * H * 2 * 3 + rowBytes(N, out) * 2 + N * MLP * 2 + 2 * ROWS * MLP * 4 + q * seg * 6 + q * HD * 4 + q * 4 + N * 8 + 16 * 1024);
    }

    /// Features of an image or video (``grid`` [t, h, w]): fp32 patches [t h w, 1176] -> ``out`` [t h w / 4, t.out].
    pub fn encode(t: *Tower, ru: *const Run, patches: []const f32, grid: [3]i64, out: u64) !void {
        const d = t.d;
        const gt = grid[0];
        const gh = grid[1];
        const gw = grid[2];
        if (gt < 1 or gh < MERGE or gw < MERGE or @mod(gh, MERGE) != 0 or @mod(gw, MERGE) != 0) return error.BadImageGrid;
        const seg = gh * gw;
        const N = gt * seg;
        if (@as(i64, @intCast(patches.len)) != N * PATCH) return error.BadImagePatches;
        // each patch's (row, col) in merge-block order, every frame group alike
        const pos = try t.gpa.alloc(i32, @intCast(N * 2));
        defer t.gpa.free(pos);
        var i: i64 = 0;
        while (i < N) : (i += 1) {
            const j = @mod(i, seg);
            const in_col = @mod(j, MERGE);
            const in_row = @mod(@divTrunc(j, MERGE), MERGE);
            const block_col = @mod(@divTrunc(j, MERGE * MERGE), @divTrunc(gw, MERGE));
            const block_row = @divTrunc(j, MERGE * MERGE * @divTrunc(gw, MERGE));
            pos[@intCast(i * 2)] = @intCast(block_row * MERGE + in_row);
            pos[@intCast(i * 2 + 1)] = @intCast(block_col * MERGE + in_col);
        }
        const need = scratchBytes(N, seg, t.out);
        const lent: ?u64 = if (t.staged) |*s| s.lend(need) else null;
        var scratch: ?cuda.DeviceBuffer = if (lent == null) try cuda.DeviceBuffer.alloc(d, need) else null;
        defer if (scratch) |*b| b.free();
        errdefer cuda.completion.drainContext(d, "an image's pass stopped with its work on the GPU"); // before its memory goes back
        if (t.staged) |*s| if (s.rest != null) try d.synchronize(); // lent room: a prompt step's side streams too
        var at: u64 = lent orelse scratch.?.ptr;
        const take = struct {
            fn f(p: *u64, n: i64) u64 {
                const r = p.*;
                p.* += std.mem.alignForward(u64, @intCast(n), 256);
                return r;
            }
        }.f;
        const q_rows = @min(CHUNK, seg);
        const p32 = take(&at, N * PATCH * 4);
        const x32 = take(&at, N * H * 4);
        const xn = take(&at, rowBytes(N, t.out));
        const qh = take(&at, N * H * 2);
        const kh = take(&at, N * H * 2);
        const vt = take(&at, N * H * 2);
        const att = take(&at, rowBytes(N, t.out));
        const big = take(&at, N * MLP * 2);
        const acc = take(&at, ROWS * MLP * 4);
        const acc2 = take(&at, ROWS * MLP * 4);
        const sc = take(&at, q_rows * seg * 4);
        const pr = take(&at, q_rows * seg * 2);
        const oh = take(&at, q_rows * HD * 4);
        const sums = take(&at, q_rows * 4);
        const dpos = take(&at, N * 8);
        try cuda.copy_source.enqueue(d, dpos, std.mem.sliceAsBytes(pos), ru.stream);
        try cuda.copy_source.enqueue(d, p32, std.mem.sliceAsBytes(patches), ru.stream);
        try t.bring(ru, 0);
        { // the patch embedding: the patches as bf16, then the conv as a linear (with its bias) into the fp32 stream
            var a: cuda.Args = .{};
            a.add(p32);
            a.add(big);
            a.add(@as(i64, N * PATCH));
            try launch(ru, ru.f.to_bf16, grid1(N * PATCH), 256, &a);
            var r: i64 = 0;
            while (r < N) : (r += ROWS) {
                const rows = @min(ROWS, N - r);
                try t.linear(ru, big + @as(u64, @intCast(r * PATCH * 2)), t.patch_w, acc, rows, H, PATCH, true);
                var b: cuda.Args = .{};
                b.add(acc);
                b.add(t.patch_b);
                b.add(x32 + @as(u64, @intCast(r * H * 4)));
                b.add(@as(i64, rows * H));
                b.add(@as(i32, @intCast(H)));
                try launch(ru, ru.f.embed32, grid1(rows * H), 256, &b);
            }
        }
        if (t.stages) |dst| try t.stage(ru, dst, 0, x32, N);
        const ab: attn.Buffers = .{ .qkv = big, .qh = qh, .kh = kh, .vt = vt, .att = att, .sc = sc, .pr = pr, .oh = oh, .sums = sums };
        for (t.blocks, 1..) |bl, bi| {
            defer if (t.stages) |dst| t.stage(ru, dst, bi, x32, N) catch {};
            try t.bring(ru, bi);
            try rmsnorm(ru, x32, bl.n1, xn, N, H);
            try t.dense(ru, xn, bl.qkv_w, bl.qkv_b, big, 0, acc, N, 3 * H, H);
            try attn.heads(t, ru, ab, bl.qn, bl.kn, dpos, N, seg);
            try attn.run(t, ru, ab, gt, seg);
            try t.dense(ru, att, bl.proj_w, bl.proj_b, 0, x32, acc, N, H, H);
            try rmsnorm(ru, x32, bl.n2, xn, N, H);
            try t.swiglu(ru, xn, bl.g_w, bl.g_b, bl.u_w, bl.u_b, big, acc, acc2, N, MLP, H);
            try t.dense(ru, big, bl.d_w, bl.d_b, 0, x32, acc, N, H, MLP);
        }
        // the post-norm, then each merge block's four patches (adjacent rows) through the 2 x 2 conv as one linear
        try t.bring(ru, DEPTH + 1);
        try rmsnorm(ru, x32, t.post, xn, N, H);
        const M = @divExact(N, MERGE * MERGE);
        const OUT = t.out;
        try t.dense(ru, xn, .{ .bf16 = t.down_w }, t.down_b, att, 0, acc, M, OUT, 4 * H);
        // the merger: projection, LayerNorm + GELU, the limited SwiGLU to 10240 and back
        try t.bring(ru, DEPTH + 2);
        var r: i64 = 0;
        const wide = linearRows(OUT);
        while (r < M) : (r += wide) {
            const rows = @min(wide, M - r);
            try t.project(ru, att + @as(u64, @intCast(r * OUT * 2)), t.m_proj, acc, rows, OUT, OUT, true);
            var a: cuda.Args = .{};
            a.add(acc);
            a.add(t.m_ln_w);
            a.add(t.m_ln_b);
            a.add(xn + @as(u64, @intCast(r * OUT * 2)));
            a.add(@as(i32, @intCast(OUT)));
            a.add(EPS);
            try launch(ru, ru.f.ln_gelu, .{ .x = @intCast(rows) }, 256, &a);
        }
        r = 0;
        try t.bring(ru, DEPTH + 3);
        const step = @divFloor(ROWS * MLP, PROJ);
        while (r < M) : (r += step) {
            const rows = @min(step, M - r);
            try t.swiglu(ru, xn + @as(u64, @intCast(r * OUT * 2)), t.m_gate, 0, t.m_up, 0, big, acc, acc2, rows, PROJ, OUT);
            try t.project(ru, big, t.m_down, out + @as(u64, @intCast(r * OUT * 2)), rows, OUT, PROJ, false);
        }
        try ru.stream.synchronize(); // the scratch is freed, or a prompt step's again, on return
    }
};

test "a projection its recipe quantizes is packed with its scales; biases, norms and bf16 ones read as stored" {
    var r: ?core.modelopt.Recipes = .{ .arena = .init(std.testing.allocator) };
    defer r.?.deinit();
    try r.?.modules.put(r.?.arena.allocator(), "model.visual.blocks.0.attn.qkv", .mxfp8);
    try r.?.modules.put(r.?.arena.allocator(), "model.visual.merger.down_proj", .w4a16_nvfp4);
    const q = quantOf(&r, "model.visual.blocks.0.attn.qkv.weight_scale").?;
    try std.testing.expectEqualStrings("model.visual.blocks.0.attn.qkv", q.module);
    try std.testing.expectEqual(core.modelopt.Recipe.mxfp8, q.recipe);
    try std.testing.expectEqual(core.modelopt.Recipe.w4a16_nvfp4, quantOf(&r, "model.visual.merger.down_proj.weight_scale_2").?.recipe);
    try std.testing.expect(quantOf(&r, "model.visual.blocks.0.attn.qkv.bias") == null);
    try std.testing.expect(quantOf(&r, "model.visual.blocks.0.norm1.weight") == null);
    try std.testing.expect(quantOf(&r, "model.visual.patch_embed.proj.weight") == null);
    const none: ?core.modelopt.Recipes = null;
    try std.testing.expect(quantOf(&none, "model.visual.blocks.0.attn.qkv.weight") == null);
}

test "vision quantized projections reject either mismatched axis before a launch" {
    const Fake = struct {
        fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const f: cuda.Function = .{ .d = &d, .handle = null };
    var lane: cuda.qmmf.Lane = .{ .mod = undefined, .fns = undefined, .f32_fns = undefined, .reduce = undefined, .half = undefined, .clusters = true };
    for (&lane.f32_fns) |*set| for (set) |*function| {
        function.* = f;
    };
    var tower: Tower = undefined;
    tower.ql = .{ .lane = &lane };
    const run: Run = .{ .stream = .{ .d = &d, .handle = null }, .f = undefined };
    const w: Lin = .{ .q = .{ .mxfp8 = cuda.mxfp8.weight(0, 0, 64, 128) } };
    try std.testing.expectError(error.BadVisionShape, tower.project(&run, 0, w, 0, 1, 64, 64, true));
    try std.testing.expectError(error.BadVisionShape, tower.project(&run, 0, w, 0, 1, 128, 128, true));
}

test "vision MXFP8 refuses a lane requiring unowned slice partials before upload" {
    var lane: cuda.qmmf.Lane = .{ .mod = undefined, .fns = undefined, .f32_fns = undefined, .reduce = undefined, .half = undefined, .clusters = false };
    const p: Plan = .{ .module = "model.visual.blocks.0.attn.qkv", .format = .mxfp8, .n = 3072, .k = 1024, .codes = 0, .scales = 0 };
    try std.testing.expectError(error.SlicePartialsNotHeld, fits(.{ .lane = &lane }, p));
    lane.clusters = true;
    try fits(.{ .lane = &lane }, p);
    try std.testing.expectError(error.FormatNotLoaded, fits(.{}, p));
}

test "GLM vision scratch: GLM-5.3-Flash's sizes stand, and GLM-5.4's wider merged rows fit every buffer they pass" {
    const t = std.testing;
    try t.expectEqual(ROWS, Tower.linearRows(3 * H));
    try t.expectEqual(ROWS, Tower.linearRows(vcfg.out_hidden));
    try t.expect(Tower.linearRows(vcfg.loop_out_hidden) * vcfg.loop_out_hidden <= ROWS * MLP);
    for ([_]i64{ 4, 1024, 32000 }) |n| {
        try t.expectEqual(n * H * 2, Tower.rowBytes(n, vcfg.out_hidden));
        for ([_]i64{ vcfg.out_hidden, vcfg.loop_out_hidden }) |out| try t.expect(Tower.rowBytes(n, out) >= @divExact(n, 4) * out * 2);
    }
}
