//! Opt-in zero-sync GPU-resident MTP7 chain planner, Metal pipeline encoder, and host 0-ULP parity oracles.
const std = @import("std");
const host = @import("mtp_host.zig");
const coupled = @import("metal_coupled_verify.zig");

pub const env_name = "TF_QWEN4_MTP_GPU_CHAIN";
pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/mtp_gpu_chain.metal");
pub const route_name = "qwen4_mtp_chain_route";
pub const gu_swiglu_name = "qwen4_mtp_chain_gu_swiglu";
pub const down_combine_name = "qwen4_mtp_moe_down_combine";
pub const embed_indirect_name = "qwen4_mtp_embed_indirect";
pub const route_threads: u32 = 32;
pub const route_tg_memory: u32 = 0;
pub const gu_swiglu_threads: u32 = 256;
pub const gu_swiglu_tg_memory: u32 = 0;
pub const down_combine_threads: u32 = 256;
pub const down_combine_tg_memory: u32 = 0;
pub const embed_indirect_threads: u32 = 256;
pub const embed_indirect_tg_memory: u32 = 64;
pub const max_draft_steps: u32 = 7;
pub const max_top_k: u32 = 16;
/// HC residual fanout; the payloads are buffer-backed and the inline argument ABI is unchanged.
pub const max_streams: u32 = 64;
pub const verify_result_bytes: usize = @sizeOf(coupled.VerifyResult);
pub const verify_status_offset: usize = @offsetOf(coupled.VerifyResult, "status");
pub const verify_tokens_offset: usize = @offsetOf(coupled.VerifyResult, "committed_tokens");
pub const fault_expert_oob: u32 = 1 << 0;
pub const fault_nonfinite: u32 = 1 << 1;
pub const fault_token_oob: u32 = 1 << 2;
pub const fault_bad_shape: u32 = 1 << 3;

comptime {
    if (verify_result_bytes != 80) @compileError("VerifyResult ABI size must remain 80 bytes");
    if (verify_status_offset != 12) @compileError("VerifyResult.status ABI offset mismatch");
    if (verify_tokens_offset != 16) @compileError("VerifyResult.committed_tokens ABI offset mismatch");
    if (@sizeOf(ExpertDesc) != 24) @compileError("ExpertDesc ABI size mismatch");
    if (@sizeOf(DownCombineArgs) != 32) @compileError("DownCombineArgs ABI size mismatch");
    if (@sizeOf(EmbedIndirectArgs) != 32) @compileError("EmbedIndirectArgs ABI size mismatch");
    if (@offsetOf(EmbedIndirectArgs, "eps") != 24) @compileError("EmbedIndirectArgs.eps offset mismatch");
}

/// Whether this process opted into the zero-sync GPU MTP7 chain (default off; malformed text refused).
pub fn requested() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// Strict parser for TF_QWEN4_MTP_GPU_CHAIN used by unit tests without mutating process environment.
pub fn parseRequested(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, env_name, raw, false);
}

pub const ExpertDesc = extern struct { gate: u64, up: u64, down: u64 };
pub const DownCombineArgs = extern struct { hidden: u32, inter: u32, num_experts: u32, top_k: u32, streams: u32, fold_residual: u32, use_injection: u32, round_mid: u32 };
pub const EmbedIndirectArgs = extern struct { step: u32, vocab: u32, hidden: u32, wide: u32, norm_hidden: u32, write_concat: u32, eps: f32, pad0: u32 = 0 };

pub const ChainConfig = struct {
    depth: u32,
    hidden: u32,
    inter: u32,
    wide: u32,
    streams: u32,
    vocab: u32,
    num_experts: u32,
    top_k: u32,
    eps: f32 = 1e-6,
    fold_residual: bool = true,
    use_injection: bool = true,
    round_mid: bool = false,
    norm_hidden: bool = true,
    write_concat: bool = true,
};

pub const ScratchLayout = struct {
    picks_off: usize,
    weights_off: usize,
    acts_off: usize,
    out_embed_off: usize,
    out_concat_off: usize,
    verify_result_off: usize,
    status_off: usize,
    draft_tokens_off: usize,
    total_bytes: usize,
};

fn bump16(cur: *usize, bytes: usize) !usize {
    const off = cur.*;
    cur.* = std.mem.alignForward(usize, try std.math.add(usize, off, bytes), 16);
    return off;
}

pub const ChainPlan = struct {
    cfg: ChainConfig,
    gu_grid_x: u32,
    down_grid_x: u32,
    embed_grid_x: u32 = 1,
    final_readback_bytes: usize = verify_result_bytes,
    scratch: ScratchLayout,

    pub fn init(cfg: ChainConfig) !ChainPlan {
        if (cfg.depth == 0 or cfg.depth > max_draft_steps) return error.MtpInvalidDepth;
        if (cfg.hidden == 0 or cfg.inter == 0 or cfg.vocab == 0 or cfg.vocab == std.math.maxInt(u32)) return error.MtpInvalidShape;
        if (cfg.num_experts == 0 or cfg.top_k == 0 or cfg.top_k > max_top_k or cfg.top_k > cfg.num_experts) return error.MtpInvalidShape;
        if (cfg.streams == 0 or cfg.streams > max_streams) return error.MtpInvalidShape;
        if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.MtpInvalidShape;
        const expected_wide = try std.math.mul(u32, cfg.streams, cfg.hidden);
        if ((cfg.fold_residual or cfg.write_concat) and cfg.wide != expected_wide) return error.MtpInvalidShape;
        const h: usize = cfg.hidden;
        const inter: usize = cfg.inter;
        const wide: usize = cfg.wide;
        const tk: usize = cfg.top_k;
        _ = try std.math.mul(usize, cfg.vocab, try std.math.mul(usize, h, 2));
        _ = try std.math.mul(usize, cfg.num_experts, try std.math.mul(usize, h, inter));
        var cur: usize = 0;
        const picks_off = try bump16(&cur, try std.math.mul(usize, tk, 4));
        const weights_off = try bump16(&cur, try std.math.mul(usize, tk, 4));
        const acts_off = try bump16(&cur, try std.math.mul(usize, try std.math.mul(usize, tk, inter), 2));
        const out_embed_off = try bump16(&cur, try std.math.mul(usize, h, 2));
        const out_concat_off = try bump16(&cur, try std.math.mul(usize, try std.math.add(usize, h, wide), 2));
        const verify_result_off = try bump16(&cur, verify_result_bytes);
        return .{
            .cfg = cfg,
            .gu_grid_x = (try std.math.add(u32, cfg.inter, 7)) / 8,
            .down_grid_x = (try std.math.add(u32, cfg.hidden, 7)) / 8,
            .scratch = .{
                .picks_off = picks_off,
                .weights_off = weights_off,
                .acts_off = acts_off,
                .out_embed_off = out_embed_off,
                .out_concat_off = out_concat_off,
                .verify_result_off = verify_result_off,
                .status_off = verify_result_off + verify_status_offset,
                .draft_tokens_off = verify_result_off + verify_tokens_offset,
                .total_bytes = cur,
            },
        };
    }

    pub fn downArgs(p: ChainPlan) DownCombineArgs {
        return .{ .hidden = p.cfg.hidden, .inter = p.cfg.inter, .num_experts = p.cfg.num_experts, .top_k = p.cfg.top_k, .streams = p.cfg.streams, .fold_residual = @intFromBool(p.cfg.fold_residual), .use_injection = @intFromBool(p.cfg.use_injection), .round_mid = @intFromBool(p.cfg.round_mid) };
    }

    pub fn embedArgs(p: ChainPlan, step: u32) !EmbedIndirectArgs {
        if (step >= p.cfg.depth) return error.MtpStepOutOfBounds;
        return .{ .step = step, .vocab = p.cfg.vocab, .hidden = p.cfg.hidden, .wide = p.cfg.wide, .norm_hidden = @intFromBool(p.cfg.norm_hidden), .write_concat = @intFromBool(p.cfg.write_concat), .eps = p.cfg.eps };
    }
};

/// Decode GPU fail-closed status mask into explicit errors so faults never pass silently.
pub fn validateStatus(status: u32) !void {
    if (status == 0) return;
    if ((status & fault_bad_shape) != 0) return error.MtpInvalidShape;
    if ((status & fault_token_oob) != 0) return error.MtpTokenOutOfBounds;
    if ((status & fault_expert_oob) != 0) return error.MtpExpertIndexOutOfBounds;
    if ((status & fault_nonfinite) != 0) return error.MtpNonFiniteValue;
    return error.MtpUnknownFault;
}

pub fn Pipes(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Buf = struct { buffer: M.Buffer, offset: usize = 0 };
        pub const RouteBuffers = struct { logits: Buf, picks: Buf, weights: Buf, status: Buf };
        pub const GuBuffers = struct { x: Buf, experts: Buf, picks: Buf, acts: Buf, status: Buf };
        pub const DownBuffers = struct { acts: Buf, experts: Buf, picks: Buf, weights: Buf, shared: Buf, shared_gate: Buf, residual: Buf, injection: Buf, out: Buf, status: Buf };
        pub const EmbedBuffers = struct { draft_tokens: Buf, embed_table: Buf, embed_norm_w: Buf, prev_hidden: Buf, hidden_norm_w: Buf, out_embed: Buf, out_concat: Buf, status: Buf };

        route_pipe: M.Pipeline = undefined,
        gu_swiglu: M.Pipeline = undefined,
        down_combine: M.Pipeline = undefined,
        embed_indirect: M.Pipeline = undefined,
        has_route: bool = false,
        has_gu: bool = false,
        has_down: bool = false,
        has_embed: bool = false,

        pub fn load(device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{};
            errdefer out.deinit();
            out.route_pipe = try M.Pipeline.init(device, lib, route_name, false);
            out.has_route = true;
            if (out.route_pipe.simdWidth() != 32 or out.route_pipe.maxThreads() < route_threads) return error.MtpKernelThreads;
            out.gu_swiglu = try M.Pipeline.init(device, lib, gu_swiglu_name, false);
            out.has_gu = true;
            if (out.gu_swiglu.simdWidth() != 32 or out.gu_swiglu.maxThreads() < gu_swiglu_threads) return error.MtpKernelThreads;
            out.down_combine = try M.Pipeline.init(device, lib, down_combine_name, false);
            out.has_down = true;
            if (out.down_combine.simdWidth() != 32 or out.down_combine.maxThreads() < down_combine_threads) return error.MtpKernelThreads;
            out.embed_indirect = try M.Pipeline.init(device, lib, embed_indirect_name, false);
            out.has_embed = true;
            if (out.embed_indirect.simdWidth() != 32 or out.embed_indirect.maxThreads() < embed_indirect_threads) return error.MtpKernelThreads;
            return out;
        }

        pub fn deinit(self: *Self) void {
            if (self.has_embed) self.embed_indirect.deinit();
            if (self.has_down) self.down_combine.deinit();
            if (self.has_gu) self.gu_swiglu.deinit();
            if (self.has_route) self.route_pipe.deinit();
            self.* = .{};
        }

        pub fn encodeRoute(self: *const Self, enc: M.ComputeEncoder, plan: ChainPlan, b: RouteBuffers) !void {
            if ((b.picks.offset & 3) != 0 or (b.weights.offset & 3) != 0 or (b.status.offset & 3) != 0) return error.MtpBufferAlignment;
            const args = plan.downArgs();
            enc.setPipeline(self.route_pipe);
            const slots = [_]Buf{ b.logits, b.picks, b.weights, b.status };
            for (slots, 0..) |buf, idx| enc.setBuffer(buf.buffer, buf.offset, idx);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(route_threads, 1, 1));
            enc.barrier();
        }

        pub fn encodeGateUpSwiglu(self: *const Self, enc: M.ComputeEncoder, plan: ChainPlan, b: GuBuffers) !void {
            if ((b.picks.offset & 3) != 0 or (b.status.offset & 3) != 0) return error.MtpBufferAlignment;
            const args = plan.downArgs();
            enc.setPipeline(self.gu_swiglu);
            const slots = [_]Buf{ b.x, b.experts, b.picks, b.acts, b.status };
            for (slots, 0..) |buf, idx| enc.setBuffer(buf.buffer, buf.offset, idx);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(M.Size.of(plan.gu_grid_x, plan.cfg.top_k, 1), M.Size.of(gu_swiglu_threads, 1, 1));
            enc.barrier();
        }

        pub fn encodeDownCombine(self: *const Self, enc: M.ComputeEncoder, plan: ChainPlan, b: DownBuffers) !void {
            if ((b.acts.offset & 3) != 0 or (b.picks.offset & 3) != 0 or (b.weights.offset & 3) != 0 or (b.status.offset & 3) != 0) return error.MtpBufferAlignment;
            const args = plan.downArgs();
            enc.setPipeline(self.down_combine);
            const slots = [_]Buf{ b.acts, b.experts, b.picks, b.weights, b.shared, b.shared_gate, b.residual, b.injection, b.out, b.status };
            for (slots, 0..) |buf, idx| enc.setBuffer(buf.buffer, buf.offset, idx);
            enc.setBytes(std.mem.asBytes(&args), 10);
            enc.dispatchGroups(M.Size.of(plan.down_grid_x, 1, 1), M.Size.of(down_combine_threads, 1, 1));
            enc.barrier();
        }

        pub fn encodeEmbedIndirect(self: *const Self, enc: M.ComputeEncoder, plan: ChainPlan, step: u32, b: EmbedBuffers) !void {
            if ((b.draft_tokens.offset & 3) != 0 or (b.embed_norm_w.offset & 3) != 0 or (b.hidden_norm_w.offset & 3) != 0 or (b.status.offset & 3) != 0) return error.MtpBufferAlignment;
            const args = try plan.embedArgs(step);
            enc.setPipeline(self.embed_indirect);
            const slots = [_]Buf{ b.draft_tokens, b.embed_table, b.embed_norm_w, b.prev_hidden, b.hidden_norm_w, b.out_embed, b.out_concat, b.status };
            for (slots, 0..) |buf, idx| enc.setBuffer(buf.buffer, buf.offset, idx);
            enc.setBytes(std.mem.asBytes(&args), 8);
            enc.dispatchGroups(M.Size.of(plan.embed_grid_x, 1, 1), M.Size.of(embed_indirect_threads, 1, 1));
            enc.barrier();
        }
    };
}

pub const DownInputs = struct { acts: []const u16, expert_downs: []const []const u16, picks: []const i32, weights: []const f32, shared: []const u16, shared_gate: u16, residual: []u16, injection: []const u16, out: []u16 };
pub const EmbedInputs = struct { draft_tokens: []const u32, embed_table: []const u16, embed_norm_w: []const f32, prev_hidden: []const u16, hidden_norm_w: []const f32, out_embed: []u16, out_concat: []u16 };

fn sumXorDown32(lanes: [32]f32) f32 {
    var cur = lanes;
    var off: usize = 16;
    while (off > 0) : (off >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = cur[l] + cur[l ^ off];
        cur = next;
    }
    return cur[0];
}

/// Exact host mirror of q4_mtp_wo_dot64 matching weight_only.metal grouped-64 BF16 FMA dot.
pub fn woDot64(x: []const u16, w: []const u16, nf_out: *bool) f32 {
    var total: f32 = 0.0;
    var first: usize = 0;
    while (first < x.len) : (first += 64) {
        const end = @min(first + 64, x.len);
        var lanes: [32]f32 = @splat(0.0);
        for (0..32) |lane| {
            var partial: f32 = 0.0;
            var i = first + lane;
            while (i < end) : (i += 32) {
                const xv = host.float(x[i]);
                const wv = host.float(w[i]);
                if (!std.math.isFinite(xv) or !std.math.isFinite(wv)) nf_out.* = true;
                partial = @mulAdd(f32, xv, wv, partial);
            }
            lanes[lane] = partial;
        }
        const gsum = sumXorDown32(lanes);
        if (!std.math.isFinite(gsum)) nf_out.* = true;
        total = total + gsum;
    }
    if (!std.math.isFinite(total)) nf_out.* = true;
    return total;
}

fn foldVal(hv: f32, br: f32, inj: f32, round_mid: u32) f32 {
    return if (round_mid != 0) (hv + host.float(host.bf16(br * inj))) else @mulAdd(f32, br, inj, hv);
}

/// Exact host mirror of qwen4_mtp_chain_route (0-ULP faithful to mtp_gpu_chain.metal and mtp_host.route).
pub fn simRoute(args: DownCombineArgs, logits: []const u16, picks: []i32, weights: []f32, status: *u32) void {
    const tk: usize = args.top_k;
    if (tk == 0 or tk > max_top_k or args.num_experts < tk) {
        status.* |= fault_bad_shape;
        return;
    }
    for (logits[0..args.num_experts]) |v| if (!std.math.isFinite(host.float(v))) {
        status.* |= fault_nonfinite;
        @memset(picks[0..tk], -1);
        @memset(weights[0..tk], 0.0);
        return;
    };
    var out_vals: [max_top_k]f32 = @splat(0.0);
    for (0..tk) |k| {
        var best_v: f32 = -std.math.inf(f32);
        var best_id: i32 = -1;
        for (0..args.num_experts) |idx| {
            var taken = false;
            for (0..k) |prev| if (picks[prev] == @as(i32, @intCast(idx))) {
                taken = true;
                break;
            };
            if (taken) continue;
            const v = host.float(logits[idx]);
            if (best_id < 0 or v > best_v or (v == best_v and @as(i32, @intCast(idx)) < best_id)) {
                best_v = v;
                best_id = @intCast(idx);
            }
        }
        picks[k] = best_id;
        out_vals[k] = best_v;
    }
    const hi = out_vals[0];
    var sum: f32 = 0.0;
    for (0..tk) |k| {
        out_vals[k] = @exp(out_vals[k] - hi);
        sum = sum + out_vals[k];
    }
    if (!std.math.isFinite(sum) or sum <= 0.0) {
        status.* |= fault_nonfinite;
        @memset(picks[0..tk], -1);
        @memset(weights[0..tk], 0.0);
        return;
    }
    for (0..tk) |k| weights[k] = out_vals[k] / sum;
}

/// Exact host mirror of qwen4_mtp_moe_down_combine (0-ULP faithful to mtp_gpu_chain.metal).
pub fn simDownCombine(args: DownCombineArgs, io: DownInputs, status: *u32) void {
    const h: usize = args.hidden;
    const inter: usize = args.inter;
    const tk: usize = args.top_k;
    if (tk == 0 or tk > max_top_k or args.num_experts == 0 or inter == 0 or (args.fold_residual != 0 and args.streams == 0)) {
        status.* |= fault_bad_shape;
        @memset(io.out[0..h], 0);
        return;
    }
    const sg_raw = host.float(io.shared_gate);
    for (0..h) |j| {
        const sh_raw = host.float(io.shared[j]);
        if (!std.math.isFinite(sg_raw) or !std.math.isFinite(sh_raw)) {
            status.* |= fault_nonfinite;
            io.out[j] = 0;
            continue;
        }
        var total: f32 = (1.0 / (1.0 + @exp(-sg_raw))) * sh_raw;
        var failed = false;
        for (0..tk) |s| {
            const e = io.picks[s];
            const w = io.weights[s];
            if (e < 0 or @as(usize, @intCast(e)) >= args.num_experts) {
                status.* |= fault_expert_oob;
                io.out[j] = 0;
                failed = true;
                break;
            }
            var nf = !std.math.isFinite(w);
            const sum_v = if (nf) 0.0 else woDot64(io.acts[s * inter ..][0..inter], io.expert_downs[@intCast(e)][j * inter ..][0..inter], &nf);
            if (nf or !std.math.isFinite(sum_v)) {
                status.* |= fault_nonfinite;
                io.out[j] = 0;
                failed = true;
                break;
            }
            total = total + w * host.float(host.bf16(sum_v));
        }
        if (failed) continue;
        if (!std.math.isFinite(total)) {
            status.* |= fault_nonfinite;
            io.out[j] = 0;
            continue;
        }
        const branch_bf = host.bf16(total);
        io.out[j] = branch_bf;
        if (args.fold_residual != 0) for (0..args.streams) |st| {
            const idx = st * h + j;
            const hv = host.float(io.residual[idx]);
            const inj: f32 = if (args.use_injection != 0) host.float(io.injection[st]) else 1.0;
            const folded = foldVal(hv, host.float(branch_bf), inj, args.round_mid);
            if (!std.math.isFinite(hv) or !std.math.isFinite(inj) or !std.math.isFinite(folded)) {
                status.* |= fault_nonfinite;
                io.residual[idx] = 0;
            } else io.residual[idx] = host.bf16(folded);
        };
    }
}

/// Independent unfused reference: separate weight_only.metal BF16 projections -> mtp_host.combine -> HC writeback.
pub fn refUnfusedDownCombine(a: std.mem.Allocator, args: DownCombineArgs, io: DownInputs) !void {
    const h: usize = args.hidden;
    const inter: usize = args.inter;
    const tk: usize = args.top_k;
    if (tk == 0 or tk > max_top_k or args.num_experts == 0 or inter == 0 or (args.fold_residual != 0 and args.streams == 0)) return error.MtpInvalidShape;
    if (!std.math.isFinite(host.float(io.shared_gate))) return error.MtpNonFiniteValue;
    for (io.shared[0..h]) |v| if (!std.math.isFinite(host.float(v))) return error.MtpNonFiniteValue;
    const exp_buf = try a.alloc(u16, try std.math.mul(usize, tk, h));
    defer a.free(exp_buf);
    const views = try a.alloc([]const u16, tk);
    defer a.free(views);
    for (0..tk) |s| {
        const e = io.picks[s];
        if (e < 0 or @as(usize, @intCast(e)) >= args.num_experts) return error.MtpExpertIndexOutOfBounds;
        if (!std.math.isFinite(io.weights[s])) return error.MtpNonFiniteValue;
        const row = exp_buf[s * h ..][0..h];
        for (0..h) |j| {
            var nf = false;
            const v = woDot64(io.acts[s * inter ..][0..inter], io.expert_downs[@intCast(e)][j * inter ..][0..inter], &nf);
            if (nf or !std.math.isFinite(v)) return error.MtpNonFiniteValue;
            row[j] = host.bf16(v);
        }
        views[s] = row;
    }
    host.combine(views, io.weights[0..tk], io.shared[0..h], io.shared_gate, io.out[0..h]);
    for (io.out[0..h]) |v| if (!std.math.isFinite(host.float(v))) return error.MtpNonFiniteValue;
    if (args.fold_residual != 0) for (0..args.streams) |st| {
        const inj: f32 = if (args.use_injection != 0) host.float(io.injection[st]) else 1.0;
        if (!std.math.isFinite(inj)) return error.MtpNonFiniteValue;
        for (0..h) |j| {
            const idx = st * h + j;
            const hv = host.float(io.residual[idx]);
            const folded = foldVal(hv, host.float(io.out[j]), inj, args.round_mid);
            if (!std.math.isFinite(hv) or !std.math.isFinite(folded)) return error.MtpNonFiniteValue;
            io.residual[idx] = host.bf16(folded);
        }
    };
}

fn rmsNormSerialKernel(src: []const u16, w: []const f32, eps: f32, dst: []u16, status: *u32) bool {
    var any_nf = false;
    var serial_ss: f32 = 0.0;
    for (src) |sv| {
        const v = host.float(sv);
        if (!std.math.isFinite(v)) any_nf = true;
        serial_ss = serial_ss + (v * v);
    }
    const mean_sq = (serial_ss / @as(f32, @floatFromInt(src.len))) + eps;
    if (any_nf or !std.math.isFinite(mean_sq) or mean_sq <= 0.0) {
        status.* |= fault_nonfinite;
        @memset(dst, 0);
        return false;
    }
    const inv_rms: f32 = 1.0 / @sqrt(mean_sq);
    for (src, w, dst) |sv, wv, *dv| {
        const y = (host.float(sv) * inv_rms) * wv;
        if (!std.math.isFinite(wv) or !std.math.isFinite(y)) {
            status.* |= fault_nonfinite;
            dv.* = 0;
        } else dv.* = host.bf16(y);
    }
    return (status.* & fault_nonfinite) == 0;
}

/// Exact host mirror of qwen4_mtp_embed_indirect (0-ULP faithful to mtp_gpu_chain.metal and mtp_host.norm).
pub fn simEmbedIndirect(args: EmbedIndirectArgs, io: EmbedInputs, status: *u32) void {
    const h: usize = args.hidden;
    const wide: usize = args.wide;
    if (h == 0 or args.vocab == 0 or !std.math.isFinite(args.eps) or args.eps < 0.0) {
        status.* |= fault_bad_shape;
        return;
    }
    const tok = io.draft_tokens[args.step];
    if (tok >= args.vocab) {
        status.* |= fault_token_oob;
        @memset(io.out_embed[0..h], 0);
        if (args.write_concat != 0) @memset(io.out_concat[0 .. h + wide], 0);
        return;
    }
    const ok = rmsNormSerialKernel(io.embed_table[@as(usize, tok) * h ..][0..h], io.embed_norm_w[0..h], args.eps, io.out_embed[0..h], status);
    if (args.write_concat != 0) @memcpy(io.out_concat[0..h], io.out_embed[0..h]);
    if (!ok) {
        if (args.write_concat != 0) @memset(io.out_concat[h .. h + wide], 0);
        return;
    }
    if (args.write_concat == 0 or wide == 0) return;
    if (args.norm_hidden != 0) {
        _ = rmsNormSerialKernel(io.prev_hidden[0..wide], io.hidden_norm_w[0..wide], args.eps, io.out_concat[h .. h + wide], status);
    } else for (io.prev_hidden[0..wide], io.out_concat[h .. h + wide]) |hv, *dv| {
        if (!std.math.isFinite(host.float(hv))) {
            status.* |= fault_nonfinite;
            dv.* = 0;
        } else dv.* = hv;
    }
}

/// Independent unfused host reference calling the production mtp_host.norm directly.
pub fn refUnfusedEmbed(args: EmbedIndirectArgs, token: u32, io: EmbedInputs) !void {
    if (args.hidden == 0 or args.vocab == 0 or !std.math.isFinite(args.eps) or args.eps < 0.0) return error.MtpInvalidShape;
    if (token >= args.vocab) return error.MtpTokenOutOfBounds;
    const h: usize = args.hidden;
    const w: usize = args.wide;
    const row = io.embed_table[@as(usize, token) * h ..][0..h];
    for (row, io.embed_norm_w[0..h]) |sv, wv| if (!std.math.isFinite(host.float(sv)) or !std.math.isFinite(wv)) return error.MtpNonFiniteValue;
    host.norm(row, io.embed_norm_w[0..h], args.eps, io.out_embed[0..h]);
    for (io.out_embed[0..h]) |ov| if (!std.math.isFinite(host.float(ov))) return error.MtpNonFiniteValue;
    if (args.write_concat == 0) return;
    @memcpy(io.out_concat[0..h], io.out_embed[0..h]);
    if (w == 0) return;
    if (args.norm_hidden != 0) {
        for (io.prev_hidden[0..w], io.hidden_norm_w[0..w]) |hv, hw| if (!std.math.isFinite(host.float(hv)) or !std.math.isFinite(hw)) return error.MtpNonFiniteValue;
        host.norm(io.prev_hidden[0..w], io.hidden_norm_w[0..w], args.eps, io.out_concat[h .. h + w]);
        for (io.out_concat[h .. h + w]) |ov| if (!std.math.isFinite(host.float(ov))) return error.MtpNonFiniteValue;
    } else for (io.prev_hidden[0..w], io.out_concat[h .. h + w]) |hv, *dv| {
        if (!std.math.isFinite(host.float(hv))) return error.MtpNonFiniteValue;
        dv.* = hv;
    }
}
