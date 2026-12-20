//! Rewrite fused 4/64 MoE Metal sources to read 8/64 shared-expert weights with `uint4` loads.
const std = @import("std");

fn edit(gpa: std.mem.Allocator, text: []const u8, from: []const u8, to: []const u8) ![]u8 {
    if (std.mem.count(u8, text, from) != 1) return error.KernelCompile;
    return std.mem.replaceOwned(u8, gpa, text, from, to);
}

/// Rewrite a fused 4/64 MoE source so its shared expert reads packed 8/64 weights with `uint4` loads.
pub fn sh8Source(gpa: std.mem.Allocator, base: []const u8, is_gateup: bool, params_from: []const u8, params_to: []const u8, name: []const u8) ![]u8 {
    const q8_from =
        \\template <> inline float qdotv<8, 16>(const device uint8_t* w, const thread float* xt, float scale, float bias,
        \\                                      float sum) {
        \\  float accum = 0.0f;
        \\  for (int i = 0; i < 16; i++) accum += xt[i] * w[i];
        \\  return scale * accum + sum * bias;
        \\}
    ;
    const q8_to =
        \\template <> inline float qdotv<8, 16>(const device uint8_t* w, const thread float* xt, float scale, float bias,
        \\                                      float sum) {
        \\  const uint4 raw = *(const device uint4*)w;
        \\  float accum = 0.0f;
        \\  for (int i = 0; i < 4; i++) {
        \\    const uchar4 q = as_type<uchar4>(raw[i]);
        \\    accum += (xt[4 * i] * float(q.x) + xt[4 * i + 1] * float(q.y) +
        \\              xt[4 * i + 2] * float(q.z) + xt[4 * i + 3] * float(q.w));
        \\  }
        \\  return scale * accum + sum * bias;
        \\}
    ;
    const s1 = try edit(gpa, base, q8_from, q8_to);
    defer gpa.free(s1);
    const cond_to = if (is_gateup) "if (SB != 4 && (PART == 1 || int(threadgroup_position_in_grid.z) == int(X_shape[0]) * TOPK)) {" else "if (SB != 4 && (PART == 1 || int(threadgroup_position_in_grid.z) == int(ACT_shape[0]) * TOPK)) {";
    const s2 = try edit(gpa, s1, "if (PART == 1 && SB != 4) {", cond_to);
    defer gpa.free(s2);
    const io_from = if (is_gateup) "ACT[size_t(r) * N + row0 + j] = sl * up;" else "Y[size_t(r) * N + row0 + j] = bfloat(v);";
    const io_to = if (is_gateup) "ACT[(PART == 0 ? size_t(r) * (TOPK + 1) + TOPK : size_t(r)) * N + row0 + j] = sl * up;" else "Y[(PART == 0 ? size_t(r) * (TOPK + 1) + TOPK : size_t(r)) * N + row0 + j] = bfloat(v);";
    const s3 = try edit(gpa, s2, io_from, io_to);
    defer gpa.free(s3);
    const s4 = if (is_gateup) try edit(gpa, s3, "[[kernel]] void tf_glm5_fused_moe_gateup", "[[max_total_threads_per_threadgroup(512)]] [[kernel]] void tf_glm5_fused_moe_gateup") else try edit(gpa, s3, "const device bfloat* x = ACT + size_t(r) * K + lane * SV;", "const device bfloat* x = ACT + (PART == 0 ? size_t(r) * (TOPK + 1) + TOPK : size_t(r)) * K + lane * SV;");
    defer gpa.free(s4);
    if (std.mem.count(u8, s4, params_from) != 2) return error.Sh8TemplateMismatch;
    const s5 = try std.mem.replaceOwned(u8, gpa, s4, params_from, params_to);
    defer gpa.free(s5);
    const old_n = if (is_gateup) "glm_moe_gateup_0" else "glm_moe_down_0";
    return edit(gpa, s5, old_n, name);
}

pub const names = [_][:0]const u8{
    "glm_moe_gateup_0_sh8",
    "glm_moe_down_0_sh8",
    "glm_moe_gateup_0_sh8_one",
    "glm_moe_down_0_sh8_one",
    "glm_moe_gateup_0_sh8_pick",
    "glm_moe_down_0_sh8_pick",
};

/// Build the six fused sh8 Metal kernel sources from the base gate/up, down, and pick sources.
pub fn buildSources(gpa: std.mem.Allocator, gu0: []const u8, dn0: []const u8, picks: [2][]u8) ![6][]u8 {
    const gu_from = "4096, 2048, 4, 8, 16, 128, 0, 4, 16, 8";
    const dn_from = "2048, 4096, 4, 8, 16, 128, 0, 4, 16, 8, bfloat16_t";
    const gu_one_from = "4096, 2048, 2, 8, 16, 128, 0, 4, 16, 8";
    const dn_one_from = "2048, 4096, 2, 8, 16, 128, 0, 4, 16, 8, bfloat16_t";
    var out: [6][]u8 = undefined;
    var built: usize = 0;
    errdefer for (out[0..built]) |s| gpa.free(s);
    const specs = [_]struct { src: []const u8, is_gu: bool, from: []const u8, to: []const u8 }{
        .{ .src = gu0, .is_gu = true, .from = gu_from, .to = "4096, 2048, 4, 8, 16, 128, 0, 8, 16, 16" },
        .{ .src = dn0, .is_gu = false, .from = dn_from, .to = "2048, 4096, 4, 8, 16, 128, 0, 8, 16, 16, bfloat16_t" },
        .{ .src = gu0, .is_gu = true, .from = gu_from, .to = "4096, 2048, 2, 8, 16, 128, 0, 8, 16, 16" },
        .{ .src = dn0, .is_gu = false, .from = dn_from, .to = "2048, 4096, 2, 8, 16, 128, 0, 8, 16, 16, bfloat16_t" },
        .{ .src = picks[0], .is_gu = true, .from = gu_one_from, .to = "4096, 2048, 2, 8, 16, 128, 0, 8, 16, 16" },
        .{ .src = picks[1], .is_gu = false, .from = dn_one_from, .to = "2048, 4096, 2, 8, 16, 128, 0, 8, 16, 16, bfloat16_t" },
    };
    inline for (specs, 0..) |sp, i| {
        out[i] = try sh8Source(gpa, sp.src, sp.is_gu, sp.from, sp.to, names[i]);
        built = i + 1;
    }
    return out;
}

/// Populate the six sh8 compilation jobs targeting `Kernels` pipeline fields.
pub fn fillJobs(device: anytype, k: anytype, srcs: [6][]u8, jobs: anytype) void {
    const fields = [_][]const u8{
        "moe_gateup_0_sh8",
        "moe_down_0_sh8",
        "moe_gateup_0_sh8_one",
        "moe_down_0_sh8_one",
        "moe_gateup_sh8_pick",
        "moe_down_sh8_pick",
    };
    inline for (fields, 0..) |f, i| {
        const ptr = @as(*[1]@TypeOf(@field(k, f)), &@field(k, f));
        jobs[i] = .{ .device = device, .source = srcs[i], .names = &.{names[i]}, .out = ptr };
    }
}

test "sh8Source returns error.Sh8TemplateMismatch when template parameters do not appear twice" {
    const template_once =
        \\template <> inline float qdotv<8, 16>(const device uint8_t* w, const thread float* xt, float scale, float bias,
        \\                                      float sum) {
        \\  float accum = 0.0f;
        \\  for (int i = 0; i < 16; i++) accum += xt[i] * w[i];
        \\  return scale * accum + sum * bias;
        \\}
        \\if (PART == 1 && SB != 4) {
        \\ACT[size_t(r) * N + row0 + j] = sl * up;
        \\[[kernel]] void tf_glm5_fused_moe_gateup
        \\PARAMS
        \\glm_moe_gateup_0
    ;
    try std.testing.expectError(error.Sh8TemplateMismatch, sh8Source(std.testing.allocator, template_once, true, "PARAMS", "REPLACED", "glm_moe_gateup_0_sh8"));
}
