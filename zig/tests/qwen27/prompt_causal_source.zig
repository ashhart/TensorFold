//! Frozen tensor-unit causal-loop baseline and complete-source reconstruction for the prompt attention byte gate.
const std = @import("std");
const q = @import("qwen27");

pub const before =
    \\  const int kbeg = c * PCK, kend = min(kbeg + PCK, args.start + args.rows);
;
pub const after =
    \\  const int last = min(args.rows * PG, (int(tg.z) + 1) * (SG / 2) * 16) - 1;
    \\  const int seen_tg = args.start + last / PG + 1;
    \\  const int kbeg = c * PCK;
    \\  int kend = min(kbeg + PCK, args.start + args.rows);
    \\  if (kbeg >= seen_tg) {
    \\    if (live && h == 0 && (lane & 9) == 0) {
    \\      const int64_t base = ((int64_t)hk * args.chunks + c) * args.rp + tile * 16;
    \\      PM[base + fm] = -INFINITY; PL[base + fm] = 0.0f;
    \\      PM[base + fm + 8] = -INFINITY; PL[base + fm + 8] = 0.0f;
    \\    }
    \\    return;
    \\  }
    \\  kend = min(kend, kbeg + (seen_tg - kbeg + PTK - 1) / PTK * PTK);
;
pub const raw = [_][]const u8{q.runtime_sources.attention_prompt};
const pins = [_][]const u8{"9e91642dba22185a7edb4e61b7633f2ca5fd8ca1061c617157277fd66a051b2d"};

// Reverse only the exact opt-in additions before checking main's frozen arithmetic reference.
fn withoutOptInSkip(a: std.mem.Allocator, text: []const u8) ![]u8 {
    const edits = [_][2][]const u8{
        .{
            \\struct Q27PromptArgs { int start, rows, chunks, rp, key_stride, value_stride; float scale2; int kv_heads, causal_skip; };
            ++ "\n",
            \\struct Q27PromptArgs { int start, rows, chunks, rp, key_stride, value_stride; float scale2; int kv_heads; };
            ++ "\n",
        },
        .{
            \\
            \\// One past the last key any row of this threadgroup sees (0 if it holds no row); a chunk from there on is neutral.
            \\inline int q27_prompt_group_keys(constant Q27PromptArgs& args, int group, int tiles) {
            \\  const int first = group * tiles * 16, end = min(first + tiles * 16, args.rows * PG);
            \\  return end > first ? args.start + (end - 1) / PG + 1 : 0;
            \\}
            ++ "\n",
            "",
        },
        .{
            \\  const bool skip = args.causal_skip != 0 && kbeg >= q27_prompt_group_keys(args, int(tg.z), SG / 2);  // PM -inf, PL 0: merge skips PO
            ++ "\n",
            "",
        },
        .{
            \\  int kt = skip ? kend : kbeg;
            ++ "\n",
            \\  int kt = kbeg;
            ++ "\n",
        },
        .{
            \\    const ushort mask = !skip && q27_nonfinite(v, max(seen, kbeg), kend, lane) ? 0x8000 : 0;
            ++ "\n",
            \\    const ushort mask = q27_nonfinite(v, max(seen, kbeg), kend, lane) ? 0x8000 : 0;
            ++ "\n",
        },
        .{
            \\  if (!skip) {
            \\    _Pragma("clang loop unroll(full)")
            \\    for (int j = 0; j < 8; j++) {
            \\      device float* dst = PO + (base + fm) * PD + h * PH + j * 16 + fn;
            \\      *(device float4*)dst = float4(r.O[j][0], r.O[j][1], r.O[j][2], r.O[j][3]);
            \\      *(device float4*)(dst + 8 * PD) = float4(r.O[j][4], r.O[j][5], r.O[j][6], r.O[j][7]);
            \\    }
            ++ "\n",
            \\  _Pragma("clang loop unroll(full)")
            \\  for (int j = 0; j < 8; j++) {
            \\    device float* dst = PO + (base + fm) * PD + h * PH + j * 16 + fn;
            \\    *(device float4*)dst = float4(r.O[j][0], r.O[j][1], r.O[j][2], r.O[j][3]);
            \\    *(device float4*)(dst + 8 * PD) = float4(r.O[j][4], r.O[j][5], r.O[j][6], r.O[j][7]);
            ++ "\n",
        },
    };
    var out = try a.dupe(u8, text);
    errdefer a.free(out);
    for (edits) |edit| {
        if (std.mem.count(u8, out, edit[0]) != 1) return error.CausalSource;
        const next = try std.mem.replaceOwned(u8, a, out, edit[0], edit[1]);
        a.free(out);
        out = next;
    }
    return out;
}

pub fn baseline(a: std.mem.Allocator, text: []const u8) ![]u8 {
    const off = try withoutOptInSkip(a, text);
    defer a.free(off);
    const count = std.mem.count(u8, off, after ++ "\n");
    if (count != 1) return error.CausalSource;
    return std.mem.replaceOwned(u8, a, off, after ++ "\n", before ++ "\n");
}

pub fn planted(a: std.mem.Allocator, text: []const u8, cap: bool) ![]u8 {
    const from = if (cap) "kend = min(kend, kbeg + (seen_tg - kbeg + PTK - 1) / PTK * PTK);" else "if (kbeg >= seen_tg)";
    const to = if (cap) "kend = min(kend, kbeg + max((seen_tg - kbeg) / PTK - 1, 0) * PTK);" else "if (kbeg + PCK >= seen_tg)";
    if (std.mem.count(u8, text, from) == 0) return error.CausalSource;
    return std.mem.replaceOwned(u8, a, text, from, to);
}

test "causal prompt baseline: tensor-unit source matches the frozen parent, paged edits remain four" {
    const a = std.testing.allocator;
    for (raw, pins) |text, pin| {
        const old = try baseline(a, text);
        defer a.free(old);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(old, &digest, .{});
        try std.testing.expectEqualStrings(pin, &std.fmt.bytesToHex(digest, .lower));
        try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, text, "(r, kt, kend, q, k, v, xs"));
        const begin = std.mem.indexOf(u8, text, after ++ "\n").?;
        try std.testing.expect(std.mem.indexOf(u8, text[begin..][0..after.len], "barrier") == null);
    }
}
