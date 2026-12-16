//! model: readLogit, sampleRow, sampleRowWithPenalties, dispatchQkPub, dispatchEmbed, tapRowBf16 in their own module.
const owner_mod = @import("model.zig");
const AffineParams = owner_mod.AffineParams;
const BufferRef = owner_mod.BufferRef;
const EmbedParams = owner_mod.EmbedParams;
const LinearWeight = owner_mod.LinearWeight;
const Model = owner_mod.Model;
const mtl = owner_mod.mtl;
const samp_mod = owner_mod.samp_mod;
const std = owner_mod.std;
const dispatchQk = owner_mod.Model.dispatchQk;

pub const Methods = struct {
    pub fn readLogit(self: *const Model, token_id: usize) f32 {
        const raw = self.logits_buf.slice(u16, self.c.vocab_size)[token_id];
        return @bitCast(@as(u32, raw) << 16);
    }

    pub fn sampleRow(self: *const Model, row: usize, params: samp_mod.SamplingParams, rng: *samp_mod.Rng) !u32 {
        return self.sampleRowWithPenalties(row, params, rng, null);
    }

    pub fn sampleRowWithPenalties(
        self: *const Model,
        row: usize,
        params: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
        seen_counts: ?*const std.AutoHashMap(u32, u32),
    ) !u32 {
        const greedy = self.out_tok_buf.slice(u32, row + 1)[row];
        const has_pen = seen_counts != null and
            ((params.repetition_penalty != 1.0 and params.repetition_penalty > 0.0) or
                params.frequency_penalty != 0.0 or params.presence_penalty != 0.0);
        if (params.temperature <= 1e-6 and !has_pen) return greedy;
        const max_v = self.out_val_buf.slice(f32, row + 1)[row];
        const all_logits = self.logits_buf.slice(u16, (row + 1) * self.c.vocab_size);
        const row_logits = all_logits[row * self.c.vocab_size ..][0..self.c.vocab_size];
        return samp_mod.sampleLogitsWithPenalties(self.a, row_logits, greedy, max_v, params, rng, seen_counts);
    }

    pub fn dispatchQkPub(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32) void {
        self.dispatchQk(enc, x, w, sums, y, rows, parts);
    }

    pub fn dispatchEmbed(self: *const Model, enc: *mtl.Encoder, tokens: BufferRef, out: BufferRef, rows: u32) void {
        if (self.w.embed.isFastQk4()) {
            enc.setPipeline(self.p.embed_lookup);
            enc.setRef(tokens, 0);
            enc.setRef(self.w.embed.codes, 1);
            enc.setRef(self.w.embed.scales, 2);
            enc.setRef(self.w.embed.biases, 3);
            enc.setRef(out, 4);
            enc.setValue(EmbedParams{ .rows = rows, .hidden = @intCast(self.c.hidden_size) }, 5);
            enc.dispatchThreads(.{ .width = self.c.hidden_size / 8, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        enc.setPipeline(self.p.embed_lookup_any);
        enc.setRef(tokens, 0);
        enc.setRef(self.w.embed.codes, 1);
        enc.setRef(self.w.embed.scales, 2);
        enc.setRef(self.w.embed.biases, 3);
        enc.setRef(out, 4);
        enc.setValue(AffineParams{
            .rows = rows,
            .N = @intCast(self.c.vocab_size),
            .K = @intCast(self.c.hidden_size),
            .ldx = @intCast(self.c.hidden_size),
            .ldo = @intCast(self.c.hidden_size),
            .bits = self.w.embed.bits,
            .gs = self.w.embed.gs,
            .sb_dtype = @backingInt(self.w.embed.sb_dtype),
            .add_res = 0,
        }, 5);
        enc.dispatchGroups(.{ .width = (self.c.hidden_size + 31) / 32, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    }

    pub fn tapRowBf16(self: *const Model, tap_idx: usize, row: usize) ?[]const u16 {
        const tb = self.taps_buf orelse return null;
        return sliceTapRowBf16(tb.ptr[0..tb.len], self.taps_layer_stride, self.c.hidden_size, tap_idx, row);
    }
};

/// Bounds-checked BF16 tap-row view; returns null when taps are disabled, misaligned, or out of range.
pub fn sliceTapRowBf16(
    taps_bytes: ?[]const u8,
    layer_stride: usize,
    hidden_size: usize,
    tap_idx: usize,
    row: usize,
) ?[]const u16 {
    const bytes = taps_bytes orelse return null;
    if (hidden_size == 0) return null;
    const row_bytes = std.math.mul(usize, hidden_size, 2) catch return null;
    const row_off = std.math.mul(usize, row, row_bytes) catch return null;
    if (row_off > layer_stride or row_bytes > layer_stride - row_off) return null;
    const layer_off = std.math.mul(usize, tap_idx, layer_stride) catch return null;
    const off = std.math.add(usize, layer_off, row_off) catch return null;
    if (off > bytes.len or row_bytes > bytes.len - off) return null;
    const raw_ptr = bytes.ptr + off;
    if ((@intFromPtr(raw_ptr) & 1) != 0) return null;
    const ptr: [*]const u16 = @ptrCast(@alignCast(raw_ptr));
    return ptr[0..hidden_size];
}
