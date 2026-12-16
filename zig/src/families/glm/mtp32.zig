//! Float32 MTP draft head (layer c.layers): absorb, finish and drafts without bf16 truncation or fused bf16 ops.
const mtl = @import("metal");
const wts = @import("weights.zig");
const lin32 = @import("linear32.zig");
const mla32 = @import("mla32.zig");
const act32 = @import("activation32.zig");
const Ref = wts.Ref;

/// Absorb `rows` of `h` with `next` tokens into the MTP MLA cache: embed, enorm|hnorm, eh_proj, in_norm, keys.
pub fn absorb(x: anytype, e: mtl.ComputeEncoder, h: Ref, next: Ref, rows: u32, pos: u32) void {
    const c = x.c;
    const sc = x.sc;
    const D = c.hidden;
    const p = &x.k.f32.?;
    const L = &x.w.layers[c.layers];
    const m = x.w.mtp.?;
    lin32.embed(p, e, x.w.embed, next, sc.m_emb, rows, D);
    lin32.rms(p, e, sc.m_emb, m.enorm, sc.m_eh, rows, D, D, 2 * D, c.eps);
    lin32.rms(p, e, h, m.hnorm, sc.m_eh.at(@as(usize, D) * 4), rows, D, D, 2 * D, c.eps);
    if (m.eh_bf16) |eh| {
        lin32.bf16Dense(p, e, eh, sc.m_eh, 2 * D, sc.m_x, D, D, 2 * D, rows);
    } else {
        lin32.affine(p, e, m.eh_proj, sc.m_eh, 2 * D, sc.m_x, D, rows);
    }
    lin32.rms(p, e, sc.m_x, L.in_norm, sc.m_xn, rows, D, D, D, c.eps);
    mla32.mlaKeys(x, e, c.countKind(.mla), &L.attn.mla, sc.m_xn, rows, pos);
}

/// Complete the MTP MLA+MoE block for absorbed rows (`gathered`: recompute x_proj and indexer weights first).
pub fn finish(x: anytype, pass: anytype, res: Ref, normed: Ref, rows: u32, pos: u32, gathered: bool) void {
    const e = pass.enc;
    const c = x.c;
    const sc = x.sc;
    const D = c.hidden;
    const p = &x.k.f32.?;
    const L = &x.w.layers[c.layers];
    const mi = c.countKind(.mla);
    if (gathered) {
        lin32.affine(p, e, L.attn.mla.x_proj, normed, D, sc.xp, c.xProj(), rows);
        mla32.indexWeights(p, c, e, sc.xp, c.xProj(), sc.iw, rows);
        x.q_normed = false;
    }
    mla32.mlaAttend(x, e, mi, &L.attn.mla, rows, pos);
    lin32.add(p, e, res, sc.branch, sc.m_out, rows * D);
    lin32.rms(p, e, sc.m_out, L.post_norm, sc.m_xn, rows, D, D, D, c.eps);
    act32.moe(x, e, &L.mlp.moe, sc.m_xn, rows);
    lin32.add(p, e, sc.m_out, sc.branch, sc.m_x, rows * D);
}

/// Norm `out` with shared_head.norm and draw drafts over `x.draft_vocab` using `draft_head` or `head`.
pub fn drafts(x: anytype, pass: anytype, out: Ref, rows: u32, picks: Ref) void {
    const e = pass.enc;
    const c = x.c;
    const sc = x.sc;
    const D = c.hidden;
    const p = &x.k.f32.?;
    lin32.rms(p, e, out, x.w.mtp.?.norm, sc.m_hn, rows, D, D, D, c.eps);
    var y = x.*;
    y.draws = x.draft_draws;
    y.masks = null;
    act32.headWith(&y, e, x.w.draft_head orelse x.w.head, sc.m_hn, sc.m_logits.at(@as(usize, x.m_row) * c.vocab * 4), picks, rows, x.draft_vocab, x.draft_draws == null);
}
