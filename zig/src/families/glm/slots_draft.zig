//! One-stream direct vs staged MTP draft completion helper for GLM Metal slots.
const fwd = @import("forward.zig");
const mtp = @import("mtp.zig");

pub fn finishDraft(
    x: *fwd.Ctx,
    pass: anytype,
    e: anytype,
    sl_lasts: anytype,
    sl_rows: anytype,
    first_seg: fwd.Seg,
    last_pos: u32,
    drafting: u32,
    solo_row: u32,
    direct: bool,
    copyWords: anytype,
) void {
    const D: usize = e.c.hidden;
    const A: usize = e.c.actBytes();
    if (direct and drafting == 1 and x.q_normed) {
        const last = first_seg.row0 + first_seg.rows - 1;
        const at = @as(usize, last) * D * A;
        var scratch = x.sc.*;
        scratch.qr = scratch.qr.at(@as(usize, last) * x.c.q_lora * A);
        scratch.iw = scratch.iw.at(@as(usize, last) * x.c.i_heads * A);
        var one = x.*;
        one.sc = &scratch;
        one.q_normed = true;
        mtp.finish(&one, pass, e.sc.m_x.at(at), e.sc.m_xn.at(at), 1, last_pos, false);
    } else if (drafting == 1 and (e.c.isF32() or (e.c.xProj() % 2 == 0 and e.c.i_heads % 2 == 0 and e.c.q_lora % 2 == 0))) {
        if (solo_row == 0) {
            mtp.finish(x, pass, e.sc.m_x, e.sc.m_xn, 1, 0, false);
        } else {
            const iw_row = @as(usize, solo_row) * e.c.i_heads * A;
            copyWords(x, pass.enc, e.sc.iw.at(iw_row), e.sc.iw, e.c.actWords(e.c.i_heads));
            if (x.q_normed) {
                const qr_row = @as(usize, solo_row) * e.c.q_lora * A;
                copyWords(x, pass.enc, e.sc.qr.at(qr_row), e.sc.qr, e.c.actWords(e.c.q_lora));
            } else {
                const xp_row = @as(usize, solo_row) * e.c.xProj() * A;
                copyWords(x, pass.enc, e.sc.xp.at(xp_row), e.sc.xp, e.c.actWords(e.c.xProj()));
            }
            mtp.finish(x, pass, sl_lasts, sl_rows, 1, 0, false);
        }
    } else mtp.finish(x, pass, sl_lasts, sl_rows, drafting, 0, true);
}
