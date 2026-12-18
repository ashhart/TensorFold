// Planted faults of the Inkling 2 attention contract: the served bodies with one rounding, order or term changed.
#include "attention_common.h"

// P.V over a tile's 16-key blocks last to first: the same products, summed in another order.
#define PV_BLOCK(i) (TILE / 16 - 1 - (i))
#define NAME tf_ctl_ink2_attn_kblock
#define NT 2
#define KU 1
#include "attention_body.h"
#undef NAME
#undef NT
#undef KU
#undef PV_BLOCK

// P cut to bf16 by dropping its low half instead of rounding to nearest even.
#define intel_convert_bfloat16_as_ushort(x) ((ushort)(as_uint(x) >> 16))
#define NAME tf_ctl_ink2_attn_ptrunc
#define NT 2
#define KU 1
#include "attention_body.h"
#undef NAME
#undef NT
#undef KU
#undef intel_convert_bfloat16_as_ushort

// The chunks folded last to first: the same partials, joined in another order.
#define FOLD_CHUNK(i, n) ((n) - 1 - (i))
#define NAME tf_ctl_ink2_attn_pf_chunks
#define NT 1
#define NH 4
#define KU 1
#define QSLM 1
#include "attention_fold.h"
#undef NAME
#undef NT
#undef NH
#undef KU
#undef QSLM

// A row's last chunk forgotten.
#define FOLD_CHUNKS(n) ((n) - 1)
#define NAME tf_ctl_ink2_attn_pf_chunk
#define NT 1
#define NH 4
#define KU 1
#define QSLM 1
#include "attention_fold.h"
#undef NAME
#undef NT
#undef NH
#undef KU
#undef QSLM

// P.V over a tile's 16-key blocks last to first, as in the partials' kernel.
#undef PV_BLOCK
#define PV_BLOCK(i) (TILE / 16 - 1 - (i))
#define NAME tf_ctl_ink2_attn_pf_kblock
#define NT 1
#define NH 4
#define KU 1
#define QSLM 1
#include "attention_fold.h"
#undef NAME
#undef NT
#undef NH
#undef KU
#undef QSLM
#undef PV_BLOCK

// The sink forgotten: no logit joins the fold.
#define FOLD_SINK(s) (-INFINITY)
#define NAME tf_ctl_ink2_attn_pf_sink
#define NT 1
#define NH 4
#define KU 1
#define QSLM 1
#include "attention_fold.h"
#undef NAME
#undef NT
#undef NH
#undef KU
#undef QSLM

// The gate forgotten: the fold is written as it is.
#define FOLD_GATE(g) 1.0f
#define NAME tf_ctl_ink2_attn_pf_gate
#define NT 1
#define NH 4
#define KU 1
#define QSLM 1
#include "attention_fold.h"
#undef NAME
#undef NT
#undef NH
#undef KU
#undef QSLM

// A pass with live slots skipped as a dead one: the work-group still agrees on every barrier.
#define FOLD_DEAD(base, rows) ((base) + 16 > (rows))
#define NAME tf_ctl_ink2_attn_pf_dead
#define NT 1
#define NH 4
#define KU 1
#define QSLM 1
#include "attention_fold.h"
#undef NAME
#undef NT
#undef NH
#undef KU
#undef QSLM

// The rows outside a tile's keys left as read: unwritten ring rows reach P.V, where 0 x NaN is NaN.
#undef V_UNREAD_ZERO
#define V_UNREAD_ZERO 0
#define NAME tf_ctl_ink2_attn_unread
#define NT 2
#define KU 1
#include "attention_body.h"
#undef NAME
#undef NT
#undef KU
#undef V_UNREAD_ZERO

// The same in the prompt fold.
#define V_UNREAD_ZERO 0
#define NAME tf_ctl_ink2_attn_pf_unread
#define NT 1
#define NH 4
#define KU 1
#define QSLM 1
#include "attention_fold.h"
#undef NAME
#undef NT
#undef NH
#undef KU
#undef QSLM
#undef V_UNREAD_ZERO
