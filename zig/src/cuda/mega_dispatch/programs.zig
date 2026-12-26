//! The decode rounds of the four families with a CUDA engine, each in the order its engine launches it.
const arch = @import("arch_desc");
const program = @import("program.zig");

const Op = arch.Op;
const Program = program.Program;
const Stop = program.Stop;

pub const all = [_]Program{ deepseek_v41, qwen4_moe, muse_glimmer, nemochonk };

/// Weights times rows, in whichever format a release stores them.
const weigh = [_]Op{ .dense, .packed_dense, .rotate_in, .rotate_out };

const embed: Stop = .{ .role = .embed, .ops = &.{.embed} };
const qkv: Stop = .{ .role = .qkv, .ops = &weigh };
const positions: Stop = .{ .role = .positions, .ops = &.{.positions} };
const attend: Stop = .{ .role = .attend, .ops = &.{ .attend, .attend_merge } };
const delta: Stop = .{ .role = .delta, .ops = &.{ .delta_step, .delta_norm } };
const project_out: Stop = .{ .role = .project_out, .ops = &weigh };
const router: Stop = .{ .role = .router, .ops = &weigh };
const gate_up: Stop = .{ .role = .gate_up, .ops = &weigh };
const act: Stop = .{ .role = .act, .ops = &.{.act} };
const down: Stop = .{ .role = .down, .ops = &weigh };
const head: Stop = .{ .role = .head, .ops = &weigh };
const greedy: Stop = .{ .role = .greedy, .ops = &.{.greedy} };

/// The table has no row for keyed draws. DeepSeek and Qwen4 have kernels for them; the others draw on the host.
const draw: Stop = .{ .role = .draw };

const drafts = [_]Op{ .draft_norm, .draft_conv, .draft_attend, .draft_top, .draft_walk };
const drafting = "the drafter's own round";
const seeing = "the vision tower, before the prompt";

pub const deepseek_v41: Program = .{
    .arch = arch.families.deepseek_v41,
    .read = &.{ .stream_mix, .stream_read, .norm },
    .write = &.{.stream_write},
    .open = &.{embed},
    .memory = &.{.{ .role = .memory, .ops = &(weigh ++ [_]Op{ .memory_gate, .memory_add }) }},
    .attention = &.{ qkv, low_rank_positions, shared_attend, project_out },
    .indexed = &.{
        qkv,
        .{ .role = .index, .ops = &(weigh ++ [_]Op{ .index_key, .index_scores, .index_blocks, .index_select }) },
        low_rank_positions,
        shared_attend,
        project_out,
    },
    .experts = &.{
        .{ .role = .route, .ops = &.{ .route, .expert_plan } },
        .{ .role = .experts, .ops = &.{ .rotate_in, .expert_in, .expert_out, .rotate_out } },
        gate_up,
        act,
        down,
        .{ .role = .mix, .ops = &.{.expert_mix} },
    },
    .close = &.{ head, greedy, draw },
    .aside = &.{.{ .ops = &.{.draft_top}, .why = drafting }},
};

/// DeepSeek's queries leave their low rank here, once the index has read them.
const low_rank_positions: Stop = .{ .role = .positions, .ops = &(weigh ++ [_]Op{ .norm, .positions }) };

/// DeepSeek's attention joins its shares in the same kernel.
const shared_attend: Stop = .{ .role = .attend, .ops = &.{.attend} };

pub const qwen4_moe: Program = .{
    .arch = arch.families.qwen4_moe,
    .read = &.{ .norm, .stream_mix, .stream_read },
    .write = &.{.stream_write},
    .open = &.{embed},
    .memory = &.{.{ .role = .memory, .ops = &(weigh ++ [_]Op{ .memory_gate, .memory_add }) }},
    .indexed = &.{
        qkv,
        positions,
        .{ .role = .index, .ops = &.{ .index_key, .index_scores, .index_select } },
        attend,
        project_out,
    },
    .delta = &.{ qkv, delta, project_out },
    .dense = &.{ gate_up, act, down },
    .experts = &.{
        router,
        gate_up,
        act,
        down,
        .{ .role = .route, .ops = &.{.route} },
        .{ .role = .experts, .ops = &.{ .expert_in, .expert_out } },
        .{ .role = .mix, .ops = &.{.expert_mix} },
    },
    .close = &.{ head, .{ .role = .mask, .ops = &.{.grammar_mask} }, greedy, draw },
    .aside = &.{.{ .ops = &(drafts ++ [_]Op{.draft_act}), .why = drafting }},
};

pub const muse_glimmer: Program = .{
    .arch = arch.families.muse_glimmer,
    .read = &.{.norm},
    .write = &.{.add_norm},
    .open = &.{embed},
    .attention = &.{ qkv, positions, attend, project_out },
    .dense = &.{ gate_up, act, down },
    .close = &.{ head, greedy },
    .aside = &.{
        .{ .ops = &drafts, .why = drafting },
        .{ .ops = &.{.vision_attend}, .why = seeing },
    },
};

pub const nemochonk: Program = .{
    .arch = arch.families.nemochonk,
    .read = &.{ .stream_read, .norm },
    .write = &.{.stream_write},
    .open = &.{embed},
    .attention = &.{ qkv, keyed_positions, attend, project_out },
    .indexed = &.{
        qkv,
        keyed_positions,
        .{ .role = .index, .ops = &(weigh ++ [_]Op{ .norm, .index_scores, .index_select }) },
        attend,
        project_out,
    },
    .delta = &.{ qkv, delta, project_out },
    .dense = &.{ gate_up, act, down },
    .experts = &.{
        router,
        .{ .role = .route, .ops = &.{ .route, .expert_plan } },
        .{ .role = .experts, .ops = &.{ .expert_in, .expert_out } },
        .{ .role = .mix, .ops = &.{ .expert_mix, .norm } },
        project_out,
        gate_up,
        act,
        down,
    },
    .close = &.{ head, greedy },
    .aside = &.{
        .{ .ops = &(drafts ++ [_]Op{.draft_act}), .why = drafting },
        .{ .ops = &.{.add_norm}, .why = "the draft head's block, which keeps one residual" },
        .{ .ops = &.{ .add, .vision_attend }, .why = seeing },
    },
};

/// NemoChonk stores a row's index key with its keys and values, whether or not the layer reads the index.
const keyed_positions: Stop = .{ .role = .positions, .ops = &.{ .positions, .index_key } };
