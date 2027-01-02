//! The lane engine's host core (Python lane_engine.py); backends run forwards and draws behind `backend.Backend`.
const std = @import("std");

pub const proposal_score = @import("proposal_score.zig");
pub const proposal_head = @import("proposal_head.zig");
pub const table = @import("table.zig");
pub const allocate = @import("allocate.zig");
pub const window_price = @import("window_price.zig");
pub const lone_costs = @import("lone_costs.zig");
pub const accept = @import("accept.zig");
pub const proposer = @import("proposer.zig");
pub const tail_pattern = @import("tail_pattern.zig");
pub const copy_index = @import("copy_index.zig"); // dormant indexed verbatim-suffix copy drafter
pub const json_copy = @import("json_copy.zig");
pub const diff_mirror = @import("diff_mirror.zig");
pub const recall = @import("recall.zig");
pub const recall_store = @import("recall_store.zig");
pub const sampling = @import("sampling.zig");
pub const sampling_row = @import("sampling_row.zig");
pub const penalty_rows = @import("penalty_rows.zig"); // presence and frequency entries for GPU and host draws
pub const repetition = @import("repetition.zig"); // the shared FP32 full-prefix repetition host reference
pub const fill = @import("fill.zig");
pub const prefill_widths = @import("prefill_widths.zig");
pub const solo_chunk = @import("solo_chunk.zig");
pub const step_cap = @import("step_cap.zig");
pub const shape = @import("shape.zig");
pub const plan_lanes = @import("plan_lanes.zig");
pub const cost_cache = @import("cost_cache.zig");
pub const cost_rule = @import("cost_rule.zig");
pub const gpu_rule = @import("gpu_rule.zig");
pub const gpu_full = @import("gpu_full.zig");
pub const depth = @import("depth.zig");
pub const entropy_depth = @import("entropy_depth.zig");
pub const hold_price = @import("hold_price.zig");
pub const mtp_policy = @import("mtp_policy.zig");
pub const trim = @import("trim.zig");
pub const config = @import("config.zig");
pub const pocket_usage = @import("pocket_usage.zig");
pub const stream = @import("stream.zig");
pub const policy_clock = @import("policy_clock.zig");
pub const backend = @import("backend.zig");
pub const why = @import("why.zig");
pub const paged_why = @import("paged_why.zig");
pub const embedding = @import("embedding.zig");
pub const readout = @import("readout.zig");
pub const wsp = @import("wsp.zig");
pub const events = @import("events.zig");
pub const windows = @import("windows.zig");
pub const window_cut = @import("window_cut.zig");
pub const preempt_fake = @import("preempt_fake.zig");
pub const shared_drafts = @import("shared_drafts.zig");
pub const row_cost = @import("row_cost.zig");
pub const trail = @import("trail.zig");
pub const engine = @import("engine.zig");
pub const preempt = @import("preempt.zig");
pub const stop_boundary_gate = @import("stop_boundary_gate.zig");
pub const fake = @import("fake.zig");
pub const memory_restore = @import("memory_restore.zig");
pub const shared_head_cost_check = @import("shared_head_cost_check.zig");
pub const shared_draft_check = @import("shared_draft_check.zig");
pub const invariance = @import("invariance.zig");
pub const drafter = @import("drafter.zig");
pub const drafted = @import("drafted.zig");
pub const draft_tree = @import("draft_tree.zig");
pub const comb = @import("comb.zig");
pub const drafter_depth_sweep = @import("drafter_depth_sweep.zig"); // any family's Drafter at depths 1..block
pub const recorder = @import("recorder.zig");
pub const logprob = @import("logprob.zig");
pub const grammar = @import("grammar.zig");
pub const draft_hint = @import("draft_hint.zig");
pub const shortlist = @import("shortlist.zig");
pub const grammar_time = @import("grammar_time.zig");
pub const grammar_fake = @import("grammar_fake.zig"); // a stand-in libtfgrammar for tests
pub const drafted_fixture = @import("drafted_test.zig"); // its fake drafter and prompts, for a family's wrapper tests

pub const Engine = engine.Engine;
pub const Config = config.Config;
pub const Model = config.Model;
pub const Stream = stream.Stream;

/// The named cut points the backend honors for this request.
pub fn cutPoints(s: *const Stream) []const u32 {
    return s.chunks;
}

pub const Sampling = sampling.Sampling;
pub const Penalties = sampling.Penalties;
pub const SuffixLookup = proposer.SuffixLookup;
pub const LogprobRow = logprob.Row;
pub const Trim = trim.Trim;

test {
    _ = @import("logprob.zig");
    _ = @import("suffix_inactive_test.zig");
    _ = @import("suffix_skip_test.zig");
    _ = @import("tail_pattern_test.zig");
    _ = @import("adaptive_flags_test.zig");
    _ = @import("copy_cap_test.zig");
    std.testing.refAllDecls(@This());
    _ = @import("engine_test.zig");
    _ = @import("stage_rounds_test.zig");
    _ = @import("round_receipt.zig");
    _ = @import("plain_streams_test.zig");
    _ = @import("multilane_spec_test.zig");
    _ = @import("deep_chain_test.zig");
    _ = @import("shared_heads_test.zig");
    _ = @import("shared_verify.zig");
    _ = @import("shared_trees_test.zig");
    _ = @import("late_draft_test.zig");
    _ = @import("long_loop.zig");
    _ = @import("long_loop_test.zig");
    _ = @import("adaptive_effort_test.zig");
    _ = @import("loop_stop_test.zig");
    _ = @import("handover_test.zig");
    _ = @import("forced_drain_test.zig");
    _ = @import("forced_room_test.zig");
    _ = @import("open_first_test.zig");
    _ = @import("open_trace_test.zig");
    _ = @import("recorder_test.zig");
    _ = @import("drafted_features_test.zig");
    _ = @import("gpu_full_test.zig");
    _ = @import("gpu_bounded_test.zig");
    _ = @import("gpu_launch_test.zig");
    _ = @import("gpu_top_test.zig");
    _ = @import("gpu_draw_test.zig");
    _ = @import("drafted_test.zig");
    _ = @import("drafted_lazy_test.zig");
    _ = @import("drafted_admission_test.zig"); // ask 3: the admission refusal of concurrent drafting (PR 5102)
    _ = @import("drafter_depth_sweep_test.zig");
    _ = @import("drafted_chances_test.zig");
    _ = @import("kept_probes_test.zig");
    _ = @import("bonus_sample_test.zig");
    _ = @import("drafted_copy_test.zig");
    _ = @import("root_copy_test.zig");
    _ = @import("suffix_index_test.zig");
    _ = @import("indexed_copy_test.zig");
    _ = @import("suffix_vote_test.zig");
    _ = @import("adaptive_depth_test.zig");
    _ = @import("entropy_depth_test.zig");
    _ = @import("entropy_depth_caps_test.zig");
    _ = @import("json_copy_test.zig");
    _ = @import("shared_copy_test.zig");
    _ = @import("path_b_admit_test.zig");
    _ = @import("diff_mirror_test.zig");
    _ = @import("drafted_grammar_test.zig");
    _ = @import("drafted_mask_hook_test.zig");
    _ = @import("windows_grammar_test.zig");
    _ = @import("draft_hint_test.zig");
    _ = @import("shortlist_test.zig");
    _ = @import("windows_chances_test.zig");
    _ = @import("priced_windows_test.zig");
    _ = @import("grammar_time_test.zig");
    _ = @import("grammar_parallel_test.zig");
    _ = @import("pricing_test.zig");
    _ = @import("depth_probe_test.zig");
    _ = @import("depth_noise_test.zig");
    _ = @import("proposal_external_test.zig");
    _ = @import("lone_costs_test.zig");
    _ = @import("depth_floor_test.zig");
    _ = @import("lone_backoff_test.zig");
    _ = @import("fill_test.zig");
    _ = @import("fill_trim_test.zig");
    _ = @import("fill_suffix_equiv_test.zig");
    _ = @import("fair_turns_test.zig");
    _ = @import("outgrown_test.zig");
    _ = @import("preempt_test.zig");
    _ = @import("preempt_alloc_test.zig");
    _ = @import("stop_boundary_test.zig");
    _ = @import("copied_rate_test.zig");
    _ = @import("granted_reservation_test.zig");
    _ = @import("rollback_test.zig");
    _ = @import("conformance_test.zig");
    _ = @import("draft_replay_test.zig");
    _ = @import("slot_reuse_test.zig");
    _ = @import("invariance_fake.zig");
}

pub const learned_disk = @import("learned_disk.zig");
pub const learned_dirs = @import("learned_dirs.zig");

test {
    _ = @import("context_copy_price_test.zig");
    _ = @import("lone_copy_price_test.zig");
    _ = @import("lone_copy_sampled_test.zig");
    _ = @import("copy_price_test.zig");
    _ = @import("unbounded_streams_test.zig");
    _ = @import("copy_edges_test.zig");
    _ = @import("copy_scope_test.zig");
    _ = @import("sampling_row.zig");
    _ = @import("sampling_row_test.zig");
    _ = @import("penalty_rows.zig");
    _ = @import("copy_index_test.zig");
}

test {
    _ = pocket_usage;
    _ = repetition;
}
