//! The native HTTP server's surface: what main and the test servers build a server from.
pub const json = @import("json");
pub const errors = @import("errors.zig");
pub const auth = @import("auth.zig");
pub const cli = @import("cli.zig");
pub const log = @import("log.zig");
pub const live = @import("live.zig");
pub const model_text = @import("model_text.zig");
pub const hf_text = @import("hf_text.zig");
pub const listener = @import("listener.zig");
pub const listen_fd = @import("listen_fd.zig");
pub const server = @import("server.zig");
pub const serve = @import("serve.zig");
pub const ServerGpa = @import("server_gpa.zig").ServerGpa;
pub const idle_unload = @import("idle_unload.zig");
pub const hub = @import("hub.zig");
pub const tfimage_loader = @import("tfimage_loader.zig");
pub const oecp = @import("oecp.zig");
pub const tool_specs = @import("tool_specs.zig");
pub const Server = server.Server;
pub const Config = server.Config;

test {
    _ = @import("request_hardening_test.zig");
    _ = @import("precog_param.zig");
    _ = @import("responses_tool_thinking_test.zig");
    _ = @import("imprint_forget_test.zig");
    _ = @import("session_park_live_test.zig");
    _ = @import("draft_hint_test.zig");
    _ = @import("cache_flush.zig");
    _ = @import("cache_handle.zig");
    _ = @import("cache_touch.zig");
    _ = @import("qwen4_release_assets_test.zig");
    _ = @import("qwen4_release_assets.zig");
    _ = @import("cli_video_test.zig");
    _ = @import("keyless_destructive_test.zig");
    _ = @import("workspace_test.zig");
    _ = @import("drafter_test.zig");
    _ = @import("fitq_drafter_test.zig");
    _ = @import("media_job.zig");
    _ = @import("media_job_routes.zig");
    _ = @import("media_job_routes_test.zig");
    _ = @import("startup_receipt.zig");
    _ = @import("boot_trace.zig");
    _ = @import("kimi_prompt_test.zig");
    _ = @import("kimi_text_test.zig");
    _ = @import("kimi_reply_test.zig");
    _ = @import("kimi_stream_test.zig");
    _ = @import("kimi_http_test.zig");
    _ = @import("inkling2_chat_test.zig");
    _ = @import("inkling2_call_ids_test.zig");
    _ = @import("inkling2_template_override_test.zig");
    _ = @import("inkling2_tool_only_test.zig");
    _ = @import("inkling2_reply_test.zig");
    _ = @import("inkling2_boundary_test.zig");
    _ = @import("inkling2_utf8_test.zig");
    _ = @import("inkling2_required_test.zig");
    _ = @import("inkling2_stop_bytes_test.zig");
    _ = @import("profile_line.zig");
    _ = @import("auth_scope_test.zig");
    _ = @import("family_sampling.zig");
    _ = @import("auth_scope_http_test.zig");
    _ = @import("router_caller_test.zig");
    _ = @import("file_acl.zig");
    _ = @import("page_headers_test.zig");
    _ = @import("request_id.zig");
    _ = @import("request_id_test.zig");
    _ = @import("responses_count_test.zig");
    _ = @import("admission_cli.zig");
    _ = @import("serve_capacity.zig");
    _ = @import("connection_cli.zig");
    _ = @import("vision_limits_cli.zig");
    _ = @import("images_limits_test.zig");
    _ = @import("images_limits_routes_test.zig");
    _ = @import("request_admission_test.zig");
    _ = @import("request_admission_http_test.zig");
    _ = @import("vision_markers_test.zig");
    _ = @import("embedding_protocol_test.zig");
    _ = @import("embedding_service_test.zig");
    _ = @import("readout_service_test.zig");
    _ = @import("http_limits_test.zig");
    _ = @import("http_deadline_test.zig");
    _ = @import("speech_metadata_test.zig");
    _ = @import("env_defaults_test.zig");
    _ = @import("done_times_test.zig");
    _ = @import("unread_test.zig");
    _ = @import("drain_test.zig");
    _ = @import("model_switch.zig");
    _ = @import("sioq_switch_test.zig");
    _ = @import("model_switch_http_test.zig");
    _ = @import("model_switch_diagnostics_test.zig");
    _ = @import("keepalive_test.zig");
    _ = @import("keepalive_delta.zig");
    _ = @import("request_deadline_test.zig");
    _ = @import("request_deadline_http_test.zig");
    _ = @import("gpu_turn.zig");
    _ = @import("idle_unload.zig");
    _ = @import("idle_unload_test.zig");
    _ = @import("wait_reason_test.zig");
    _ = @import("wait_reason_ledger_test.zig");
    _ = @import("name_priority_http_test.zig");
    _ = @import("ws_frame.zig");
    _ = @import("ws_upgrade.zig");
    _ = @import("ws_cache.zig");
    _ = @import("responses_ws_read.zig");
    _ = @import("responses_ws_events.zig");
    _ = @import("responses_ws_turn.zig");
    _ = @import("responses_ws_test.zig");
    _ = @import("realtime_voice_test.zig");
    _ = @import("tfimage_loader.zig");
    @import("std").testing.refAllDecls(@This());
    _ = @import("json");
    _ = @import("std_options.zig");
    _ = @import("fields.zig");
    _ = @import("reply_code.zig");
    _ = @import("reply_text.zig");
    _ = @import("reply_stops.zig");
    _ = @import("reply_incremental_test.zig");
    _ = @import("fast_sse/detok_test.zig");
    _ = @import("fast_sse/frame_test.zig");
    _ = @import("fast_sse/stream_test.zig");
    _ = @import("recipient_reply_test.zig");
    _ = @import("recipient_recovery_test.zig");
    _ = @import("recipient_cut_test.zig");
    _ = @import("recipient_grammar_test.zig");
    _ = @import("recipient_thinking_test.zig");
    _ = @import("recipient_logprobs_test.zig");
    _ = @import("muse_schema_test.zig");
    _ = @import("tool_parse.zig");
    _ = @import("tool_protocol_security_test.zig");
    _ = @import("tool_parse_bounds_test.zig");
    _ = @import("tool_json_close.zig");
    _ = @import("tool_lfm2.zig");
    _ = @import("tool_mistral.zig");
    _ = @import("tool_lfm2_stream_test.zig");
    _ = @import("tool_minimax.zig");
    _ = @import("tool_minimax_route_test.zig");
    _ = @import("tool_stream.zig");
    _ = @import("tool_params.zig");
    _ = @import("tool_grammar.zig");
    _ = @import("tool_grammar_hy4_test.zig");
    _ = @import("tool_grammar_lfm2.zig");
    _ = @import("tool_grammar_lfm2_test.zig");
    _ = @import("tool_required_test.zig");
    _ = @import("drafted_grammar_fuzz_test.zig");
    _ = @import("tool_choice_early_test.zig");
    _ = @import("tool_think_test.zig");
    _ = @import("structure_field_test.zig");
    _ = @import("grammar.zig");
    _ = @import("grammar_compile_test.zig");
    _ = @import("structural_tag.zig");
    _ = @import("cache_salt.zig");
    _ = @import("cache_salt_test.zig");
    _ = @import("wsp_fields.zig");
    _ = @import("wsp_route_test.zig");
    _ = @import("share_served_test.zig");
    _ = @import("pyrepr.zig");
    _ = @import("metrics.zig");
    _ = @import("load_metrics.zig");
    _ = @import("http_conn.zig");
    _ = @import("auth.zig");
    _ = @import("cli.zig");
    _ = @import("cli_test.zig");
    _ = @import("oom_score_cli_test.zig");
    _ = @import("moe_topk_cli_test.zig");
    _ = @import("cli_spill_age_test.zig");
    _ = @import("cli_gpu_flags.zig");
    _ = @import("cli_dsv41.zig");
    _ = @import("cli_profile_test.zig");
    _ = @import("compact_at_cli_test.zig");
    _ = @import("handover_cli_test.zig");
    _ = @import("handover_http_test.zig");
    _ = @import("toml_flat_test.zig");
    _ = @import("cli_config_test.zig");
    _ = @import("cli_backend_test.zig");
    _ = @import("cli_loop_cd_test.zig");
    _ = @import("record_lens_cli_test.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("router/router_test.zig"); // spawns /bin/sh children
    _ = @import("unix_socket_cli_test.zig");
    _ = @import("listen_fd_test.zig");
    _ = @import("effort_cli_audit_test.zig");
    _ = @import("live.zig");
    _ = @import("listener.zig");
    _ = @import("hub.zig");
    _ = @import("chunk_plan.zig");
    _ = @import("status_routes.zig");
    _ = @import("models_input_types_test.zig");
    _ = @import("models_id_test.zig");
    _ = @import("request_limits.zig");
    _ = @import("request_limits_test.zig");
    _ = @import("speech.zig");
    _ = @import("speech_encode.zig");
    _ = @import("speech_encode_page_test.zig");
    _ = @import("zonos_textnorm.zig");
    _ = @import("zonos_textnorm_test.zig");
    _ = @import("zonos_steer.zig");
    _ = @import("zonos_laci.zig");
    _ = @import("zonos_short.zig");
    _ = @import("zonos_tokens.zig");
    _ = @import("images_generations.zig");
    _ = @import("images_edits.zig");
    _ = @import("video_jobs.zig");
    _ = @import("videos_generations.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("videos_generations_test.zig"); // over a Unix socket pair
    _ = @import("video_jobs_test.zig"); // the same fake engine, no sockets
    if (comptime @import("builtin").os.tag != .windows) _ = @import("videos_auth_test.zig"); // real auth over sockets
    if (comptime @import("builtin").os.tag != .windows) _ = @import("images_batch_test.zig"); // uses a socketpair test
    if (comptime @import("builtin").os.tag != .windows) _ = @import("images_progress_test.zig"); // the same
    if (comptime @import("builtin").os.tag != .windows) _ = @import("images_sequence_progress_test.zig"); // the same
    _ = @import("drama_cfg.zig");
    _ = @import("hc_cascade_cli.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_cfg_test.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_stream_test.zig"); // over a Unix socket pair
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_tempo_http_test.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_zonos_tempo_http_test.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("images_generations_test.zig"); // over a Unix socket pair
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_lane_release_test.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_voices_test.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_speakers_test.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_sampling_test.zig");
    _ = @import("drama_voice_tool.zig");
    _ = @import("speech_redraw.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_redraw_test.zig"); // over a Unix socket pair
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_register_test.zig"); // over a Unix socket pair
    if (comptime @import("builtin").os.tag != .windows) _ = @import("pdf_worker.zig"); // spawns /bin/sh workers
    _ = @import("drama_prompt.zig");
    _ = @import("health_test.zig");
    _ = @import("health_quiesce_test.zig");
    _ = @import("clef_encode_test.zig");
    _ = @import("clef_tokens_test.zig");
    _ = @import("clef_answer_test.zig");
    _ = @import("clef_systemone_test.zig");
    _ = @import("memory_routes.zig");
    _ = @import("process_memory.zig");
    _ = @import("process_energy.zig");
    _ = @import("process_resident.zig");
    _ = @import("log.zig");
    _ = @import("log_test.zig");
    _ = @import("request_log.zig");
    _ = @import("request_log_replies_test.zig");
    _ = @import("request_log_pdf_test.zig");
    _ = @import("request_journal_test.zig");
    _ = @import("messages.zig");
    _ = @import("deferred_tools.zig");
    _ = @import("deferred_tools_test.zig");
    _ = @import("pdf.zig");
    _ = @import("pdf_flags_test.zig");
    _ = @import("pdf_measure_test.zig");
    _ = @import("jpeg_out.zig");
    _ = @import("images.zig");
    _ = @import("image_cache.zig");
    _ = @import("audio.zig");
    _ = @import("images_video_marker_test.zig");
    _ = @import("handoff_param.zig");
    _ = @import("chat_ocr_test.zig");
    _ = @import("memory_off_test.zig");
    _ = @import("slide_memory_honest_test.zig");
    _ = @import("slide_access_test.zig");
    _ = @import("image_key.zig");
    _ = @import("image_pieces.zig");
    _ = @import("image_reuse_test.zig");
    _ = @import("image_share_test.zig");
    _ = @import("media_fetch.zig");
    _ = @import("videos.zig");
    _ = @import("stream_preflight_test.zig");
    _ = @import("parallel_tool_order_test.zig");
    _ = @import("stream_context_http_test.zig");
    _ = @import("ids.zig");
    _ = @import("tool_call_ids_test.zig");
    _ = @import("tool_id_key.zig");
    _ = @import("engine_refusal_test.zig");
    _ = @import("stream_dsml_test.zig");
    _ = @import("tool_nonfinite_text_test.zig");
    _ = @import("tool_schema_names_test.zig");
    _ = @import("tool_cut_test.zig");
    _ = @import("tool_finish_test.zig");
    _ = @import("tool_finish_routes_test.zig");
    _ = @import("tool_args_close.zig");
    _ = @import("tool_json_cut.zig");
    _ = @import("tool_json_cut_routes_test.zig");
    _ = @import("tool_glm_stream_test.zig");
    _ = @import("tool_glm_commit_test.zig");
    _ = @import("tool_prose_closer_http_test.zig");
    _ = @import("tool_quoted_openers_http_test.zig");
    _ = @import("tool_quoted_openers_test.zig");
    _ = @import("tool_span_close_test.zig");
    _ = @import("tool_glm_messages_test.zig");
    _ = @import("tool_dsml_stream_test.zig");
    _ = @import("tool_dsml_reply_test.zig");
    _ = @import("tool_dsml_messages_test.zig");
    _ = @import("tool_single_stream_test.zig");
    _ = @import("logprobs_test.zig");
    _ = @import("logprob_parts_test.zig");
    _ = @import("completion_echo_test.zig");
    _ = @import("kept_probs.zig");
    _ = @import("limit_pins_test.zig");
    _ = @import("flag_deps_test.zig");
    _ = @import("think_split_test.zig");
    _ = @import("reasoning_recovered_test.zig");
    _ = @import("stream_scan_text.zig");
    _ = @import("stream_scan_bench.zig");
    _ = @import("stream_memory_wire_test.zig");
    _ = @import("warm_reasoning_test.zig");
    _ = @import("warm_prefix_test.zig");
    _ = @import("ling_reply_test.zig");
    _ = @import("warm_hidden_tools_test.zig");
    _ = @import("warm_structured_test.zig");
    _ = @import("warm_tool_turn_test.zig");
    _ = @import("stream_scan_stages.zig");
    _ = @import("think_tool_tail_test.zig");
    _ = @import("deepseek_reply_test.zig");
    _ = @import("thinking_reserve_test.zig");
    _ = @import("loop_stop_test.zig");
    _ = @import("late_system_test.zig");
    _ = @import("tool_prose_code_http_test.zig");
    _ = @import("compact.zig");
    _ = @import("compact_test.zig");
    _ = @import("rewind_cuts_test.zig");
    _ = @import("private_files_test.zig");
    _ = @import("compact_auto_test.zig");
    _ = @import("request_log.zig");
    _ = @import("completion_prompt_test.zig");
    _ = @import("completion_fim_test.zig");
    _ = @import("cancel_ids.zig");
    _ = @import("cancel_route_test.zig");
    _ = @import("prompt_list_test.zig");
    _ = @import("hf_eos_http_test.zig");
    _ = @import("eos_phase.zig");
    _ = @import("token_stream_test.zig");
    _ = @import("prompt_progress.zig");
    _ = @import("prompt_progress_test.zig");
    _ = @import("reply_gpu_seconds_test.zig");
    _ = @import("spark_wire.zig");
    _ = @import("spark_wire_test.zig");
    _ = @import("server_init_test.zig");
    _ = @import("connection_arena_test.zig");
    _ = @import("decisions.zig");
    _ = @import("decisions_test.zig");
    _ = @import("systemone.zig");
    _ = @import("systemone_test.zig");
    _ = @import("nemotron_systemone.zig");
    _ = @import("nemotron_prompt.zig");
    _ = @import("rerank_test.zig");
    _ = @import("score_routes_test.zig");
    _ = @import("rerank_ids_test.zig");
    _ = @import("rerank_cut_test.zig");
    _ = @import("rerank_decide_test.zig");
    _ = @import("slide_context_test.zig");
    // both run over Unix socket pairs
    if (comptime @import("builtin").os.tag != .windows) {
        _ = @import("slide_stream_test.zig");
        _ = @import("slide_save_stream_test.zig");
    }
    _ = @import("slide_writer_test.zig");
    _ = @import("slide.zig");
    _ = @import("myelin.zig");
    _ = @import("slide_cli.zig");
    _ = @import("slide_audit.zig");
    _ = @import("slide_audit_cli.zig");
    _ = @import("slide_audit_probes.zig");
    _ = @import("slide_audit_test.zig");
    _ = @import("slide_audit_endpoint_test.zig");
    _ = @import("slide_key.zig");
    _ = @import("slide_graph.zig");
    _ = @import("slide_graph_delete.zig");
    _ = @import("slide_graph_test.zig");
    _ = @import("slide_recheck.zig");
    _ = @import("slide_model.zig");
    _ = @import("slide_lesson.zig");
    _ = @import("slide_words.zig");
    _ = @import("slide_found.zig");
    _ = @import("slide_untold.zig");
    _ = @import("slide_replace.zig");
    _ = @import("slide_answers.zig");
    _ = @import("slide_recheck.zig");
    _ = @import("slide_forget.zig");
    _ = @import("slide_forget_test.zig");
    _ = @import("slide_write_cause_test.zig");
    _ = @import("slide_forget_many_test.zig");
    _ = @import("slide_supplied.zig");
    _ = @import("slide_questions_test.zig");
    _ = @import("slide_teacher_test.zig");
    _ = @import("slide_learn_path_test.zig");
    _ = @import("slide_metrics_test.zig");
    _ = @import("slide_metrics_off_test.zig");
    _ = @import("cli_slide_drift_test.zig");
    _ = @import("cli_variant_test.zig");
    _ = @import("myelin_test.zig");
    _ = @import("myelin_hive_route_test.zig");
    _ = @import("myelin_hive_console_test.zig");
    _ = @import("slide_whom.zig");
    _ = @import("slide_subject.zig");
    _ = @import("slide_span.zig");
    _ = @import("slide_route.zig");
    _ = @import("slide_side.zig");
    _ = @import("slide_take.zig");
    _ = @import("slide_teacher.zig");
    _ = @import("slide_pick.zig");
    _ = @import("slide_context.zig");
    _ = @import("slide_talks.zig");
    _ = @import("startup.zig");
    _ = @import("responses_include_test.zig");
    _ = @import("responses_background.zig");
    _ = @import("responses_background_test.zig");
    _ = @import("message_starts_test.zig");
    _ = @import("message_starts_proof_test.zig");
    _ = @import("message_starts_resume_test.zig");
    _ = @import("reasoning_anchor_resume_test.zig");
    _ = @import("message_marks_test.zig");
    _ = @import("ernie5_5_chat_test.zig");
    _ = @import("hf_marks.zig");
    _ = @import("tool_ernie.zig");
    _ = @import("responses_namespace_translate_test.zig");
    _ = @import("responses_namespace_output_test.zig");
    _ = @import("responses_store.zig");
    _ = @import("responses_durable.zig");
    _ = @import("responses_render.zig");
    _ = @import("responses_owner_test.zig");
    _ = @import("responses_owner_socket_test.zig");
    _ = @import("cortheon/cortheon.zig");
    _ = @import("cortheon/cortheon_test.zig");
    _ = @import("cortheon/research.zig");
    _ = @import("cortheon/program.zig");
    _ = @import("recall_routes.zig");
    // the benchmark command's serve child runs under POSIX signals and waits; Windows refuses the command
    if (comptime @import("builtin").os.tag != .windows) {
        _ = @import("benchmark_suite.zig");
        _ = @import("benchmark_check.zig");
        _ = @import("benchmark_receipt_test.zig");
        _ = @import("benchmark_group_test.zig");
        _ = @import("benchmark_stop_test.zig");
        _ = @import("lane_stall_exit_test.zig");
        _ = @import("benchmark_sse_test.zig");
        _ = @import("benchmark_stream_test.zig");
        _ = @import("chat_cli_key_test.zig");
        _ = @import("benchmark_server_test.zig");
        _ = @import("benchmark_server_log_test.zig");
        _ = @import("benchmark_log.zig");
        _ = @import("benchmark_facts_test.zig");
        _ = @import("benchmark_rocm_test.zig");
        _ = @import("benchmark_manifest.zig");
        _ = @import("benchmark_drafts.zig");
        _ = @import("benchmark_upload.zig");
        _ = @import("benchmark_upload_test.zig");
        _ = @import("benchmark_args.zig");
        _ = @import("benchmark_cli_test.zig");
        _ = @import("benchmark_run_test.zig");
        _ = @import("benchmark_early_test.zig");
        _ = @import("benchmark_publication_test.zig");
        _ = @import("benchmark_chat_only_test.zig");
        _ = @import("benchmark_config_test.zig");
    }
}

test {
    _ = @import("chat_cli_args.zig");
    _ = @import("chat_cli_history.zig");
    _ = @import("chat_cli_reply.zig");
    _ = @import("chat_cli_turn.zig");
    // the chat's own serve child and its runs against fakes use POSIX signals and processes, as the benchmark's do
    if (comptime @import("builtin").os.tag != .windows) {
        _ = @import("chat_cli_child.zig");
        _ = @import("chat_cli_test.zig");
        _ = @import("chat_cli_sanitization_test.zig");
        _ = @import("chat_cli_legacy_keys_test.zig");
        _ = @import("chat_cli_serialization_test.zig");
    }
}

test {
    _ = @import("slide_retention_test.zig");
    _ = @import("slide_shrink_test.zig");
    _ = @import("slide_correction_test.zig");
    _ = @import("benchmark_form_factor_test.zig");
    _ = @import("cache_why_test.zig");
}

test {
    _ = @import("slide_save_failure_test.zig");
}

test {
    _ = @import("slide_subject_guard_test.zig");
    _ = @import("server_recovery_test.zig");
}

test {
    _ = @import("cortheon/gate_test.zig");
    _ = @import("cortheon/gate_http_test.zig");
}

test {
    _ = @import("control_tokens_http_test.zig");
    _ = @import("request_provenance_test.zig");
    _ = @import("quoted_markers_test.zig");
    _ = @import("request_cost_test.zig");
    _ = @import("prompt_tool_turn_test.zig");
    _ = @import("tool_conformance_test.zig");
}

test {
    _ = @import("models_idle_audit_test.zig");
    _ = @import("stop_bytes_test.zig");
    _ = @import("http_body_oom_test.zig");
    _ = @import("slide_graph_lease_test.zig");
    _ = @import("audit_api_regressions_test.zig");
    _ = @import("penalty_request_test.zig");
    _ = @import("choices_test.zig");
    _ = @import("cors_test.zig");
    _ = @import("lane_stall_test.zig");
    _ = @import("deepseek_fixture_test.zig");
    _ = @import("uocr_chat_test.zig");
}

test {
    _ = @import("request_starts_turns_test.zig");
    _ = @import("prompt_memo_test.zig");
    _ = @import("prompt_memo_snapshot_test.zig");
    _ = @import("glm_warm_cuts_test.zig");
    _ = @import("thinking_request_test.zig");
    _ = @import("reasoning_effort_auto_test.zig");
    _ = @import("multipart_test.zig");
    _ = @import("query_test.zig");
    _ = @import("voice_cli.zig");
    _ = @import("drama_voice_store.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_voice_http_test.zig"); // over a Unix socket pair
    _ = @import("audio_out.zig");
    _ = @import("flac.zig");
    if (comptime @import("builtin").os.tag != .windows) _ = @import("speech_format_http_test.zig"); // over a Unix socket pair
    _ = @import("prefill.zig");
    _ = @import("prefill_test.zig");
    _ = @import("speech_cli.zig");
    _ = @import("speech_tempo.zig");
    _ = @import("grafana_dashboard_test.zig");
    _ = @import("ocr/types_test.zig");
    _ = @import("ocr/geometry_test.zig");
    _ = @import("ocr/markdown_test.zig");
    _ = @import("ocr/lines_test.zig");
    _ = @import("ocr/budget_test.zig");
    _ = @import("ocr/draw_test.zig");
    _ = @import("ocr/page_markdown_test.zig");
    _ = @import("ocr/mistral_test.zig");
    _ = @import("ocr/mistral_sdk_test.zig");
    _ = @import("ocr/run_test.zig");
    _ = @import("ocr/run_pdf_test.zig");
    _ = @import("ocr/route_test.zig");
    _ = @import("ocr/size_test.zig");
    _ = @import("ocr/doctr_test.zig");
    _ = @import("ocr/liteparse_test.zig");
    _ = @import("ocr/paddlex_test.zig");
    _ = @import("ocr/prompt_ids_test.zig");
    _ = @import("ollama_e2e_test.zig");
    _ = @import("ollama_tool_calls_property_test.zig");
    _ = @import("ollama_log_test.zig");
    _ = @import("open_connections_route_test.zig");
}

test {
    _ = @import("witness_test.zig");
    _ = @import("witness_http_test.zig");
    _ = @import("witness_race_test.zig");
    _ = @import("witness_reply_test.zig");
    _ = @import("confidential_test.zig");
    _ = @import("confidential_output_test.zig");
    _ = @import("confidential_frames_test.zig");
    _ = @import("confidential_libraries_test.zig");
    _ = @import("slide_policy_test.zig");
}

test {
    _ = @import("slide_pin_cli.zig");
    _ = @import("slide_usage_live_test.zig");
    _ = @import("copy_codec.zig");
    _ = @import("tool_boilerplate_draft_test.zig");
    _ = @import("anthropic_tool_controls_test.zig");
    _ = @import("tool_loop_guard_test.zig");
}

test {
    _ = @import("responses_strict_compat_test.zig");
    _ = @import("responses_strict_test.zig");
    _ = @import("clamp_max_tokens_test.zig");
    _ = @import("sleep_wake_wiring_test.zig");
    _ = @import("stream_tool_endpoint_test.zig");
    _ = @import("stream_tool_wire_test.zig");
    _ = @import("stream_tool_order_test.zig");
    _ = @import("stream_tool_capability_test.zig");
    _ = @import("stream_tool_schema_test.zig");
    _ = @import("speech_edit.zig");
    _ = @import("responses_translate.zig");
    _ = @import("tool_schema.zig");
    _ = @import("mode_sampling_developer_test.zig");
    _ = @import("images_edits_test.zig");
    _ = @import("oecp_test.zig");
    _ = @import("server_gpa.zig");
    _ = @import("gguf_serve_test.zig");
    _ = @import("unread_body_test.zig");
    _ = @import("session_gate_test.zig");
    _ = @import("session_json.zig");
    _ = @import("session_files.zig");
}
