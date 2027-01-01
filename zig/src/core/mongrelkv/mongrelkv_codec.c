// Single C11 translation unit instantiating canonical VisorCraft/MongrelKV (<mongrelkv.h>) with zero duplicated logic.
#define MONGRELKV_IMPLEMENTATION
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include <mongrelkv.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// Report sizeof() for every shared ABI struct so Zig tests pin exact C11 layout parity against <mongrelkv.h>.
void mk_tf_abi_sizes(size_t out_sizes[15]) {
    out_sizes[0] = sizeof(mk_sha256_ctx_t);
    out_sizes[1] = sizeof(mk_mkkv_layer_view_t);
    out_sizes[2] = sizeof(mk_mkkv_page_t);
    out_sizes[3] = sizeof(mk_mkkv_layer_input_t);
    out_sizes[4] = sizeof(mk_hybrid_envelope_t);
    out_sizes[5] = sizeof(mk_mhsp_header_t);
    out_sizes[6] = sizeof(mk_mhsp_layer_row_t);
    out_sizes[7] = sizeof(mk_mhsp_layer_t);
    out_sizes[8] = sizeof(mk_mhsp_page_t);
    out_sizes[9] = sizeof(mk_chsp_header_t);
    out_sizes[10] = sizeof(mk_chsp_page_t);
    out_sizes[11] = sizeof(mk_rope_params_t);
    out_sizes[12] = sizeof(mk_manifest_t);
    out_sizes[13] = sizeof(mk_bundle_policy_t);
    out_sizes[14] = sizeof(mk_confined_bundle_t);
}

// TOCTOU-free POSIX secret-file loader: O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC, S_ISREG, owner-only 0600/0400, bounded read.
mk_status_t mk_tf_read_secret_file(
    const char *path,
    size_t max_bytes,
    uint8_t **out_data,
    size_t *out_len) {
    if (out_data != NULL) {
        *out_data = NULL;
    }
    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (path == NULL || path[0] == '\0' || out_data == NULL || out_len == NULL || max_bytes == 0u) {
        return MK_ERR_INVALID_ARG;
    }
#if defined(_WIN32) || !defined(O_NOFOLLOW) || !defined(O_NONBLOCK)
    return MK_ERR_UNSUPPORTED;
#else
    {
        int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        int fd = open(path, flags);
        if (fd < 0) {
            if (errno == ELOOP || errno == ENXIO || errno == EISDIR || errno == EACCES) {
                return MK_ERR_SECURITY;
            }
            return MK_ERR_IO;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            close(fd);
            return MK_ERR_IO;
        }
        if (!S_ISREG(st.st_mode)) {
            close(fd);
            return MK_ERR_SECURITY;
        }
        if ((st.st_mode & 0077) != 0) {
            close(fd);
            return MK_ERR_SECURITY;
        }
        if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)max_bytes) {
            close(fd);
            return MK_ERR_SIZE_LIMIT;
        }
        uint8_t *buf = (uint8_t *)malloc(max_bytes + 1u);
        if (buf == NULL) {
            close(fd);
            return MK_ERR_ALLOC;
        }
        size_t total = 0u;
        for (;;) {
            ssize_t n = read(fd, buf + total, (max_bytes + 1u) - total);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                memset(buf, 0, max_bytes + 1u);
                free(buf);
                close(fd);
                return MK_ERR_IO;
            }
            if (n == 0) {
                break;
            }
            total += (size_t)n;
            if (total > max_bytes) {
                memset(buf, 0, max_bytes + 1u);
                free(buf);
                close(fd);
                return MK_ERR_SIZE_LIMIT;
            }
        }
        close(fd);
        buf[total] = 0u;
        *out_data = buf;
        *out_len = total;
        return MK_OK;
    }
#endif
}

// Verify an operator-configured allowlist directory exists, is a directory, and is not a symlink.
mk_status_t mk_tf_check_dir_nofollow(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return MK_ERR_INVALID_ARG;
    }
#if defined(_WIN32) || !defined(O_NOFOLLOW) || !defined(O_DIRECTORY)
    return MK_ERR_UNSUPPORTED;
#else
    {
        int flags = O_RDONLY | O_NOFOLLOW | O_DIRECTORY;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        int fd = open(path, flags);
        if (fd < 0) {
            if (errno == ELOOP || errno == ENOTDIR || errno == EACCES) {
                return MK_ERR_SECURITY;
            }
            return MK_ERR_IO;
        }
        close(fd);
        return MK_OK;
    }
#endif
}

// Check if a path is an existing regular file without following a leaf symlink (returns 1 if regular, 0 otherwise).
int mk_tf_is_regular_nofollow(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return 0;
    }
#if defined(_WIN32) || !defined(O_NOFOLLOW) || !defined(O_NONBLOCK)
    return 0;
#else
    {
        int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        int fd = open(path, flags);
        if (fd < 0) {
            return 0;
        }
        struct stat st;
        int ok = (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
        close(fd);
        return ok;
    }
#endif
}

// Zero-dequant MHSP metadata parser: validates header, layer table, framing, 256 MiB cap, and tok_hist SHA-256.
mk_status_t mk_tf_mhsp_decode_metadata(
    const uint8_t *data,
    size_t len,
    mk_hybrid_envelope_t *out_env,
    mk_mhsp_header_t *out_hdr,
    size_t *out_n_rows,
    size_t *out_tok_hist_offset,
    size_t *out_tok_hist_bytes) {
    mk_hybrid_envelope_t env;
    mk_mhsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    size_t kv_bytes = 0u, kv_fp32_pair_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t expected_rows_u64 = 0u;
    size_t expected_rows = 0u;
    size_t pos = 0u;
    mk_mhsp_layer_row_t *rows = NULL;
    size_t ple_bytes = 0u, tok_hist_bytes = 0u, nextn_bytes = 0u;
    size_t body_before_tok = 0u, expected_body = 0u, expanded_body = 0u, expanded_total = 0u;
    uint64_t f3[3];
    size_t i;
    mk_status_t st;

    if (out_env != NULL) memset(out_env, 0, sizeof(*out_env));
    if (out_hdr != NULL) memset(out_hdr, 0, sizeof(*out_hdr));
    if (out_n_rows != NULL) *out_n_rows = 0u;
    if (out_tok_hist_offset != NULL) *out_tok_hist_offset = 0u;
    if (out_tok_hist_bytes != NULL) *out_tok_hist_bytes = 0u;
    if (data == NULL || out_env == NULL || out_hdr == NULL || out_n_rows == NULL ||
        out_tok_hist_offset == NULL || out_tok_hist_bytes == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len < 4u) return MK_ERR_TRUNCATED;
    if (memcmp(data, "MHSP", 4u) != 0) return MK_ERR_BAD_MAGIC;

    st = mk_hybrid_envelope_decode(data, len, &env);
    if (st != MK_OK) return st;

    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) return MK_ERR_BAD_HEADER;
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden          = mk_read_u32_le(fh + 0u);
    h.n_layers        = mk_read_u32_le(fh + 4u);
    h.n_qsa           = mk_read_u32_le(fh + 8u);
    h.n_gdn           = mk_read_u32_le(fh + 12u);
    h.n_kv_heads      = mk_read_u32_le(fh + 16u);
    h.head_dim        = mk_read_u32_le(fh + 20u);
    h.idx_hd          = mk_read_u32_le(fh + 24u);
    h.idx_kpool       = mk_read_u32_le(fh + 28u);
    h.ple_index       = mk_read_u32_le(fh + 32u);
    h.hc              = mk_read_u32_le(fh + 36u);
    h.gdn_nk          = mk_read_u32_le(fh + 40u);
    h.gdn_nv          = mk_read_u32_le(fh + 44u);
    h.gdn_dk          = mk_read_u32_le(fh + 48u);
    h.gdn_dv          = mk_read_u32_le(fh + 52u);
    h.gdn_dconv       = mk_read_u32_le(fh + 56u);
    h.ple_conv_k      = mk_read_u32_le(fh + 60u);
    h.ple_ngram       = mk_read_u32_le(fh + 64u);
    h.vocab           = mk_read_u32_le(fh + 68u);
    h.kv_type         = fh[72u];
    h.has_mtp         = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved        = fh[75u];

    st = mk_mhsp_geometry(&h, env.n_pos, &kv_bytes, &kv_fp32_pair_bytes, &ring_el,
                          &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) return st;

    if (!mk_add_u64((uint64_t)h.n_layers, (uint64_t)h.has_mtp, &expected_rows_u64) ||
        expected_rows_u64 > (uint64_t)(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        return MK_ERR_TRUNCATED;
    }
    expected_rows = (size_t)expected_rows_u64;

    rows = (mk_mhsp_layer_row_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) return MK_ERR_ALLOC;

    for (i = 0u; i < expected_rows; ++i) {
        const uint8_t *rp = payload + pos;
        rows[i].layer_id    = mk_read_u16_le(rp + 0u);
        rows[i].layer_type  = rp[2u];
        rows[i].presence    = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool      = mk_read_u32_le(rp + 8u);
        rows[i].reserved    = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&h, &rows[i], env.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
    }
    st = mk_mhsp_validate_table(&h, rows, expected_rows);
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    f3[0] = (uint64_t)ple_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ple_bytes);
    if (st == MK_OK) {
        f3[0] = (uint64_t)env.n_pos; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &tok_hist_bytes);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)nextn_el; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &nextn_bytes);
    }
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            size_t kv_pair = 0u;
            f3[0] = 2u; f3[1] = (uint64_t)kv_bytes;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &kv_pair);
            if (st != MK_OK || !mk_add_size(expected_body, kv_pair, &expected_body) ||
                !mk_add_size(expanded_body, kv_fp32_pair_bytes, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t ring_b = 0u, pooled_b = 0u;
            f3[0] = (uint64_t)ring_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ring_b);
            if (st == MK_OK) {
                f3[0] = (uint64_t)rows[i].n_pool; f3[1] = (uint64_t)h.idx_hd; f3[2] = 4u;
                st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &pooled_b);
            }
            if (st != MK_OK ||
                !mk_add_size(expected_body, ring_b, &expected_body) ||
                !mk_add_size(expected_body, pooled_b, &expected_body) ||
                !mk_add_size(expanded_body, ring_b, &expanded_body) ||
                !mk_add_size(expanded_body, pooled_b, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            size_t conv_b = 0u;
            f3[0] = (uint64_t)conv_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_b);
            if (st != MK_OK || !mk_add_size(expected_body, conv_b, &expected_body) ||
                !mk_add_size(expanded_body, conv_b, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            size_t wire_sb = 0u, fp32_sb = 0u;
            st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &wire_sb);
            if (st == MK_OK) {
                f3[0] = (uint64_t)state_el; f3[1] = 4u;
                st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &fp32_sb);
            }
            if (st != MK_OK || !mk_add_size(expected_body, wire_sb, &expected_body) ||
                !mk_add_size(expanded_body, fp32_sb, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
    }
    free(rows);

    if (!mk_add_size(expected_body, ple_bytes, &body_before_tok) ||
        !mk_add_size(body_before_tok, tok_hist_bytes, &expected_body) ||
        !mk_add_size(expected_body, nextn_bytes, &expected_body)) {
        return MK_ERR_OVERFLOW;
    }
    if (expected_body != (payload_len - pos)) {
        return (expected_body > (payload_len - pos)) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    if (!mk_add_size((size_t)env.header_bytes, expected_rows * MK_MHSP_LAYER_ROW_BYTES, &expanded_total) ||
        !mk_add_size(expanded_total, expanded_body, &expanded_total) ||
        !mk_add_size(expanded_total, ple_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, tok_hist_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, nextn_bytes, &expanded_total)) {
        return MK_ERR_OVERFLOW;
    }
    if (expanded_total > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }

    // Skip Sections 1..3 + PLE in O(1); verify tok_hist range and SHA-256 directly in wire slice.
    {
        size_t tok_payload_off = pos + body_before_tok;
        const uint8_t *tok_wire = payload + tok_payload_off;
        uint8_t tok_sha[MK_SHA256_BYTES];
        for (i = 0u; i < (size_t)env.n_pos; ++i) {
            int32_t tok = mk_read_i32_le(tok_wire + i * 4u);
            if (tok < 0 || (uint64_t)(uint32_t)tok >= (uint64_t)h.vocab) {
                return MK_ERR_BAD_HEADER;
            }
        }
        mk_sha256(tok_wire, tok_hist_bytes, tok_sha);
        if (!mk_ct_eq(tok_sha, env.prefix_token_sha256, MK_SHA256_BYTES)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
        *out_env = env;
        *out_hdr = h;
        *out_n_rows = expected_rows;
        *out_tok_hist_offset = (size_t)env.header_bytes + tok_payload_off;
        *out_tok_hist_bytes = tok_hist_bytes;
    }
    return MK_OK;
}

// Zero-dequant CHSP metadata parser: validates envelope, header, layer pattern, framing, and 256 MiB cap.
mk_status_t mk_tf_chsp_decode_metadata(
    const uint8_t *data,
    size_t len,
    mk_hybrid_envelope_t *out_env,
    mk_chsp_header_t *out_hdr) {
    mk_hybrid_envelope_t env;
    mk_chsp_header_t h;
    const uint8_t *fh;
    size_t fh_len, payload_len;
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u, attn_fp32_pair_bytes = 0u;
    size_t conv_bytes = 0u, ssm_bytes = 0u, mamba_layer_b = 0u;
    size_t total_mamba = 0u, total_attn = 0u, last_hidden_b = 0u, exp_payload = 0u;
    size_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u, exp_total_attn = 0u, exp_total = 0u;
    uint64_t f3[3];
    mk_status_t st;

    if (out_env != NULL) memset(out_env, 0, sizeof(*out_env));
    if (out_hdr != NULL) memset(out_hdr, 0, sizeof(*out_hdr));
    if (data == NULL || out_env == NULL || out_hdr == NULL) return MK_ERR_INVALID_ARG;
    if (len < 4u) return MK_ERR_TRUNCATED;
    if (memcmp(data, "CHSP", 4u) != 0) return MK_ERR_BAD_MAGIC;

    st = mk_hybrid_envelope_decode(data, len, &env);
    if (st != MK_OK) return st;

    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) return MK_ERR_TRUNCATED;
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden                = mk_read_u32_le(fh + 0u);
    h.n_mamba               = mk_read_u32_le(fh + 4u);
    h.n_attn                = mk_read_u32_le(fh + 8u);
    h.n_heads               = mk_read_u32_le(fh + 12u);
    h.n_kv_heads            = mk_read_u32_le(fh + 16u);
    h.head_dim              = mk_read_u32_le(fh + 20u);
    h.rope_dim              = mk_read_u32_le(fh + 24u);
    h.ssm_conv_kernel       = mk_read_u32_le(fh + 28u);
    h.ssm_inner_size        = mk_read_u32_le(fh + 32u);
    h.ssm_n_groups          = mk_read_u32_le(fh + 36u);
    h.ssm_state_size        = mk_read_u32_le(fh + 40u);
    h.ssm_n_heads           = mk_read_u32_le(fh + 44u);
    h.ssm_head_dim          = mk_read_u32_le(fh + 48u);
    h.kv_type               = fh[52u];
    h.last_hidden_valid     = fh[53u];
    h.position_contract_len = mk_read_u16_le(fh + 54u);
    h.layer_pattern_len     = mk_read_u16_le(fh + 56u);

    {
        size_t need_fh = MK_CHSP_FIXED_HEADER_BYTES +
                         (size_t)h.position_contract_len +
                         (size_t)h.layer_pattern_len;
        if (need_fh != fh_len) {
            return (need_fh > fh_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
        }
    }
    st = mk_chsp_validate_metadata(
        fh + MK_CHSP_FIXED_HEADER_BYTES, h.position_contract_len,
        fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len, h.layer_pattern_len,
        h.n_mamba, h.n_attn);
    if (st != MK_OK) return st;

    st = mk_chsp_geometry(&h, env.n_pos, &conv_el, &ssm_el, &attn_bytes, &attn_fp32_pair_bytes);
    if (st != MK_OK) return st;

    f3[0] = (uint64_t)conv_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_bytes);
    if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(ssm_el, env.recurrent_quant, &ssm_bytes);
    if (st == MK_OK && !mk_add_size(conv_bytes, ssm_bytes, &mamba_layer_b)) st = MK_ERR_OVERFLOW;
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_mamba; f3[1] = (uint64_t)mamba_layer_b;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_attn; f3[1] = 2u; f3[2] = (uint64_t)attn_bytes;
        st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &total_attn);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.hidden; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &last_hidden_b);
    }
    if (st != MK_OK) return st;
    if (!mk_add_size(total_mamba, total_attn, &exp_payload) ||
        !mk_add_size(exp_payload, last_hidden_b, &exp_payload)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_payload != payload_len) {
        return (exp_payload > payload_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    if (!mk_add_size(conv_el, ssm_el, &exp_mamba_el)) return MK_ERR_OVERFLOW;
    f3[0] = (uint64_t)exp_mamba_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_mamba_layer);
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_mamba; f3[1] = (uint64_t)exp_mamba_layer;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_attn; f3[1] = (uint64_t)attn_fp32_pair_bytes;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_attn);
    }
    if (st != MK_OK) return st;
    if (!mk_add_size((size_t)env.header_bytes, exp_total_mamba, &exp_total) ||
        !mk_add_size(exp_total, exp_total_attn, &exp_total) ||
        !mk_add_size(exp_total, last_hidden_b, &exp_total)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_total > MK_MAX_PAGE_BYTES) return MK_ERR_SIZE_LIMIT;

    *out_env = env;
    *out_hdr = h;
    return MK_OK;
}
