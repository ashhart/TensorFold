// TensorFold vulkan_tf bare-metal Vulkan LLM inference C ABI.
#ifndef TENSORFOLD_VULKAN_TF_H
#define TENSORFOLD_VULKAN_TF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkTfEngine VkTfEngine;

typedef struct VkTfGenOptions {
    uint32_t max_tokens;
    float temperature;
    float top_p;
    uint32_t top_k;
    float min_p;
    uint64_t seed;
    uint8_t enable_thinking;
    uint8_t use_chat_template;
    uint8_t stop_on_eos;
    uint8_t _pad;
    float repetition_penalty;
    float frequency_penalty;
    float presence_penalty;
    uint32_t _reserved;
} VkTfGenOptions;

typedef struct VkTfStats {
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
    uint32_t rounds;
    uint32_t drafts_accepted;
    uint32_t drafts_proposed;
    uint32_t cached_tokens;
    double prefill_ms;
    double decode_ms;
    double total_ms;
    double tok_per_sec;
} VkTfStats;

typedef uint8_t (*VkTfTokenCb)(
    void *user_data,
    uint32_t token_id,
    const char *utf8,
    size_t utf8_len
);

typedef uint8_t (*VkTfWaveTokenCb)(
    void *user_data,
    uint32_t stream_idx,
    uint32_t token_id,
    const char *utf8,
    size_t utf8_len
);

const char *vktf_version(void);

VkTfEngine *vktf_load(
    const char *model_dir,
    uint32_t max_context
);

VkTfEngine *vktf_load_ex(
    const char *model_dir,
    uint32_t max_context,
    int32_t device_index,
    uint8_t force_simd
);

VkTfEngine *vktf_load_full(
    const char *model_dir,
    const char *draft_dir,
    uint32_t max_context,
    int32_t device_index,
    uint8_t force_simd,
    uint8_t no_pack
);

void vktf_free(VkTfEngine *eng);
const char *vktf_device_name(VkTfEngine *eng);
const char *vktf_arch_name(VkTfEngine *eng);
uint8_t vktf_has_wmma(VkTfEngine *eng);
uint8_t vktf_is_uma(VkTfEngine *eng);
uint8_t vktf_has_ray_query(VkTfEngine *eng);
uint8_t vktf_has_vision(VkTfEngine *eng);
uint8_t vktf_has_dspark(VkTfEngine *eng);
void vktf_set_draft_depth(VkTfEngine *eng, uint32_t draft_depth);

int32_t vktf_device_info_json(
    int32_t device_index,
    char *out_buf,
    size_t out_cap
);

int32_t vktf_encode_image(
    VkTfEngine *eng,
    const char *path_or_uri,
    float *out_f32,
    size_t max_elems,
    uint32_t *out_num_tokens,
    uint32_t *out_hidden
);

int32_t vktf_generate(
    VkTfEngine *eng,
    const char *prompt_ptr,
    size_t prompt_len,
    const VkTfGenOptions *opts,
    VkTfTokenCb cb,
    void *user_data,
    VkTfStats *out_stats
);

int32_t vktf_generate_with_images(
    VkTfEngine *eng,
    const char *prompt_ptr,
    size_t prompt_len,
    const char *const *image_paths,
    uint32_t num_images,
    const VkTfGenOptions *opts,
    VkTfTokenCb cb,
    void *user_data,
    VkTfStats *out_stats
);

// Returns -7 (WaveStatsOverflow) before model mutation if out_stats is requested and u32 aggregates would overflow.
int32_t vktf_stream_parallel(
    VkTfEngine *eng,
    const char *shared_ptr,
    size_t shared_len,
    uint32_t n_streams,
    const char *const *deltas_ptrs,
    const size_t *delta_lens,
    const uint32_t *max_tokens_arr,
    const float *temps_arr,
    VkTfWaveTokenCb cb,
    void *user_data,
    VkTfStats *out_stats
);

int32_t vktf_convert(
    const char *src_dir,
    const char *dst_dir,
    uint32_t bits,
    uint32_t group_size
);

int32_t vktf_convert_tfq3(
    const char *src_dir,
    const char *dst_dir,
    uint32_t bits,
    const char *profile,
    uint32_t head_bits,
    uint8_t quantize_head
);

int32_t vktf_serve(VkTfEngine *eng, uint16_t port, const char *model_name);
int32_t vktf_serve_host(VkTfEngine *eng, const char *host, uint16_t port, const char *model_name);

#ifdef __cplusplus
}
#endif

#endif
