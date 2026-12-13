#ifndef Q4_DS16_H
#define Q4_DS16_H
#ifdef __cplusplus
extern "C" {
#endif
// The caller owns one CUDA stream with serialized access. A failed operation returns -1 or null.
void *ds16_open(const char *draft_dir, void *cuda_stream);
// Additional independent KV and scratch over the same immutable weights and serialized stream.
void *ds16_fork(void *handle);
int ds16_reset(void *handle, int next_abs_pos);
// Append n=1..768 BF16 device rows with mixed [n,10240] and normalized readout [n,8192] on the owner's stream.
int ds16_absorb(void *handle, int start_pos, int n, const void *taps, const void *hc4);
// Five host IDs ending at the anchor, raw BF16 anchor and mask embeddings, and block-1 host IDs out.
int ds16_propose(void *handle, int anchor_pos, int block, const int *host_hist5,
                 const void *anchor_embed, const void *mask_embed, int *host_out);
void ds16_close(void *handle);
const char *ds16_error(void);
#ifdef __cplusplus
}
#endif
#endif
