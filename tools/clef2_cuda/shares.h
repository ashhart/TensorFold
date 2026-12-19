// Rank shares of a Clef-2 record's rows in plain C, so the library, its contract runner and host tests run one copy.
#pragma once
#ifndef CLEF_SHARES_API
#define CLEF_SHARES_API static inline
#endif

// A query tile's cost when four ranks cut the queries: its visible keys (QSA reads at most 2,048) plus a fixed 64.
CLEF_SHARES_API long clef_tile_cost(int tile_end) {
    return (tile_end * 16 < 2048 ? tile_end * 16 : 2048) + 64;
}

// Where four ranks cut a KV group's query rows so both parts cost about the same: a multiple of 16 in [0, n].
CLEF_SHARES_API int clef_flash_cut(int n) {
    const int tiles = (n + 15) / 16, whole = n / 16 * 16;
    long total = 0, tail = 0;
    for (int t = 1; t <= tiles; ++t) total += clef_tile_cost(t);
    int t = tiles;
    while (t > 0 && 2 * (tail + clef_tile_cost(t)) <= total) tail += clef_tile_cost(t--);
    return t * 16 < whole ? t * 16 : whole;
}

// Token split: rank `rank` owns rows [*row, *row + *rows) of `*shard` a rank; 1 when every rank owns four or more.
CLEF_SHARES_API int clef_token_shard(int n, int rank, int world, int* shard, int* row, int* rows) {
    *shard = (n + world - 1) / world;
    *row = rank * *shard;
    const int left = n - *row;
    *rows = left < 0 ? 0 : left < *shard ? left : *shard;
    return world > 1 && n - (world - 1) * *shard >= 4;
}

// Fast attention's rank share: KV group rank % 2, query rows [*lo, *hi); at four ranks, ranks 0 and 1 start at the cut.
CLEF_SHARES_API void clef_query_share(int n, int rank, int world, int* lo, int* hi) {
    const int cut = world == 4 ? clef_flash_cut(n) : 0;
    *lo = world == 4 && rank < 2 ? cut : 0;
    *hi = world == 4 && rank >= 2 ? cut : n;
}
