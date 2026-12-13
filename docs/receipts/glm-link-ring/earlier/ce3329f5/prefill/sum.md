| kind | arms | cold 4096 first token (s) | cold 32768 first token (s) | cold 65536 first token (s) |
|---|---|---|---|---|
| pg (gather) | pg1 pg2 | 2.582 (x1.000; 2.582, 2.577, 2.580, 2.590) | 18.009 (x1.000; 17.943, 18.025, 17.958, 18.109) | 35.942 (x1.000; 35.835, 35.902, 36.096, 35.938) |
| pb (bi on the links, own resources) | pb1 pb2 | 2.523 (x0.977; 2.532, 2.518, 2.524, 2.519) | 16.370 (x0.909; 16.337, 16.396, 16.340, 16.406) | 32.498 (x0.904; 32.466, 32.491, 32.504, 32.533) |
| ps (bi on the links, shared) | ps1 ps2 | 2.524 (x0.978; 2.521, 2.523, 2.532, 2.521) | 16.488 (x0.916; 16.441, 16.503, 16.473, 16.534) | 32.650 (x0.908; 32.633, 32.622, 32.651, 32.695) |

cold 4096 rep 0 token sha256 over 6 arms: 1e68ed4e3d58a51096a7feea3947f40debf1fd9246ec977eb62ab93c81823ad9
cold 32768 rep 0 token sha256 over 6 arms: e629fa6598d732768f7c726b4b621285f9c3b85303900aa912017db7617d8bdb
cold 65536 rep 0 token sha256 over 6 arms: 867eff73d9f366f8423bfd04bdba08bdba314a5db50e7e025320e8c8243bd906
cold 4096 rep 1 token sha256 over 6 arms: 4fc82b26aecb47d2868c4efbe3581732a3e7cbcc6c2efb32062c08170a05eeb8
cold 32768 rep 1 token sha256 over 6 arms: 5c17cac5569c1ab72a3f009c7608dfc49299ad8f447e4724030ea416383b04fd
cold 65536 rep 1 token sha256 over 6 arms: 1e68ed4e3d58a51096a7feea3947f40debf1fd9246ec977eb62ab93c81823ad9

| arm | rank 0's engine threads | d8s window rate (each run) | mean |
|---|---|---|---|
| pb1 | 22 | 114.67, 114.68, 118.11 | 115.82 |
| pb2 | 22 | 108.88, 116.45, 109.88 | 111.74 |
| pg1 | 16 | 116.63, 116.13, 118.17 | 116.98 |
| pg2 | 16 | 115.62, 114.66, 117.85 | 116.05 |
| ps1 | 16 | 115.88, 114.75, 116.61 | 115.75 |
| ps2 | 16 | 114.65, 117.03, 117.90 | 116.53 |
