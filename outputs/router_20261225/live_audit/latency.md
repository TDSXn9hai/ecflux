# Live latency (ok)

Calls include failed attempts. Latency uses successful requests only, in seconds. Stage and route statistics include only requests using that stage or route. CUDA event time overlaps cloud generation.

## Policies

| policy_id | n | successes | failures | failure_rate | edge_calls | hps_calls | direct_cloud_calls | cascade_cloud_calls | cloud_calls | cloud_call_rate | cloud_gpu_s | avg_latency_s | p50_latency_s | p95_latency_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| edge | 384 | 384 | 0 | 0.000000 | 384 | 0 | 0 | 0 | 0 | 0.000000 | 0 | 2.003119 | 2.003061 | 2.004973 |
| cloud | 384 | 384 | 0 | 0.000000 | 0 | 0 | 384 | 0 | 384 | 1.000000 | 2049.392900 | 5.337112 | 5.336253 | 5.340894 |
| direct | 384 | 384 | 0 | 0.000000 | 260 | 0 | 124 | 0 | 124 | 0.322917 | 664.667150 | 3.128028 | 2.005388 | 5.414460 |
| cascade | 384 | 384 | 0 | 0.000000 | 372 | 364 | 12 | 113 | 125 | 0.325521 | 675.121931 | 3.732524 | 2.036435 | 7.386394 |
| random-124-0 | 384 | 384 | 0 | 0.000000 | 260 | 0 | 124 | 0 | 124 | 0.322917 | 666.041098 | 3.111157 | 2.004618 | 5.323455 |
| random-125-0 | 384 | 384 | 0 | 0.000000 | 259 | 0 | 125 | 0 | 125 | 0.325521 | 666.567287 | 3.108308 | 2.006788 | 5.317759 |

## Conditional latency

| policy_id | condition | n | mean_s | p50_s | p95_s |
| --- | --- | --- | --- | --- | --- |
| edge | edge_encode_s | 384 | 0.041802 | 0.041629 | 0.042401 |
| edge | router_s | 0 | - | - | - |
| edge | edge_generate_s | 384 | 1.961254 | 1.961280 | 1.963138 |
| edge | hps_s | 0 | - | - | - |
| edge | cloud_generate_s | 0 | - | - | - |
| edge | cloud_gpu_s | 0 | - | - | - |
| edge | edge | 384 | 2.003119 | 2.003061 | 2.004973 |
| cloud | edge_encode_s | 0 | - | - | - |
| cloud | router_s | 0 | - | - | - |
| cloud | edge_generate_s | 0 | - | - | - |
| cloud | hps_s | 0 | - | - | - |
| cloud | cloud_generate_s | 384 | 5.337021 | 5.336167 | 5.340803 |
| cloud | cloud_gpu_s | 384 | 5.336961 | 5.336110 | 5.340742 |
| cloud | cloud | 384 | 5.337112 | 5.336253 | 5.340894 |
| direct | edge_encode_s | 384 | 0.052333 | 0.041881 | 0.095203 |
| direct | router_s | 384 | 0.001353 | 0.000890 | 0.003291 |
| direct | edge_generate_s | 260 | 1.983894 | 1.961704 | 1.963899 |
| direct | hps_s | 0 | - | - | - |
| direct | cloud_generate_s | 124 | 5.360277 | 5.306685 | 5.657727 |
| direct | cloud_gpu_s | 124 | 5.360219 | 5.306626 | 5.657666 |
| direct | edge | 260 | 2.028305 | 2.004471 | 2.008327 |
| direct | cloud | 124 | 5.433899 | 5.398464 | 5.707235 |
| cascade | edge_encode_s | 384 | 0.045072 | 0.041584 | 0.050581 |
| cascade | router_s | 384 | 0.000985 | 0.000841 | 0.001700 |
| cascade | edge_generate_s | 372 | 1.957144 | 1.955615 | 1.978302 |
| cascade | hps_s | 364 | 0.033897 | 0.033627 | 0.035505 |
| cascade | cloud_generate_s | 125 | 5.401026 | 5.316786 | 5.915802 |
| cascade | cloud_gpu_s | 125 | 5.400975 | 5.316728 | 5.915749 |
| cascade | cascade_edge | 251 | 2.034718 | 2.031739 | 2.061621 |
| cascade | cascade_cloud | 113 | 7.451867 | 7.362908 | 7.970109 |
| cascade | edge | 8 | 2.001178 | 1.999513 | 2.010871 |
| cascade | cloud | 12 | 5.375372 | 5.382611 | 5.402502 |
| random-124-0 | edge_encode_s | 260 | 0.046305 | 0.041645 | 0.052965 |
| random-124-0 | router_s | 0 | - | - | - |
| random-124-0 | edge_generate_s | 260 | 1.986790 | 1.954058 | 1.988491 |
| random-124-0 | hps_s | 0 | - | - | - |
| random-124-0 | cloud_generate_s | 124 | 5.371351 | 5.302689 | 5.799457 |
| random-124-0 | cloud_gpu_s | 124 | 5.371299 | 5.302639 | 5.799404 |
| random-124-0 | cloud | 124 | 5.371469 | 5.302821 | 5.799585 |
| random-124-0 | edge | 260 | 2.033162 | 1.996041 | 2.040935 |
| random-125-0 | edge_encode_s | 259 | 0.046249 | 0.041613 | 0.051012 |
| random-125-0 | router_s | 0 | - | - | - |
| random-125-0 | edge_generate_s | 259 | 1.988439 | 1.952934 | 1.991699 |
| random-125-0 | hps_s | 0 | - | - | - |
| random-125-0 | cloud_generate_s | 125 | 5.332589 | 5.298022 | 5.634593 |
| random-125-0 | cloud_gpu_s | 125 | 5.332538 | 5.297975 | 5.634545 |
| random-125-0 | cloud | 125 | 5.332707 | 5.298180 | 5.634753 |
| random-125-0 | edge | 259 | 2.034756 | 1.995805 | 2.042154 |
