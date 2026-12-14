# EC-FLUX composition pilot

Input root `@PILOT@`.

**Complete** · 8/8 final checkpoints · 16/16 evaluations pass local checks · 0 missing inputs.

**A** Pure Pexels, GT-RF · **B** 20% first teacher images mixed with Pexels, GT-RF · **C** 20% verified teacher images mixed with Pexels, GT-RF · **V** Pure Pexels, 4B vel-only

C is an operational detector/VQA proxy. Official GenEval and human judgments require separate evaluation. The target_only_v2 counting policy checks requested labels only and cannot establish that other objects are absent. H is mean HPS on held-out Pexels prompts.

Within each training seed, average the two paired generation-seed differences for each prompt. Resample these prompt differences with replacement within each category at its observed size for percentile 95% intervals. C gives each of the four categories equal weight. H uses a separate Pexels prompt stratum. Intervals are conditional on the saved training run pair and generation seeds. Pooled values are descriptive means of the two training-seed estimates. There are two training replicates per arm.

Composition prompt inventory `@PILOT@/prompts/eval_256.jsonl`.
Pexels prompt inventory `@PILOT@/data/hps_holdout.jsonl`.

## Paired contrasts

| Contrast | Training seed | ΔC [95%] | ΔH [95%] | ΔCounting | ΔPosition | ΔBinding | ΔMulti-object |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **C-B** (primary) | 451 | +0.0039 [-0.0273, +0.0352] | +0.0006 [+0.0001, +0.0012] | +0.0156 | +0.0078 | -0.0156 | +0.0078 |
| **C-B** (primary) | 452 | -0.0156 [-0.0449, +0.0137] | +0.0012 [+0.0006, +0.0017] | -0.0469 | -0.0469 | +0.0078 | +0.0234 |
| **C-B** (primary) | Pooled descriptive | -0.0059 | +0.0009 | -0.0156 | -0.0195 | -0.0039 | +0.0156 |
| B-A | 451 | +0.0977 [+0.0547, +0.1406] | -0.0014 [-0.0025, -0.0003] | +0.1328 | +0.1328 | +0.0938 | +0.0312 |
| B-A | 452 | +0.0879 [+0.0468, +0.1289] | -0.0012 [-0.0023, -0.0001] | +0.2109 | +0.1094 | -0.0078 | +0.0391 |
| B-A | Pooled descriptive | +0.0928 | -0.0013 | +0.1719 | +0.1211 | +0.0430 | +0.0352 |
| C-A | 451 | +0.1016 [+0.0605, +0.1426] | -0.0008 [-0.0019, +0.0004] | +0.1484 | +0.1406 | +0.0781 | +0.0391 |
| C-A | 452 | +0.0723 [+0.0312, +0.1133] | -0.0000 [-0.0011, +0.0011] | +0.1641 | +0.0625 | +0.0000 | +0.0625 |
| C-A | Pooled descriptive | +0.0869 | -0.0004 | +0.1562 | +0.1016 | +0.0391 | +0.0508 |
| V-A | 451 | +0.0410 [+0.0078, +0.0742] | +0.0021 [+0.0008, +0.0033] | +0.0938 | +0.0469 | +0.0391 | -0.0156 |
| V-A | 452 | +0.0098 [-0.0234, +0.0410] | +0.0014 [+0.0001, +0.0027] | +0.0391 | +0.0078 | +0.0078 | -0.0156 |
| V-A | Pooled descriptive | +0.0254 | +0.0017 | +0.0664 | +0.0273 | +0.0234 | -0.0156 |
