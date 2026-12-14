# Composition pilot GenEval supplement

Independent composition-pilot supplement using upstream GenEval scoring on a 64-prompt slice. The slice covers four of the six tags in the 553-prompt classic benchmark.

Category scores are fractions of correct images across all four draws. Macro averages the four category scores equally.

C−B pairs the same prompt index and draw within each training seed. The descriptive C−B weights seeds 451 and 452 equally.

The SHA-256 of `protocol.json` is `d3db9d297101615b84824d1ea367bccdd40ec86516644ce504acccef14aec938`. `results.json` records the trained checkpoint hashes verified against `audit.json`, alongside the input, index and score hashes.
