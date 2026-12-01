# Frozen regression fixtures (trusted repository artifacts)

`history.csv`: 793 baseline rows, snapshot of bundle `3ee11f94c8dd428a93bd4cbb9e714e8a`, original temporal split 521/142/129 plus one purged boundary-crossing row. No event features, credentials or user predictions.

`evaluation/` and `refit/`: immutable original sklearn/CatBoost objects from the audited bundle. `corrected/`: already completed prior-authorized 521-row experiment; these files are NOT trained by fast tests or loaded as production. There is no new training during fixture creation.

`golden.json`: independently versioned algorithm-specific probabilities, taken from the technical audit and completed experiment. In particular corrected LR's extreme BO5 probability is preserved as an observation, NOT a claim of correctness or quality. No test requires a new algorithm to equal an old algorithm.

`temporal_matches.json`: eight synthetic histories with overlapping games, a boundary-crossing game and exact start/end ties. `spirit_furia_frame.json`: audited 16-feature pre-match vector, with missing H2H.

`sha256.json`: checksums; update only with a documented, reviewed fixture version change. Never regenerate expectations to mask a regression. Load joblib only from trusted repository files and verify this manifest. CI pins artifact library versions.
