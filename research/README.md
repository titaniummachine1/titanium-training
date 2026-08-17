# research (repo archive index)

Historical experiments. **Not** `engine/src/titanium/research/` (that folder is in-tree research _code_).

This tree documents _ideas_ and points at preserved Cargo target dirs under `artifacts/targets/`. Nothing was deleted.

| Area                                 | Notes                                                                              | Artifact dirs (under `artifacts/targets/`)                    |
| ------------------------------------ | ---------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| [catv5/](catv5/)                     | CAT v5 ordering / fourpaths / rot180 waves                                         | `target-catv5-*`, `target-catlmr-test`                        |
| [catv6/](catv6/)                     | CAT v6 epoch1                                                                      | `target-catv6-epoch1`                                         |
| [nnue/](nnue/)                       | NNUE packed-bits / clean baseline                                                  | `target-nnue-*`                                               |
| [race/](race/)                       | Race gate                                                                          | `target-race-gate`                                            |
| [lmp/](lmp/)                         | LMP experiment                                                                     | `target-lmp`                                                  |
| [seal/](seal/)                       | Topology seal / DSU                                                                | `target-seal-*`, `target-topology-seal-instr`, `target-bff-*` |
| [abandoned/](abandoned/)             | Misc pilots / profiles / refactor candidate                                        | see README                                                    |
| [qbr_lmr/](qbr_lmr/)                 | **SPRT LOCKED** QBR LMR Elo gate: Elo1=+10, 1t, 50ms/move, hash=baseline           | sources only                                                  |
| [ace_claims/](ace_claims/)           | Verify ACE claims separately (Ishtar %, NPS, CAT slowdown) — orthogonal to QBR LMR | checklist only                                                |
| [cat_visit_map/](cat_visit_map/)     | SUPERSEDED stub → [cat_v7/](cat_v7/)                                               | idea only                                                     |
| [cat_v7/](cat_v7/)                   | **PARKED** multi-channel search attention (P1/P2/conflict → NNUE + heuristics)     | idea only                                                     |
| [ace_search_mode/](ace_search_mode/) | **OPEN M1** isolate ACE decisions in TitaniumSearch (`titanium-v17-ace-search`)    | protocol + source map + `engine/.../ace_search/`              |
| [hce_qbr_vs_nnue/](hce_qbr_vs_nnue/) | **ARMED** HCE+QBR vs NNUE after Claustro (CAT forbidden on A)                      | README + watcher/launch under `tools/binary_match/`           |
| [training_methods/](training_methods/) | **OPEN** how Claustrophobia / Stockfish / KA train their nets — why our gate falls while val loss improves. Plan: [TRAINING_METHODS_RESEARCH_HANDOFF.md](TRAINING_METHODS_RESEARCH_HANDOFF.md) | sources local, no artifacts |
