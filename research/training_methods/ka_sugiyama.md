# KA / Ace / Sugiyama identity research

**Date:** 2026-08-17

## Result: identity remains unproven

The name “Sugiyama” is not enough evidence that the arena bot is the same program as the local `ace.html` / KA runtime. The public repository `sugiyama2718/Quoridor` is a separate AlphaGo Zero/KataGo-inspired TensorFlow project. Its README says it trains with `python main.py train` and distributes a pre-trained model through `application_data`; it does not identify the local `ace.html` artifact, the epoch-15000 net, or the arena bot.

Public source: https://github.com/sugiyama2718/Quoridor

The local KA artifact is explicitly pinned to a different provenance:

- `reference/ka_weights_export/ace_runtime_manifest.json:1-5` identifies source `reference/ace.html` by SHA-256 `41079903...98295`.
- The manifest separately hashes the KA encoder, forward path, backend, solver, engine, and weights (`ace_runtime_manifest.json:6-60`).
- The local notes record the verified independent-position result: ACE `ace1-fast` 68.0% versus Titanium 75.7%; that measurement is a negative teacher result and must not be reversed by naming speculation.

The Claustrophobia source also treats “Ka” as an external opponent, but its `ka/ladder.py` proves only the protocol relationship: it runs Claustrophobia's webserve against a separate KA HTTP server, cross-validates both engines' legal moves, and varies KA search nodes. It does not establish that the arena's “Sugiyama” account is that KA runtime.

Local source: `training/external_sources/claustrophobia/repo/ka/ladder.py` (same content as the pinned public source below).  
Public source: https://github.com/Plaaasma/Claustrophobia/blob/285e78d9e2023da2d4095ecdedc17bcf649948f6/ka/ladder.py

## What can be concluded

- The public Sugiyama GitHub project exists and is an AlphaZero/KataGo-style Quoridor project.
- The local ACE/KA runtime is a browser artifact with a cryptographically recorded source and exported weights.
- Claustrophobia uses a KA server as an external ladder opponent.
- None of those facts proves that the arena account named “Sugiyama” is the local ACE/KA model, the `sugiyama2718` project, or a third engine.

The missing evidence is the arena engine's source/about metadata or a reproducible match fingerprint from the exact arena binary. The local arena database is not present in this checkout, so the 96-game attribution cannot be independently rejoined here.

## Training verdict

Do not import or distill more KA/ACE data based on the 1425 arena rating. The teacher measurement already went the wrong way (68.0% versus 75.7%), and the identity is unresolved. If the arena operator confirms that Sugiyama is a distinct runnable engine, collect it as an **external gate opponent** and measure it under Titanium's fixed protocol. That can detect whole-net drift that candidate-vs-champion cannot detect. It is not a reason to use Sugiyama outcomes as value labels before teacher quality is measured.

This track is therefore **identity blocked, teacher work rejected for now, external-gate work potentially valuable**.

## Recommended next step

Resolve the identity with one of these evidence-producing actions:

1. Obtain the arena bot's public source/about page and compare engine code, model hash, and input encoding against the local manifest.
2. If no metadata exists, run a fixed balanced opening fingerprint against a locally runnable candidate and the arena export, recording exact moves and engine settings. A match score alone is insufficient to identify a program.
3. Only after identity is proven, repeat the teacher comparison with the exact artifact and the same independent position set.
