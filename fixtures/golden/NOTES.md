# Golden corpus progress log

- 14:45 Read ref/verbs.moo, callers.moo. File worker write + svc pull tested OK (raw/test.json).
- Live matcher: rev 16, version v2.0, 88 probe lines, 399 log entries, cache_order 40.
- 148 speaking NPC instances under #383 (non-player, speaks_to_players()); 17 distinct profile sets; 6 distinct menus (all on A7E626/589F56/68AD40 sets).
- 15:00 stage1: raw/npcs.json (148 NPCs, profile key / full key / menu key each), raw/profiles (35 = 17 base + merged full sets), raw/menus (6). config_live.json.
- 15:05 probe+log: raw/cases/probe_log.jsonl 437 rows (88 probe all pass vs want, 349 distinct log (npc,line)). Runner = fork with per-case suspend(0), append every 100 rows.
- 15:10 cases done in raw/cases: phrase_a/b (6282: 21 rep NPCs = one per (profile set, menu) combo, all phrases of full merged set; slot phrases raw + filled), variant_a/b (5986), scope_a (1540; 800 with hand-built scoped lists incl. 3 identical "cash register" objects, a duplicate, #-1). No MOO errors. Runner source: runner.moo (also stored in sandbox zero-tmp/golden/runner.moo, eval'd with @OUT@/@SPECS@/@A@/@B@ substituted).
- NB: MOO variable names are case-insensitive (S vs s collided) - use distinct lowercase names.
- 15:15 units part1: tokens 1495, negated 1493, entity_words 1362, lev 1020.
- 15:20 units part2 (chained pipeline trace over 1837 lines) + part3 (same_family 256, lexicon 14, build_index 18, resolve_entity 640) pulled.
- 15:25 build.py -> cases.jsonl 14245 lines, validated OK. Determinism recheck of 400 variant specs: expect identical except ms; scoped differs (NPCs/exits move) -> always replay with recorded scoped. README written.
