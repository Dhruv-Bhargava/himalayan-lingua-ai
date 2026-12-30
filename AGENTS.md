# Himalayan Lingua AI

Read this file, docs/PROJECT_SPECIFICATION.md, and docs/PROJECT_STATUS.md before each phase. Inspect existing work and record blockers and a scoped plan. Implement only the approved numbered phase, add and run applicable tests, update documentation with observed results, then stop for approval. Continue independent work when a dependency is blocked.

Default to CPU and one worker on this Windows laptop. Stream and cache incrementally. Ask before large downloads, major installations, paid services, or expensive training. Keep heavyweight training dependencies isolated. Prefer Python 3.11, uv, FastAPI and SQLite locally, and TypeScript, Next.js and pnpm when the portal phase begins.

Treat Lepcha (lep, Lepc) and Bhutia/Sikkimese/Drenjongke (sip, Tibt) as distinct languages. Preserve native script. Tibetan and Dzongkha are separately labelled transfer candidates. Require evidence for linguistic rules and native-speaker validation for gold data. Never fabricate language examples, labels, scores, model support, or inference outputs.

Verify item-level acquisition, training, and redistribution permissions. Respect gates and terms. Record revision, URL, access date, licence, checksum, provenance and review status. Keep authentic, synthetic and model-annotated data identifiable. Require consent for recordings and explicit voice-synthesis permission. Keep credentials, private data and artifacts out of Git. Honor withdrawals across downstream versions.

Freeze grouped evaluation splits before training, log failures, and compare baselines under the same protocol. Keep core training in scripts and notebooks as wrappers. Use official BHASHINI specifications and verify each target language/task before enabling the adapter.
