# Data governance

Approve acquisition per source revision, item and purpose. Record rights for download, private processing, training, benchmark use, redistribution and derived artifacts independently. Apply the strictest relevant terms across input text, recordings, fonts and labels. If rights are unclear, keep the metadata lead and ask the rights holder. Use official access requests and document approval privately.

For each source preserve a stable source ID, URL, revision, access date, rights evidence, permission scope and checksum. For each record preserve source ID, source locator, input checksum, transformation revision, language and script, origin category, validation state and split group IDs. Use pseudonymous speaker and consent IDs and restrict access to private identity mappings.

| Tier | Requirement |
| --- | --- |
| Gold | Genuine expert validation, with reviewer role and decision recorded |
| Silver | Provisional human review |
| Bronze | Unreviewed or machine-generated annotations |

Track authentic and synthetic inputs and machine-generated annotations separately from quality tier. Preserve original native-script text in eligible restricted storage and version normalized fields. Require consent for personal recordings and explicit purpose-specific permission for voice synthesis. Disallow reuse after withdrawal and track the affected records, exports, checkpoints and model versions for removal or review.

Group speakers, sessions, documents and sentence families before splitting. Keep near-duplicates and derivatives in their parent split. Freeze test manifests and apply augmentation only to training. Restrict raw media, consent records, secrets and speaker identifiers to authorized storage and exclude them from Git.
