# R5 final hardening record

This document records the reproducibility contract for Release 5. It does not
authorize sealed evaluation and it does not replace the artifact contract.

## Artifact provenance decision

The frozen `r3_retrieval_ablation_v1` ontology index remains unchanged. The
tracked contract verifies the index files and bundle hash, but its
`resolved_model_revision` and `artifact_restore_source` fields are still
owner-required. The model name (`sentence-transformers/all-MiniLM-L6-v2`) is
not an immutable revision and must not be promoted to one by inference. Until
the owner supplies both fields, artifact-backed acceptance is blocked rather
than reported as complete.

If the historical revision cannot be recovered, a future
`r3_retrieval_ablation_v2` artifact should be built only with explicit owner
authorization. Its manifest should record:

- the immutable model snapshot/revision and model name;
- the exact retrieval configuration and embedding dimension;
- Python, PyTorch, SentenceTransformers, FAISS and uv-lock identities;
- per-file and bundle SHA-256 values;
- the generator commit and environment platform;
- an approved restore URI or archive and its checksum; and
- a read-only verification command that refuses to rebuild or overwrite files.

The existing index and R3 results remain the source of truth until that new
artifact is separately approved.

## Acceptance entrypoint

Run `scripts/run_r5_acceptance.py` with a verified source archive, its SHA-256,
the claimed commit, and an independent Git repository. The entrypoint:

1. extracts into a temporary clean source directory and verifies archive-to-Git
   correspondence;
2. installs the frozen Python and frontend lockfiles;
3. sends pytest, Ruff, npm and TypeScript caches outside the source tree;
4. runs hermetic checks and artifact preflight without opening sealed data;
5. delegates backend integration and Playwright to the ownership-checked,
   disposable Docker runner; and
6. verifies provenance again before removing the temporary source directory.

It emits `r5-acceptance.json` and `r5-acceptance.md` with an explicit
`test_split_accessed: false` field. A dirty working tree is never described as
a clean commit: real acceptance requires the archive/Git tuple.

When ignored research artifacts are required, the operator must also pass
`--artifact-root` with an authorized directory outside the worktree and the
temporary source tree. The harness verifies the selected `artifact_backed`
tier against that root first, then copies only contract-declared files into a
private temporary snapshot. The snapshot is hash- and permission-verified
before and after tests; it never shares storage with the source artifact root.
It does not copy from or regenerate artifacts in the user's worktree, use
arbitrary `data/` files, or open the sealed split. Artifact file
availability/hash failures are reported separately from unresolved owner
metadata. Acceptance also runs the real FAISS and PyTorch regression nodes,
not only import checks, and records the Node/npm runtime used.

## Current release gates

- Repository Ruff and format checks are clean after behavior-preserving fixes.
- Frontend type-checking disables incremental output for acceptance.
- The lockfile's Playwright dependency requires Node `>=22.12.0`.
- The artifact-backed tier remains blocked by the two owner-required ontology
  index metadata fields above.
- Sealed final evaluation remains outside R5 acceptance.

