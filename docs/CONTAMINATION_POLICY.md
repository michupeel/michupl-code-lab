# Contamination policy

Public evaluation suites and the project holdout are excluded from SFT, distillation, RL, adaptive sampling, configuration selection and prompt iteration. Use a separate development set for those decisions. Freeze the final holdout before examining model outputs. Prefer newly published tasks after the documented model cutoff when that cutoff is known. Record unknown base-model cutoffs and unknown overlap with pretraining.

## CPU preparation

- Register candidate and evaluation sources under separate pinned revisions and purpose labels. Preparing a training source requires a separately supplied evaluation reference. The repository ships a synthetic fixture reference for tests.
- The overlap report gives row counts for matching repository, commit, canonical trajectory and exact or near match of problem, tests and solution fields, plus a temporal diagnostic relative to the earliest reference date. One row can trigger several signals.
- Exact prose and code comparison normalizes whitespace per field. Approximate matching uses token trigrams, Jaccard similarity of at least 0.80 and a minimum of six distinct trigrams. Review common templates and intentional false positives. The cross-split check prioritizes holdout, then dev, then train and excludes detected overlaps in later splits.
- Assign whole repositories with deterministically seeded SHA-256 buckets. Providing a cutoff puts eligible records on or after the date into the holdout. Earlier records from those same repositories are dropped. Split assignments use sorted inputs, and each output split receives a digest over the canonical JSON array. The manifest also records the registry fingerprint and byte-level fingerprints of inputs and references.
- Keep the protected reference and holdout payload in access-controlled local storage. The content is visible to anyone who can read prepared split files. Preprocessing should be run by the evaluator or on its side of the data boundary. Training consumers receive only the admitted train and dev datasets and their manifests.

## Coverage and limitations

Collect independent reference manifests for every suite in use. Add normalized benchmark-specific IDs, original repository/fork mappings, related commits, statements, tests and solutions where terms allow comparisons. Benchmark-specific reference adapters, forks and renames, obfuscated copies, semantically equivalent solutions, generated versions of tasks, and near-duplicate calibration remain open work. A date match is diagnostic and alone does not prove overlap. Upstream examples can share licensing, template and lineage across several apparently independent datasets. Record all exclusions and unresolved provenance.
