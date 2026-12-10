# UEP

UEP learns structural profiles from sequences. Profiles keep surface aliases separate from structural identity, and expressions retain provenance, evidence, lifecycle state, and unresolved demands. Gloss acquisition, usage evaluation, morphology, and scoped revision are implemented as separate modules. See `src` for the model and `test` for executable examples.

## Run

Use Node 24 or newer. Install dependencies with `npm install`.

```sh
npm test
npm run typecheck
npm run corpus -- fixtures/books/alice.txt fixtures/books/frankenstein.txt
npm run seed.select -- --count 850
npm run benchmark
```

The corpus command processes the checked in Gutenberg editions of *Alice's Adventures in Wonderland* (eBook 11) and *Frankenstein* (eBook 84). It writes its run record under `fixtures/books/corpus`. This is a smoke run; it does not measure general language accuracy.

Seed selection uses acquired gloss data, candidate lists, and structural anchors. It evaluates usage only on Alice and Frankenstein. The four books in `fixtures/corpora/held/out` remain excluded from seed selection and gloss acquisition. `npm run corpora.acquire` downloads the sources in `fixtures/corpora/manifest.json`; `npm run corpora.verify` checks their recorded hashes and eligibility.

Corpus acquisition is checkpointed and batched, retries failed sources, and records exhausted failures in a dead-letter file. The held-out books remain excluded from acquisition and selection.

The benchmark writes metrics to `fixtures/benchmark/held/report.json` and a text-free document structure to `fixtures/benchmark/document/structure.json`. It compares GPU coverage counts with the CPU reference and falls back to CPU when no supported GPU backend is available. Install the pinned `requirements.txt` packages into `.venv`; the Python backend uses `.venv/Scripts/python.exe` by default. Set `UEP.PYTHON` to select another interpreter. See [wgpu-py setup guidance](https://github.com/pygfx/wgpu-py/blob/main/docs/start.rst). Its batching and fallback pattern follows [cgpu](https://github.com/radiiplus/cgpu). On this machine, seven coverage batches ran through Python WebGPU IPC on Intel Iris Xe Graphics (Vulkan), with no CPU fallback.

The pinned four-book benchmark passed its gates: three gloss-frontier points were exercised; prose coverage was 52.63%; demand resolution was 100% across required slots; the split-gain measure accepted 11 of 21 candidates, with mean gain 0.1008; rare-form retention was 0.19%; controlled directional correspondence precision was 100%; false full merges were zero; and grounding checks passed. These are reproducible results on the listed controls, not general language accuracy claims. The report checks held-out eligibility, exclusion from acquisition, checkpointing, exact CPU-reference coverage, GPU use, and absence of dead letters.

GPU execution currently covers batched normalized-token coverage. Clause choice depends on prior scope and deferred decisions; profile mutation, morphology discovery, and merge orchestration use dynamic strings and state. Moving those operations requires a batched sentence-state implementation with CPU/GPU parity gates; the current coverage result does not imply those layers run on GPU.

## Model

- `src/profile.ts` builds and serializes profiles and expressions.
- `src/runner.ts` ingests sequences and learns expressions from known gloss structure while leaving unknown terms pending.
- `src/acquire.ts` orders glosses by coverage and current dependency leverage, then checkpoints batches and retries failures.
- `src/resolve.ts` retains cross document demands and records scoped resolution deltas.
- `src/usage.ts` tracks evidence strength separately from recency weighted utility. It retains rare expressions, forks distinct usages, and supports recovery from dormancy or archival.
- `src/morph.ts` learns affix contributions from grounded contrasts. Composition adds directional links only when the split gain gate passes; the whole word keeps its own profile and properties.
- `src/v02` is the additive v0.2 layer: it holds bounded occurrence identity, scoped revisions, guarded alignment, and evidence scoring alongside the original runner.

The sequence runner builds a four-token context window, checks required neighbors, attachments, scopes, and conditions, then ranks the clauses that pass those guards. It defers unresolved choices and revisits them when later roles become known. Selected clauses add occurrence evidence and update active scopes; unresolved scopes are unwound at sequence boundaries.

## Data and attribution

The English structural seed was generated from the train, dev, and test partitions of [Universal Dependencies English EWT](https://universaldependencies.org/treebanks/en.ewt/) at [commit `491be069d36e378f67c29f183699eea88308ea42`](https://github.com/UniversalDependencies/UD_English-EWT/tree/491be069d36e378f67c29f183699eea88308ea42). The generator uses surface forms and UPOS tags, not sentence text, lemmas, or lexical definitions. EWT is licensed under CC BY-SA 4.0; its license is retained in `fixtures/ud/english/ewt/license.txt`. The generated seed and review data are in `fixtures/data.json`.

The checked-in [Alice's Adventures in Wonderland (eBook 11)](https://www.gutenberg.org/ebooks/11) and [Frankenstein (eBook 84)](https://www.gutenberg.org/ebooks/84) texts retain their Project Gutenberg notices. The held-out Gutenberg controls are eBooks 1342, 2701, 1661, and 35; their split tags and source hashes are in `fixtures/corpora/manifest.json`. The acquired WordNet 3.0 archive and its Princeton license are recorded in the same manifest. The Google frequency list retains its MIT notice at `fixtures/corpora/reference/google/10000/license.md`. The Oxford 3000 list is not included because redistribution permission was not established.

Held out metrics cover only the pinned Gutenberg control books. They do not establish general linguistic accuracy or external generalization. No occurrence frequency deletes a profile or expression.
