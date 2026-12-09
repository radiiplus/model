# Unit Expression Profile baseline

Deterministic structural profiling with opaque unit IDs, inspectable clauses, provenance, adjacency events, merge guards, domain facets, and a gated split decision. Surface strings are retained as aliases and observation payloads; they do not determine structural identity after profile creation. No embedding, vector scoring, lexical definitions, or token deletion is used.

## Use

```ts
import { Engine, bridge, merge, facet } from "./src/index.js";
const engine = await Engine.load();
const trace = engine.ingest("the lamp is in room", "demo", "s1", "en.prose");
console.log(trace, [...engine.profiles.values()]);
```

Raw strings are whitespace-tokenized; callers may pass an array of opaque event IDs to avoid language tokenization. `get` maintains opaque IDs within an engine instance. The baseline runner records structural observations and provisional adjacency affordances; richer parsing and context-specific clause selection remain follow-on work.

## Operations

`canon` normalizes structural fields and produces a stable signature. `bridge` adds shared bridge clauses and reciprocal provenance links while retaining original clauses. `merge` checks aligned clauses and falls back to partial merge with reasons on conflict. `split` applies recurrence, independence, and held-out predictive-gain gates. `facet` promotes facets from repeated evidence and marks contradictions contested.

Run `npm test` and `npm run typecheck` from this directory.

## Whole-book corpus run

Run `npm run corpus -- fixtures/books/alice.txt fixtures/books/frankenstein.txt` to process the checked-in Project Gutenberg plain-text editions of [Alice's Adventures in Wonderland, eBook 11](https://www.gutenberg.org/ebooks/11) and [Frankenstein, eBook 84](https://www.gutenberg.org/ebooks/84). Or pass other text paths; with no paths, the runner fetches those two books online. It removes the Gutenberg header and footer, processes paragraphs through a fresh engine for each book, and reports seeded coverage, unknown forms, operator selections, provisional selections, vetoes, and short examples. This is a corpus smoke run, not a measure of linguistic accuracy. The source texts retain their Project Gutenberg license notices.

## Build a full Layer 0 seed from tagged data

With no `--out` or `--review` flags, the builder updates the `base.full` and `base.review` entries in `fixtures/data.json`. The builder also accepts explicit output paths for standalone exports. It accepts a tab separated `FORM<TAB>UPOS[<TAB>COUNT]` lexicon or a CoNLL-U corpus (it reads only FORM and UPOS, never lemma or gloss fields):

```sh
npm run seed -- --input /path/to/english.conllu --format conllu --source 'UD English EWT' \
  --out /tmp/seed.json --review /tmp/review.json
```

Only DET, PRON, ADP, AUX, CCONJ, SCONJ, and PART forms are eligible. For CoNLL-U corpus input, a tag is retained when it occurs at least three times and represents at least 1% of the form's most frequent closed-class tag. Incidental open-class tag collisions and rare tags are reported for review instead of suppressing the recurring structural profile. The configured bridge list is quarantined unless it has an explicit guarded profile. Tier 0A/Tier 0B are bootstrap priority bands, not linguistic classifications. `fixtures/candidates/sample.tsv` is a small synthetic format example for exercising the pipeline, not a comprehensive wordlist. The detailed generated dataset uses the [Universal Dependencies English EWT treebank](https://universaldependencies.org/treebanks/en.ewt/); see [source attribution and generation details](#source-attribution) and its included [license text](fixtures/ud/english/ewt/license.txt).

The builder has explicit guarded alternatives for `that`, `to`, `for`, `as`, `like`, `there`, and `have`/`has`/`had`. `like` is admitted only when the source tags it as ADP; when both ADP and open-class tags occur, the builder records a reviewed structural override, keeps the similarity clause guarded, and marks its process clause provisional. `there` receives expletive and locative structural clauses when its form has an observed closed-class tag; its frequent ADV use is recorded as an ignored open-class collision. Other bridge-list forms remain quarantined.

At ingest, the runner builds left-two, left-one, right-one, and right-two snapshots with role tags, frame roles, boundary markers, and active scopes. Clause evaluation applies hard attachment vetoes, missing required-neighbor checks, and scope checks first, then scores satisfied attachments, slots, named guards, status, and confidence. `choose()` returns a `Step`; each candidate includes its score, matched rules, and `veto` reason. Close decisions defer when a right-two lookahead is not available; `ingest()` rechecks deferred clauses as later tokens resolve neighboring roles. If ambiguity remains after the full window, the runner emits `provisional.split`. Selected clauses add occurrence evidence and update active frame scopes; sequence completion emits scope unwind events. The deterministic guard registry uses structural roles in the local token window; it does not infer unseen content word POS tags, so some cases remain provisional. See [the packed sentence trace](#packed-sentence-trace).

## UEP v0.2 experimental layer

The v0.1 seed and engine remain available unchanged. Additive v0.2 modules under `src/v02/` create occurrence records only while processing; they do not retain occurrence examples or token contexts. They keep bounded counters and context fingerprints per profile, sparse checkpoints, and compact revision ranges. They also provide alias-to-many-profile identity indexing, contradiction-driven forks, role/scope/effect-aware clause alignment, merge invariants, and evidence scoring with held-out outcomes. They are exported from the package root but do not replace v0.1 behavior.

The `v02.train` entry in `fixtures/data.json` contains the train-only seed. The `v02.benchmark.data` entry contains synthetic composition, cross-domain JOIN, and adversarial cases. `npm run benchmark` updates `v02.benchmark.result` in the bundle. Results measure this curated harness only; dev/test EWT and external prose are not used for tuning or claimed evaluation. Details are in the implementation report below.


---

## Implementation report

## Implementation details

## What was implemented

The baseline lives in this directory as a small standalone TypeScript package. It uses structured profile objects and inspectable event traces; it does not use embeddings, similarity matrices, dictionary definitions, or token deletion lists.

### Schema and canonicalization

`src/types.ts` defines the closed structural verb set (`FRAME`, `POINT`, `COUPLE`, `LINK`, `JOIN`, `FLIP`, `HALT`, `REPEAT`) and the profile, clause, attachment, scope, evidence, lens, facet, merge-link, split-part, and handshake event types. `src/profile.ts` provides profile and clause factories, JSON serialization and parsing, evidence-based confidence calculation, and `canon`.

Canonicalization normalizes verb, mode, polarity, and effect names; sorts unordered slot and attachment data; preserves slot order for sequential `JOIN` and directed `LINK`; and returns a deterministic signature over the structural fields. Surface aliases are stored on profiles, while each profile receives an opaque sequential ID such as `u.0001`.

### Layer 0 seed and sequence runner

The `base.seed` entry in `fixtures/data.json` contains the requested minimal English sets for framing, pointing, coupling, linking, joining, and flipping. The runner loads these seed entries into profiles and retains each seed token in the sequence.

`src/runner.ts` provides `Engine`:

- `load()` loads the seed fixture.
- `get()` returns the profile for an observed alias or creates a profile with a new opaque ID.
- `ingest()` accepts either a whitespace-tokenized string or an array of opaque event IDs, with source, span, and optional domain provenance.
- Previously unseen units receive provisional adjacency clauses and role affordances.
- The returned trace includes structural events for known clauses, frame openings/closures, demand satisfaction, attachment vetoes, deferred resolution, and end-of-sequence scope unwind.
- Evidence is recorded on the clause selected for an occurrence and confidence is recalculated from the evidence set.

### POS-tagged seed builder

`scripts/seed/build.ts` reads `FORM<TAB>UPOS[<TAB>COUNT]` TSV or CoNLL-U and uses FORM and UPOS only. For CoNLL-U input, it retains a closed-class tag when its count is at least three and at least 1% of that form's most frequent closed-class tag. This keeps recurring structural uses despite incidental content tags, while the review JSON records ignored collisions and rare tags. Listed bridge forms are quarantined unless explicitly reviewed. Accepted UPOS groups map into structural clauses; excluded candidates and their tag counts and reasons are retained for inspection. The synthetic TSV remains a pipeline fixture, not a full lexicon.

The builder supplies guarded multi-clause profiles for `that`, `to`, `for`, `as`, `like`, `there`, `have`, `has`, and `had`. `like` is admitted as a reviewed structural override only when ADP is among its observed tags; its similarity link is guarded and its process-coupling clause remains provisional. `there` is admitted when a closed-class tag is observed and receives expletive and locative structural clauses. The review report identifies these overrides.

The runner builds four-token context windows (left two and right two), includes active scopes and per-occurrence open-frame tags, and evaluates all clauses through hard vetoes followed by specificity scoring. `Evaluation` retains scores, matched rule names, and explicit `veto` reasons for rejected clauses. Scores add 2 per accepted attachment, 1 per ready slot, 1.5 per matched condition, and the requested support/confidence tie breaks. `choose()` returns the selected clause or a deferred/provisional result in `Step`; `ingest()` rechecks deferred choices after a later token resolves its structural role. Selected clauses gain occurrence provenance; unresolved full-window ties emit a `provisional.split` trace with all non-vetoed branches. The packed sentence trace below records the actual trace for the supplied packed sentence.

### Merge, split, and domain snapping

`src/operations.ts` implements:

- `bridge()`: keeps original clauses and records shared-signature bridge clauses and reciprocal `partial.bridge` links.
- `merge()`: checks aligned clauses for core-field, scope, required-slot, and attachment-veto compatibility. On a conflict or missing aligned clauses, it falls back to partial merge and returns reasons. Successful merge links retain both profile IDs and clause evidence.
- `split()`: admits a split only when recurrence, distinct-context, independent-behavior, and predictive-gain conditions all pass.
- `facet()`: records per-domain clause IDs, promotes a facet to active with evidence from multiple spans, records contradictions as contested, and advances the profile from seed through tentative to anchored when evidence spans accumulate.

### Detailed English Layer 0 dataset

The full seed was generated from the train, dev, and test CoNLL-U splits of Universal Dependencies English EWT at commit `491be069d36e378f67c29f183699eea88308ea42`. Source details and the CC BY-SA 4.0 license are included in the source attribution section below and `fixtures/ud/english/ewt/license.txt`.

The `base.full` entry in `fixtures/data.json` contains 206 observed surface forms: 46 Tier 0A and 160 Tier 0B. The runner loads 205 profiles because its punctuation normalization maps `vs.` and `vs` to one observed unit while retaining both aliases. The `base.review` entry in `fixtures/data.json` records 19,326 candidate forms, including 19,120 rejected forms and 124 seeded forms with ignored tag collisions or rare tags. All seven target UPOS groups occur in the seed: ADP, AUX, CCONJ, DET, PART, PRON, and SCONJ. The dataset is based on EWT attestations and is not an exhaustive inventory of English contractions or multiword expressions.

Key profiles were inspected after generation: `that` has FRAME, POINT, and LINK; `to` has FRAME and LINK; `for` has LINK, FRAME, and JOIN; `as` has LINK and FRAME; `like` has guarded LINK and provisional COUPLE; `there` has FRAME and POINT; and `have`, `has`, and `had` each have possession and aspect COUPLE clauses. `can` retains its recurring AUX profile while its NOUN/PROPN collisions are reported for review.

## Files delivered

- `src/types.ts` — core TypeScript data model.
- `src/profile.ts` — factories, canonicalization, serialization, and confidence calculation.
- `src/runner.ts` — seed loading, opaque ID registry, context-window clause evaluation, frame state, and inspectable handshake traces.
- `src/operations.ts` — merge, split-gate, and domain-snap operations.
- `src/index.ts` — public exports.
- `scripts/seed/build.ts` — TSV and CoNLL-U POS filter and seed generator.
- `fixtures/data.json` — combined seeds, reviews, and benchmark data.
- source attribution and `fixtures/ud/english/ewt/license.txt` — source license.
- `fixtures/candidates/sample.tsv` — small synthetic builder input.
- Packed sentence trace is included below.
- Alice smoke trace is included below.
- `test/engine/test.ts` — baseline acceptance tests.
- `package.json`, `package-lock.json`, `tsconfig.json` — package and TypeScript setup.
- Quick-start and API overview are at the top of this file.

## Commands run and results

Commands were run from `/root/projects/uep`.

| Command | Result |
| --- | --- |
| `npm install --ignore-scripts` | Completed; 6 packages added, 0 vulnerabilities reported. |
| `npm test` | Passed: 12 tests, 0 failures. |
| `npm run typecheck` | Passed: `tsc --noEmit` completed without diagnostics. |
| `npm run seed -- --input fixtures/candidates/sample.tsv --source sample-fixture --out /tmp/uep-seed.json --review /tmp/uep-review.json` | Completed; 24 candidate forms, 23 seeded, 1 rejected, 17 Tier 0A, 6 Tier 0B, 3 forms with ignored tag collisions. This is the synthetic fixture, not a full lexicon count. |
| `npm run seed -- --input /tmp/ud-english-ewt-all.conllu --format conllu --source 'Universal Dependencies English EWT; train+dev+test; commit 491be069d36e378f67c29f183699eea88308ea42' --out /tmp/seed.json --review /tmp/review.json` | Completed; 19,326 forms, 206 seeded, 19,120 rejected, 46 Tier 0A, 160 Tier 0B, 124 seeded forms with tag-collision/rare-tag notes. |

The twelve tests cover seed scaffolding and unknown-unit affordances, canonicalization, merge preservation and guards, domain facets, split-gate decisions, TSV and CoNLL-U parsing, content exclusion, ambiguity review, loading the structured generated schema and complete EWT dataset, guarded selection for tricky word families, veto diagnostics, lookahead deferral/re-evaluation, the packed-sentence trace, punctuation normalization, and had-scope ambiguity.

The punctuation regression confirms `it.”` reuses the `it` profile and retains its raw alias. A `had` regression confirms possession remains viable with an open infinitive scope when followed by a referent frame, while `had to run` resolves to the aspect branch. The Alice smoke run demonstrated seeded op selection and provisional roles for unknown forms; it also exposed ambiguous auxiliary-tag forms and an unresolved later `had`, documented in the Alice smoke trace below.

## Baseline boundaries

This is a structural baseline rather than a full parser. String input is split on whitespace; it does not perform general language-independent segmentation. The runner selects among guarded seed clauses using adjacent profiles and local structural roles; conditions that need unseen POS or longer syntax remain provisional. The split gate consumes predictive scores supplied by the caller; it does not train a predictor itself. The checked-in full seed reflects UD EWT forms and tags, and does not claim to exhaust English.

## UEP v0.2 experimental layer

The v0.1 runner, seed, and merge functions remain in place. New additive modules are exported beside them:

- `src/v02/identity.ts` separates transient `Occurrence` values from `Profile`, maps one normalized surface alias to multiple profile IDs, reuses a profile for compatible repeated roles, and forks on explicit contradiction, veto, or incompatible role. The registry discards occurrence records after returning them and keeps bounded counters/context fingerprints (64 context hashes and 32 source hashes per profile). `Run` keeps aggregate counts, a checkpoint every 256 observations by default, and compact invalidated step ranges; it stores no per-token examples.
- `src/v02/operations.ts` separates behavioral `align()` from canonical storage signs. It reconciles slot roles/names, scope tags, and effect families; provides a context veto check; and implements idempotent reciprocal partial/full bridges while preserving original and unmatched clauses. Full merge checks contested evidence only when it touches the requested scope. `score()` counts distinct contexts and validation outcomes; `facet()` requires held-out success for promotion and keeps contradictions contested.
- the `v02.train` entry in `fixtures/data.json` and the `v02.review` entry in `fixtures/data.json` were generated from the EWT train split only: 16,641 candidates, 200 seeded forms, 16,441 rejected. The existing v0.1 all-split files were not overwritten. the train seed section below records source split and license attribution.
- the `v02.benchmark.data` entry in `fixtures/data.json` defines synthetic structural composition, Boolean/sensor/music JOIN alignment, and adversarial alias/scope cases. `scripts/benchmark/run.ts` runs seeded and blind paths and writes eight metrics to the `v02.benchmark.result` entry in `fixtures/data.json`.

Current benchmark output: seeded and blind composition accuracy are both 1/1; the seeded run uses zero synthetic support examples because it starts with the train-only EWT `and` JOIN clause, while blind discovery uses two independent contexts. Cross-domain alignment recall is 3/3, precision is 3/7 after including adversarial proposals, false-merge rate is 0/4, compatible profile reuse is 1/1, incompatible-role fork accuracy is 1/1, dependency revision recovery is 1/1, and hard-veto detection is 1/1. These are counts over a small hand-authored benchmark, not natural language accuracy or generalization evidence.

Commands run for v0.2:

| Command | Result |
| --- | --- |
| `npm run seed -- --input /tmp/ud-english-ewt/en.ewt-ud-train.conllu --format conllu --source 'Universal Dependencies English EWT train split only; commit 491be069d36e378f67c29f183699eea88308ea42'` | Completed; 200 seeded forms from train split only. |
| `npm run benchmark` | Completed; wrote eight metrics for seeded and blind runs to the `v02.benchmark.result` entry in `fixtures/data.json`. |
| `npm run typecheck` | Passed. |
| `npm test` | Passed: 18 tests, including the 12 prior baseline/regression tests and six v0.2 tests. |


---

## Source attribution

### English Layer 0 source and attribution

The detailed English Layer 0 seed was generated from the Universal Dependencies English EWT treebank.

- Source project: [UniversalDependencies/UD.English-EWT](https://github.com/UniversalDependencies/UD.English-EWT)
- Treebank description: [English EWT](https://universaldependencies.org/treebanks/en.ewt/)
- Source snapshot: repository commit `491be069d36e378f67c29f183699eea88308ea42`
- Input splits: `en.ewt-ud-train.conllu`, `en.ewt-ud-dev.conllu`, and `en.ewt-ud-test.conllu`
- Source license: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0); the license text is included in [ud/english/ewt/license.txt](license.txt).

The generated seed uses observed surface forms and Universal Dependencies UPOS tags only. It does not include corpus sentences, lemmas, dictionary definitions, or lexical semantic labels. Closed-class tags are selected when recurring; incidental open-class tag collisions and rare tags are recorded in the `base.review` entry in `fixtures/data.json`. Context-sensitive forms use guarded structural clauses. The dataset and its review report are derived from the cited treebank snapshot; retain this attribution and license with redistributed copies, and mark subsequent changes.


---

## Train seed note

### UEP v0.2 train-only seed

the `v02.train` entry in `fixtures/data.json` was generated from only `en.ewt-ud-train.conllu` in the Universal Dependencies English EWT repository at commit `491be069d36e378f67c29f183699eea88308ea42`. Its builder review output is the `v02.review` entry in `fixtures/data.json`.

The generation found 16,641 candidate forms, seeded 200 (46 Tier 0A and 154 Tier 0B), and quarantined 16,441. This train-only artifact is separate from the v0.1 all-split seed. The v0.2 benchmark does not tune on dev, evaluate on test, or claim external generalization. Source attribution and CC BY-SA 4.0 terms are in [the EWT attribution note](README.md#source-attribution) and [license text](fixtures/ud/english/ewt/license.txt).


---

## Alice trace

# Corpus smoke run: Alice in Wonderland

This smoke run used the checked-in `base.full` entry in `fixtures/data.json` against the opening of Chapter I in Lewis Carroll's *Alice's Adventures in Wonderland*, sourced from [Project Gutenberg, eBook 11](https://www.gutenberg.org/files/11/11-h/11-h.htm). The excerpt is used to observe runner behavior, not as training data.

> Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it;

## Observed structural behavior

- Seeded operators fired in context: `was` selected COUPLE/copula, `and` selected JOIN/coord, possessive `her` selected FRAME/possessive, and `she` selected POINT/anaphoric.
- `had` at “she had peeped” selected COUPLE/aux; its aspect candidate scored 8.06 while the possession candidate scored 3.56.
- `it` and the later `it;` reused one opaque profile. The raw aliases were retained, and the final semicolon still marked the sequence boundary.
- Unseen names and content words such as `Alice`, `sister`, and `peeped` received provisional adjacency roles. `peeped` acquired a process affordance from its position after the aspect coupler.
- The later “it had no pictures” occurrence left `had` as a `provisional.split`: its possession branch scored 6.06 while a pending structural decision on the following span kept it from committing. This is an example where the one-token lookahead is not enough.

## Limits exposed

The seed maps word forms from corpus UPOS tags, so a form with a recurring AUX tag (for example `get` or `do`) can carry an auxiliary profile even in a content use. The whitespace runner also keeps punctuation attached to its source token; alias normalization makes pointer identity work, while boundary behavior depends on the runner's punctuation check. The trace is useful for finding these limitations, but it is not a syntactic parse or a quality evaluation over the novel.

## Reproduction

```sh
node --import tsx - <<'NODE'
import fs from 'node:fs';
import { Engine } from './src/index.ts';
const bundle = JSON.parse(fs.readFileSync('fixtures/data.json', 'utf8'));
const seed = bundle.base.full;
const engine = new Engine(seed);
engine.ingest('Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it;', 'alice', 'alice-ch1');
console.log(engine.last);
NODE
```


---

## Packed sentence trace

# Trace: “There had to be a key that opened it.”

This is the trace produced by `Engine` using the synthetic POS seed fixture plus provisional profiles for unseen units. The IDs are generated by this engine instance, so they differ from illustrative IDs in the design example. Scores below are the runner's actual specificity scores, including its confidence and status tie breaks.

| Index | Token | Runner result | Score / evidence | Active scopes after step |
| ---: | --- | --- | --- | --- |
| 0 | There | Select `FRAME: open` (`existential.clause`) | 6.06; right neighbor `had` matches copula, right-two `to` can introduce a span; locative candidate scores 0.56. | `existential.clause` |
| 1 | had | Defer | Possession and aspect candidates tie at 4.56 while `to` still has an unresolved profile. | `existential.clause` |
| 2 | to | Select `FRAME: open` (`inf.process.span`) | 5.06; `be` can fill the process slot. | `existential.clause`, `inf.process.span` |
| 1 | had, rechecked | Resolve deferred choice as `COUPLE: aux` | The opened infinitive scope makes the aspect clause the unique valid branch; possession is vetoed by `inf.process.span`. | `existential.clause`, `inf.process.span` |
| 3 | be | Select `COUPLE: copula` | 2.56; the left process slot and right state/referent slot are satisfied. | `existential.clause`, `inf.process.span` |
| 4 | a | Select `FRAME: open` (`referent.span`) | 3.56; `key` receives a provisional `referent.head` affordance. | `existential.clause`, `inf.process.span`, `referent.span` |
| 5 | key | Infer `referent.head`; close its referent span | The following dependent link marks the head boundary. | `existential.clause`, `inf.process.span` |
| 6 | that | Select `LINK: depend` (`sub.clause`) | 9.56; the competing frame clause is vetoed because `opened` is a process, and the point clause is vetoed by the referent-head attachment. | `existential.clause`, `inf.process.span`, `sub.clause` |
| 7 | opened | Infer provisional `process` role | The selected dependent-clause link opens a clause-body slot; `it` satisfies the right slot. | `existential.clause`, `inf.process.span`, `sub.clause` |
| 8 | it. | Select seeded `POINT: anaphoric` | `it.` resolves to the same opaque profile as `it`; the raw spelling remains in `aliases`, and the attached period marks the sequence boundary. | Scopes unwind to `[]` |

At index 1 the trace first emits `ambiguous.defer`, then emits `deferred.resolved` after index 2 selects the infinitive frame. At the end, `scope.unwind` records the three open scopes and clears them for the completed sequence.
