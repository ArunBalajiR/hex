# Named speakers that Hex remembers across meetings

Status: proposal. Nothing here is built. Written against `dev` at Hex 3.9.1.

Decisions so far (from the requester):

- Storing voiceprints on the device is acceptable.
- The profile file is plain JSON, owner-only. No keychain encryption.
- Both calls and in-person meetings are in scope. In-person is a requirement,
  not a later extra.
- "Remember this voice" is ticked by default. The user acknowledges storage
  once, when turning the Lab on, and that acknowledgement is the consent.
- Hex asks the user which voice is theirs. The user tags every other voice
  by listening to a short sample of it.
- The sample is one real sentence the person said, as a small audio clip.
- The user tags a voice once. Voices that already have a name are tagged
  automatically in every later meeting with no confirmation step. The user is
  only ever asked about voices Hex does not know.
- Nobody records a test set by hand. Evaluation data comes from public
  corpora (for the shipped defaults) and from the user's own tagged meetings
  on their device (for per-user calibration).

## Goal

1. A meeting transcript separates people by voice and shows who said what.
2. The user can name a speaker once, by reading the transcript or by listening
   to a short clip of that voice.
3. In later meetings Hex tags that person automatically, and says so when it is
   unsure instead of guessing.
4. It runs on a low-end machine: CPU only, no GPU, small download, small
   memory, no work that competes with dictation.

## What Hex already has

Labs › Speaker diarization (`labs.speaker_diarization`, shipped in 3.8.0,
#3827) is most of the engine. A plan that ignores it would rebuild it.

| Piece | Where | State |
| --- | --- | --- |
| Speaker embedding model | `src/meeting/speakers/model.rs`, `campplus.rs` | 3D-Speaker CAM++ ONNX from the sherpa-onnx release page, 28.3 MB, 192-d, SHA-256 pinned, downloaded on demand into `<models>/speakers/`. Runs in pure-Rust `tract-onnx`: about 35 MB RSS, about 12 ms per 2 s window on CPU. |
| Clustering | `diarize/cluster.rs`, `seeds.rs`, `resegment.rs`, `multiturn.rs` | Seed windows, agglomerative clustering, re-cut of transcript lines at speaker changes, multi-turn splitting. Live pass every 20 s with a 4 s budget, final pass with a 42 s budget. |
| Per-meeting speaker table | `speakers.rs`, `MeetingManifest.speakers` | `s1`, `s2`, ... ids. `NameSource` is `CallApp`, `Calendar`, `User` or `Voice`. Lines point at an id. The table is derived from `speakers.ndjson` evidence on every rebuild. |
| Voice bank with several prototypes per speaker | `voiceprints/bank.rs` | k-means sub-centroids, channel-bias removal, S-norm, anti-poisoning guards. Used to refine call-app names. |
| Audio cutting | `voiceprints/wav.rs` (`WavSpanReader`) | Reads a time span from `system.wav`. |
| Playback | `src/history/playback.rs`, `rodio` | Used by History. |
| Download plumbing | `model.rs::install`, `src/net`, HF mirror rules in `docs/downloads.md` | Resumable, checksummed, proxy-aware. |

The model is the same family the sherpa-onnx references point to, so no new
model and no sherpa-onnx dependency is needed for the first release. Hex
deliberately runs ONNX through `tract` (no C++ build, works on Windows ARM64
and Linux ARM64). Adding the sherpa-onnx C++ library would break that.

## What is missing

1. **Voices are never kept.** The module header, the labs text, and AGENTS.md
   say embeddings live in RAM for one meeting and "no voiceprints are saved or
   reused". Recognising someone in a later meeting needs the opposite. This is
   a deliberate product and privacy reversal, not a bug fix (see Privacy).
2. **No way to name a voice cluster.** `Speaker 1` can't be renamed in the
   Meetings pane or the CLI. The evidence file has a `Correction` type for
   user fixes, but nothing records one and it only knows call-app
   participants, not voice clusters.
3. **No audio clips to tag from.** Nothing picks a good sample of a speaker or
   lets the user play it.
4. **Only the remote track is separated.** Diarization reads `system.wav`.
   `microphone.wav` is always `You`. An in-person meeting recorded on one
   microphone comes out as one person. This is the largest gap for "I'm
   recording a meeting with Hex".
5. **Overlapping speech is skipped.** Overlaps and short grunts abstain to
   `Them`. That is correct behaviour for a clustering approach and stays in
   scope as a known limit.
6. **No accuracy measurement.** The tests are unit tests and env-gated replays.
   There is no speaker-ID error rate or false-accept rate to tune a
   cross-meeting threshold against.

## Design

### Terms

- **Cluster**: anonymous voice inside one meeting (`Speaker 2`).
- **Profile**: a named voice stored on this device, with a few prototype
  embeddings.
- **Tag**: the user's act of naming a cluster, optionally "and remember".
- **Match**: Hex linking a cluster to a profile in a later meeting.

### Data

`<app data>/voices/profiles.json`, owner-only (0600), written atomically via
`durable`, path from `app_paths` (never `dirs`).

```ts
{
  version: 1,
  model: "3dspeaker_campplus.53cab20ba8f2eb2f",   // embedding space the vectors belong to
  profiles: [{
    id: "p_<random 8 bytes hex>",
    name: "Alice",                                // cleaned by SpeakerName::parse
    is_me: false,                                 // the owner's own voice (in-person "which one is you?")
    prototypes: ["<base64 f32x192>", ...],        // at most 5, L2-normalised, derived from `labelled`
    labelled: ["<base64 f32x192>", ...],          // up to 24 embeddings of spans the user tagged: the ground truth
    auto: ["<base64 f32x192>", ...],              // up to 8 from very-confident automatic matches, evicted first
    speech_ms: 184000,                            // total enrolled speech, for confidence
    created_ms, updated_ms,
    sources: [{ meeting: "<id>", from_ms, to_ms }] // spans, not audio; lets a model change re-embed
  }]
}
```

- Embeddings only. No audio is stored. This keeps the "never persist captured
  audio" rule intact.
- The file records the model pin. If the pinned model changes, profiles are
  re-embedded from `sources` when that meeting's audio still exists, and are
  otherwise marked "needs re-tagging" in the UI. Never compare vectors from
  different models.
- `MeetingManifest.speakers[]` gains `profile?: "p_..."` and a new
  `from: "voiceprint"` value. The profile id is a pointer, not biometric data.
  Manifests stay free of vectors.
- In RAM the vectors reuse `Embedding` (zeroize on drop, no `Debug`, no
  `Serialize`). Serialisation lives in one new module, so there is one place
  to audit.

### Matching algorithm

Run after clustering in the final pass (and live, with a looser budget).

1. For each cluster with at least `MIN_MATCH_MS` of clean solo speech
   (start at 6 s), take its centroid and sub-centroids.
2. Score against each profile: cosine to the nearest prototype, normalised by
   the existing S-norm cohort code in `voiceprints/bank.rs` so scores are
   comparable across channels (a Zoom call and a room mic give different raw
   cosines).
3. Decide with a margin, not a bare threshold:
   - **Tag**: best score at least `T_ACCEPT` and at least `MARGIN` above the
     runner-up. The name is written to the transcript, exports and CLI at
     once. The user is not asked and nothing needs confirming.
   - **Soft tag**: between `T_SUGGEST` and `T_ACCEPT`. The transcript shows
     `Alice?` so a likely match is not lost, but the voice is not added to the
     **Who spoke?** card and nobody is interrupted. Plain-text exports and the
     CLI keep `Speaker N`. Clicking the label confirms or corrects it, which
     is optional.
   - **Unknown**: below `T_SUGGEST`. The voice is added to the **Who spoke?**
     card for the user to name.
4. Two clusters in one meeting never take the same profile. Higher score wins,
   the other abstains.
5. Thresholds start as placeholders and are set from Phase 0 measurements,
   not from guesses. Prefer false-reject over false-accept: a wrong name in a
   transcript is worse than `Speaker 2`.

What the profile learns from:

- **Labelled** evidence comes only from spans the user tagged or corrected.
  Prototypes are rebuilt from it. This is the ground truth.
- **Auto** evidence comes from automatic matches, but only the very sure ones:
  score at least `T_ENROLL` (above `T_ACCEPT`), clear margin, at least 6 s of
  clean solo speech, and no second profile close behind. At most 8 are kept
  and they are evicted before any labelled embedding. This lets a profile
  follow a new microphone or a cold without the user re-tagging, while one
  wrong match cannot rewrite the profile: labelled evidence always outweighs
  it, and Fix (below) deletes the auto evidence that meeting added.
- Soft tags and unknown voices never feed a profile until the user names
  them.

Only voices the user named are stored. A voice the user skips stays anonymous
in that meeting and is not kept, so Hex never accumulates voiceprints of people
the user chose not to tag.

### Self-calibration and the automatic test set

The thresholds (`T_ACCEPT`, `T_SUGGEST`, `T_ENROLL`, `MARGIN`) start from
defaults measured on public corpora (Phase 0). After that, the user's own
tagging is the test set, captured automatically:

- Every tag and correction already says "this span is this person". Hex keeps
  those as `labelled` embeddings (above). No one records anything extra.
- With two or more tagged people, Hex scores each labelled embedding against
  its own profile (same person) and against the others (different people)
  using leave-one-out: the embedding under test is left out of its profile.
  That gives this user's real same-person and different-person score
  distributions for their microphone and their meetings.
- Hex moves `T_ACCEPT` and `T_SUGGEST` toward the point where measured
  false accepts stay under a fixed target (start: 1 in 200 tagged turns),
  clamped inside a safe band around the defaults so a tiny sample can't make
  the matcher reckless. It does nothing until each profile has at least 8
  labelled embeddings.
- `hex voices check` prints the result: per-person leave-one-out accuracy,
  false-accept estimate, and which pairs of people sound alike. Counts and
  percentages only, never vectors or audio. The Voices pane shows the same.
- It needs no audio to be kept, since the embeddings are what is stored. It
  only needs the audio at the moment of tagging, when the span is embedded.
- Where Hex records the result: a `calibration` block in `profiles.json`
  (the computed thresholds and the sample counts they came from).

This data never leaves the device and is never copied into the repo, test
fixtures or logs, which matches the AGENTS.md rule against committing private
voices and the privacy section below.

### Choosing sample clips

What the user sees for an untagged voice: the sentence that person said, a
play button, and a name field. Example: a card for `Speaker 2` reads
"Okay, let's meet tomorrow" with a play button; the user listens and types
John.

For each untagged cluster, offer up to 3 candidates, best first, so the user
can play another if the first is too short to recognise:

- one whole transcript sentence (a `TranscriptEntry`, or a sentence inside a
  long one using its word timings), so the clip and the text on the card are
  the same words,
- one speaker only: no overlap with another cluster's seed or the local-mic
  floor (evidence the diarizer already computes),
- 2 to 6 s, padded 150 ms at each end and cut at word boundaries. Too-short
  lines ("yeah", "ok") are never offered,
- highest cosine to the cluster centroid, with the three candidates spread
  apart in time.

Size: the clip is 16 kHz mono 16-bit, which is 32 KB per second, so a typical
3 s sentence is about 100 KB and the 6 s cap is about 190 KB. Hex cuts it from
the meeting's WAV in memory and plays it; nothing is written to disk. "Save
clip as .wav" is a separate user action (Phase 1 CLI: `clip --out`).

If the meeting's audio has expired (`audio_removed_at_ms`), the play buttons
are disabled, the sentence text is still shown, and naming still works.

### Asking the user: the "Who spoke?" card

Tagging starts from Hex, not from the user hunting for a menu:

- The card lists only voices Hex does not know. A voice that matches a stored
  profile at `T_ACCEPT` is named automatically and has no row. If every voice
  in the meeting is known, no card appears and nobody is asked anything.
- When a meeting finishes with one or more unknown voices, the meeting shows
  the **Who spoke?** card: one row per unknown voice with its sentence, play
  button and name field. The name field suggests people already stored in
  Voices (for the case where a known person sounded different today). A `Skip`
  leaves the voice as `Speaker N` and stores nothing; the card stays reachable
  from the transcript (click any `Speaker N` label).
- A soft match (`Alice?`) is shown in the transcript but does not appear on the
  card. Clicking it confirms or corrects it, which is optional.
- **Fix**: clicking any automatic name opens it with "Not Alice". Choosing it
  removes the automatic evidence that meeting added to Alice's profile, and
  moves the voice to the card as unknown, so a wrong auto-tag is one click to
  undo.
- Rows are ordered by how much each voice spoke, so the main people are
  asked first and a one-line interjection is last.
- "Remember this voice" sits on each row and is ticked by default (see
  Privacy). It is shown, not hidden, so the user can untick it for a
  one-off guest.
- In an in-person meeting, the first row is "Which one is you?" (see below).

### Naming and corrections

The speaker table is derived. `speakers/evidence.rs` states that the table and
each line's speaker are "worked out from the evidence, whole, every time, and
are never edited by hand; what the user corrects is the evidence". It already
has `Correction::Named` and `Correction::Said` and a `correct()` writer that
nothing calls yet (`expect(dead_code, reason = "nothing records a correction
yet")`), but both are keyed by a call-app `ParticipantKey`, which a voice
cluster doesn't have. So user naming follows that rule instead of rewriting
`manifest.speakers`:

- Add `Correction::VoiceNamed { during: Interval, name }`: "whoever spoke in
  this span is Alice". The span is the clip the user listened to or the line
  they clicked. On every rebuild the cluster that covers most of that span
  takes the name (`NameSource::User`).
- **Merge** needs no new type: two anchors with the same name are one speaker.
  This matters because clustering over-splits.
- Add `Correction::VoiceSaid { during, by }`: this line is Alice (or "not
  sure"). This is **reassign line**.
- **Forget voice** deletes a profile (Phase 2) and doesn't touch corrections.

Because corrections are anchored by time, not by cluster number, they survive
**Transcribe again**, a `DIARIZER_VERSION` bump, and a different cluster count,
which is exactly where a hand-edited table would break. Rebuilding runs
through the same `name_transcript_timed` path, then Markdown is refreshed
only while Hex wrote it, and the summary and chapters are cleared the way a
line deletion clears them (they may quote `Speaker 2`), with an offer to
regenerate. Guard rails: an anchor that overlaps two clusters equally names
neither and the pane says so; two different names on one cluster keep the
newest.

Today `naming.rs` names nothing unless the meeting has call-app evidence, and
audio-only diarization runs on a separate path (`diarize/`). Phase 1 must make
that path read corrections too, and must create the evidence file for
meetings that have none. Check this first; it decides how much of Phase 1 is
plumbing.

`speakers.ndjson` holds times and names only, never vectors, so the existing
"no biometric bytes in `speakers.ndjson`" rule still holds.

### In-person and single-microphone meetings

Today everything on the mic track is `You`.

- Cluster `microphone.wav` with the same pipeline.
- Hex asks which voice is the user's. Until the user has said so, no cluster
  is assumed to be them (the loudest voice on a room mic is not necessarily the
  owner): all clusters are `Speaker N`, and the **Who spoke?** card opens with
  "Which one is you?" and the same sentence-and-play rows. The user picks
  their own row and tags the other voices by name.
- The chosen row becomes a profile flagged `is_me`. In later meetings the
  cluster that matches it is labelled `You` automatically, so Hex only asks
  about the other voices.
- If the user is on a call, `You` is still the microphone as today. The
  `is_me` profile also lets Hex recognise the owner's voice when a second
  person shares the microphone.
- Echo of remote speech into the mic is already handled by
  `src/meeting/echo.rs`; clusters made only of echo must not become speakers.
- Gate: only when the mic track has at least two sustained voices. A solo
  recording stays `You` exactly as today.

### Models and low-end machines

- Phase 1 to 4 use the CAM++ model Hex already downloads (28 MB, one time).
  Nothing new to download.
- Cost per meeting is a few thousand 2 s windows at about 12 ms each, then
  clustering on small matrices. Matching is clusters x profiles x 5
  dot products, which is negligible.
- Run the final pass at background priority (`transcription/background_priority`)
  and yield to dictation. The existing 42 s budget stays; on timeout the
  transcript keeps `Speaker N` and names are retried by a **Re-identify
  speakers** action.
- Optional later: a better embedding model behind the same `PinnedModel`
  mechanism if Phase 0 shows CAM++ is the weak link. Candidates in the
  sherpa-onnx release list are WeSpeaker ResNet34 and 3D-Speaker ERes2Net. Only
  add one if it improves speaker-ID error on the Phase 0 set by a margin that
  justifies a second download. Keep one model per install.
- Optional later: a segmentation model (pyannote-segmentation-3.0, int8 about
  1.5 MB through sherpa-onnx) for real overlap detection. It needs a tract
  port and validation, so treat it as research, not a commitment.

### Privacy

A stored voiceprint is biometric data, and other people's voices are stored
without those people being present to consent. The plan treats this as the
main design constraint:

- A new Lab, `labs.voice_profiles` ("Remember voices"), off by default, per
  the Labs rule. It requires Speaker diarization to be on. Gate the work where
  it starts (the matcher and the profile writer), not only the UI.
- Turning the Lab on shows one acknowledgement the user must accept: what is
  stored (numbers derived from a voice, no audio), where (a plain JSON file
  on this device), that anything running as the user can read it, and that
  the user is responsible for telling the people they record. Accepting is
  recorded in settings (`labs.voice_profiles_acknowledged`), with its CLI key,
  and the Lab does nothing until it is set. "Remember this voice" is then
  ticked by default on every naming row, because the user has acknowledged.
- Everything stays on the device. No profile is uploaded, synced, put in
  `hex mcp` output, the local API, exports, History, or logs. Logs record
  counts and decisions, never names or vectors. `SpeakerName` already prints
  without its text; profile ids are random and not derived from the name.
- Per-profile **Forget** and **Forget all voices** in the pane and CLI.
  Turning the Lab off stops matching and recording. It asks whether to also
  delete stored profiles, and by default does not delete without asking.
- The file is plain JSON, owner-only (0600). That is the decided format and
  matches the rest of Hex's local data (History, meetings). It is readable by
  anything running as the user, so the first-enable text says so.
- Update AGENTS.md "Privacy & data liability", the module headers in
  `diarize/mod.rs`, `voiceprints.rs`, `voiceprints/bank.rs`, and the
  Speaker diarization labs description in the same PR. The current text
  becomes false the moment profiles exist, and the labs text is a user-facing
  promise ("no voiceprints are saved or reused").
- AGENTS.md reserves `.github/`, updater and signing files for Dax. This work
  touches none of them, but the privacy-invariant edit should be reviewed by a
  maintainer before merge.

## Phases

Each phase ships independently behind Labs and is useful on its own.

### Phase 0: measurement (about 3 days)

Without this, every default threshold is a guess. Nobody has to record a test
set.

- Build an env-gated replay harness in the style of
  `echo_replay_tests.rs`: `HEX_VOICE_CORPUS=<dir>` of labelled WAVs. It prints
  speaker-ID accuracy, false-accept rate at fixed thresholds, and diarization
  error rate (DER).
- Data comes from public corpora, downloaded by whoever runs the harness and
  kept out of the repo: VoxConverse and AMI (AMI includes far-field room
  microphones, which is the in-person case), and VoxCeleb for the
  same-person and different-person score distributions. These are labelled
  already; no one records or tags anything.
- Conditions to cover: call-compressed audio (re-encode the corpora through
  Opus at call bitrates), a room microphone (AMI far-field), a headset (AMI
  headset mix), 2, 4 and 8 speakers, short turns.
- Produce the default `T_ACCEPT`, `T_SUGGEST`, `T_ENROLL`, `MARGIN` and
  `MIN_MATCH_MS`, and the call-versus-room difference.
- Decide whether CAM++ is good enough, for calls and for a single room
  microphone, or whether a second model is worth the download.
- Exit: a table in `docs/` with numbers, and a go or no-go on Phase 4.
- The user's own meetings are not used here. They can't be: the privacy rules
  keep them on the device and out of the repo. Their role is per-user
  calibration (Phase 2), which needs no manual recording either.

### Phase 1: name and hear speakers inside one meeting (about 1.5 weeks)

No biometric data is stored. This alone answers "tag who spoke what".

- Clip picker (`diarize/clips.rs`): returns up to 3 clips per cluster with
  start, end, text and a quality score. Unit tests with synthetic embeddings.
- `Correction::VoiceNamed` and `Correction::VoiceSaid` in `evidence.rs`, a
  `meeting/speaker_edit.rs` entry point that calls `correct()`, re-runs
  `name_transcript_timed` and refreshes Markdown. Same refusal enum pattern
  as `edit.rs` (recording, transcribing, busy, ...). Remove the
  `expect(dead_code)` on `correct`.
- Check names survive Transcribe again and `DIARIZER_VERSION` bumps (test
  with a cluster count that changes between runs).
- Clip picker returns sentence-aligned clips as above, with a size cap
  (6 s) and a test that no clip exceeds it or overlaps another speaker.
- UI in `src/rune_ui/meetings/`: the **Who spoke?** card, and the `Speaker 2`
  label as a control that opens the same rows (play button, sentence text,
  name field with autocomplete from names in other meetings, merge). Use
  `rune-kit` components, tokens, `tr` in every language, AccessKit names,
  update goldens (`docs/design-system.md` section Verification).
- CLI parity: `hex meetings speakers <id>`, `hex meetings speakers name <id>
  <speaker> <name>`, `... merge`, `... clip <speaker> --out file.wav`. Add
  `hex settings` keys for any new persisted setting
  (`every_persisted_setting_has_a_cli_key`). Bump the transcript CLI schema
  version if `speakers[].from` gains a value.
- Lab: reuse `labs.speaker_diarization`. No new switch yet.
- Exit: on a recorded 3-person call, Hex shows each voice's sentence, the user
  plays it, types a name, and sees it in the transcript, Markdown export and
  CLI JSON. Every clip is under 200 KB and plays without a file on disk.

### Phase 2: remember voices (about 2 weeks)

- `voices/profiles.json` store, serialisation module, atomic writes, model-pin
  check, delete and re-embed paths.
- Lab `labs.voice_profiles` (keys, description, card, i18n for every language,
  `HEX_UPDATE_LABS_JSON=1 scripts/check labs::web`, `bun test` in `site/`).
- "Remember this voice" tick on each **Who spoke?** row, default on, enrolment
  from confirmed spans only. The acknowledgement dialog and its setting.
- Matcher in the final pass, then live pass. Tag, soft tag and unknown
  states. `from: "voiceprint"` in the speaker table. Tags are written
  without asking. Soft tags show `Alice?` in the pane only and are never
  written to exports or the CLI until confirmed.
- Self-calibration and `hex voices check` as described above; `labelled` and
  `auto` evidence, the `Fix` action.
- Voices pane (list, rename, merge two profiles, forget, forget all) and CLI
  `hex voices list|forget|forget-all`. Never print vectors.
- Update the privacy text everywhere listed above.
- Tests: store round-trip and corruption (settings-resilience rule: a bad
  file never blocks launch, backs up to `profiles.json.unreadable-<sha>`),
  zeroize and no-Debug checks, two clusters never share a profile, soft tags
  and unknown voices never feed a profile, `auto` evidence is capped and
  evicted first and `Fix` removes it, calibration stays inside its clamp and
  does nothing under 8 labelled embeddings, Lab off writes nothing and matches nothing.
- Exit: name Alice in meeting A. In meeting B (new recording, same mic) Alice
  is tagged automatically with no card row, and the card asks only about a
  newcomer. A stranger is not tagged as Alice at the Phase 0
  false-accept target.

### Phase 3: in-person and single-microphone meetings (about 2 weeks, may run beside Phase 2)

- Cluster the mic track under the gate described above.
- "Which one is you?" prompt and `is_me` profile (Phase 2's store), as above.
- Handle echo and local-versus-remote disagreement; reuse
  `echo.rs` and the local floor.
- Exit: a recorded 4-person room meeting on a laptop mic gives 4 separable
  speakers with the Phase 0 DER target, and a solo recording is unchanged.
- This is the riskiest phase for accuracy, and it is required. Phase 0
  therefore measures room-microphone separation first. If CAM++ is too weak
  there, Phase 4's second embedding model moves up and becomes a Phase 3
  dependency instead of an option.
- Phase 3's mic-track clustering and clip tagging depend only on Phase 1, so
  they can run beside Phase 2. The `is_me` profile needs Phase 2's profile store,
  so it lands after it. Until then, Phase 3 tags the in-person voices per
  meeting with the same card.

### Phase 4: quality (optional, scoped by Phase 0)

- Second embedding model if justified.
- Overlap-aware segmentation.
- "Re-identify speakers" action that re-runs matching on old meetings after a
  profile is added ("I just named Alice, tag her in last week's meetings").
  Cheap, because the cluster centroids can be recomputed from retained audio
  only, so it is limited to meetings whose audio is still kept.

## Risks

| Risk | Mitigation |
| --- | --- |
| Wrong name shown for a stranger | Margin plus accept threshold from measured data, soft `Alice?` band below accept, two clusters never share a profile, only the user's tags are ground truth, automatic evidence is capped, and one-click Fix. Because the user is not asked about known voices, a wrong auto-tag can go unnoticed; this is why `T_ACCEPT` is set for few false accepts, not few misses. |
| Same person scores differently across Zoom, headset and room | S-norm cohort scoring, several prototypes per profile, enrol across more than one meeting. Phase 0 measures this per condition. |
| Over-splitting (one person becomes `Speaker 2` and `Speaker 5`) | Merge action, and a merge enrols both clusters into one profile. |
| Short remarks ("yeah", "ok") get no speaker | Existing abstention stays. They keep `Them` or the neighbouring speaker rule already in `handoff.rs`. |
| Model change invalidates profiles | Model pin stored in the file, re-embed from source spans while audio exists, otherwise ask to re-tag. |
| Biometric data liability | Lab off by default, explicit acknowledgement before it does anything, local only, no audio stored, forget controls, privacy text updated and reviewed. |
| Slow or low-RAM machine | Existing budgets and cancellation, background priority, no new model in Phases 1 to 3, matching is trivial work. Measure on a 4 GB dual-core machine in Phase 0. |
| 800-line file limit (`scripts/code-shape.py`) | New code goes in new files (`clips.rs`, `speaker_edit.rs`, `profiles/`). `speakers.rs` is already 686 lines and `voiceprints.rs` is at 804, so do not grow them. |

## Decisions and what is still open

Decided:

1. Storing voiceprints is acceptable. The maintainer review of the AGENTS.md
   privacy edit still applies, since that file is shared with other
   contributors.
2. Plain owner-only JSON, no encryption.
3. Calls and in-person meetings are both required.
4. "Remember this voice" is ticked by default, backed by a one-time
   acknowledgement when the Lab is turned on.
5. Hex asks "Which one is you?" in in-person meetings, and the user tags the
   other voices from a sentence sample.
6. The sample is the whole sentence the person said, 2 to 6 s, under 200 KB,
   cut in memory and not stored.
7. No hand-recorded test set. Defaults come from public corpora; per-user
   thresholds come from the user's own tags, on the device.
8. Known voices are tagged automatically, with no per-meeting confirmation.
   Only unknown voices are asked about.

Still open:

1. Is the target of 1 false accept per 200 tagged turns right? A stricter
   target misses more known voices (they fall to `Alice?` or the card); a
   looser one shows more wrong names. Phase 0 will give numbers to choose with.
2. Should the acknowledgement also be re-asked after a major change, such as a
   new embedding model that re-embeds stored profiles? Assumed yes, once.

## Verification checklist per phase

- `scripts/check meeting::speakers` and the filters for every new module.
- `scripts/check labs control::settings every_lab_card_string_has_every_language`
  when a Lab is added; regenerate `site/src/labs.json`; `bun test` in `site/`.
- `cargo clippy --locked --bin hex -- -D warnings`.
- `python3 scripts/code-shape.py` after adding files.
- `--snap` goldens for every changed pane.
- `HEX_AUDIO_FIXTURE=<wav>` for any audio-driven test. No live audio in tests.
- A manual run on a low-end machine with the Lab on, recording a 30 minute
  call, watching RSS and the time to the final speaker pass.
