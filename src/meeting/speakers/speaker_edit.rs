//! Post-meeting speaker identification ("Who spoke?"), voice profile
//! enrolment, one-click Fix ("Not <name>"), and in-memory clip playback.
//!
//! Keeps meeting state derived: naming writes `Correction::VoiceNamed` into
//! `speakers.ndjson` (surviving retranscribe and `DIARIZER_VERSION` bumps),
//! updates `manifest.speakers` atomically, refreshes Hex-owned Markdown, and
//! optionally enrolls 1–3 clean CAM++ embeddings into `voices/profiles.json`.
//! Audio clips are read from `<meeting>/system.wav` strictly in memory and
//! never written to disk.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use rodio::Player;
use rodio::buffer::SamplesBuffer;

use super::clips::{SpeakerClipCandidate, pick_clips_for_speaker, speaker_speech_ms};
use super::evidence::{self, Correction, Interval};
use super::fbank::SAMPLE_RATE;
use super::model;
use super::profiles::{ProfileStore, ProfileSummary};
use super::voiceprints::{WavSpanReader, shared_embedder};
use super::{NameSource, SpeakerId, SpeakerName, VoiceCluster};
use crate::meeting::delete::plausible_id;
use crate::meeting::notes::InProgress;
use crate::meeting::{
    MeetingSource, MeetingStatus, TranscriptEntry, final_transcript_exists, meeting_is_active,
    notes_file, read_manifest, read_ndjson, root, write_manifest,
};

static CLIP_GENERATION: AtomicU64 = AtomicU64::new(0);
const CLIP_MAX_MS: u64 = 6_000;
const CLIP_CHECK: Duration = Duration::from_millis(16);
const CLIP_DRAIN: Duration = Duration::from_millis(100);

/// An unnamed voice cluster waiting for the user in the **Who spoke?** card.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnknownVoice {
    pub speaker_id: SpeakerId,
    pub cluster: VoiceCluster,
    pub speech_ms: u64,
    pub clips: Vec<SpeakerClipCandidate>,
}

/// A named speaker (either auto-matched from a voice profile or tagged by the user).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NamedVoice {
    pub speaker_id: SpeakerId,
    pub name: SpeakerName,
    pub from: NameSource,
    #[allow(dead_code)]
    pub profile_id: Option<String>,
    #[allow(dead_code)]
    pub speech_ms: u64,
}

/// Both unnamed and named voices in a finished meeting.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MeetingVoices {
    pub unknown: Vec<UnknownVoice>,
    pub named: Vec<NamedVoice>,
}

/// Inspects a finished meeting for unnamed voice clusters and recognized voices.
pub fn inspect_meeting(id: &str) -> Option<MeetingVoices> {
    if !plausible_id(id) {
        return None;
    }
    let directory = root().ok()?.join(id);
    inspect_in(&directory)
}

pub(super) fn inspect_in(directory: &Path) -> Option<MeetingVoices> {
    let manifest = read_manifest(directory).ok()?;
    if manifest.status != MeetingStatus::Complete || manifest.speakers.is_empty() {
        return None;
    }
    let entries = read_ndjson::<TranscriptEntry>(&directory.join("transcript.ndjson")).ok()?;
    let mut unknown = Vec::new();
    let mut named = Vec::new();
    for spk in &manifest.speakers.0 {
        let speech_ms = speaker_speech_ms(&entries, &spk.id);
        match (&spk.name, &spk.voice, spk.from) {
            (None, Some(cluster), NameSource::Voice) => {
                let clips = pick_clips_for_speaker(&entries, &spk.id);
                unknown.push(UnknownVoice {
                    speaker_id: spk.id.clone(),
                    cluster: cluster.clone(),
                    speech_ms,
                    clips,
                });
            }
            (Some(name), _, from) => {
                named.push(NamedVoice {
                    speaker_id: spk.id.clone(),
                    name: name.clone(),
                    from,
                    profile_id: spk.profile.clone(),
                    speech_ms,
                });
            }
            _ => {}
        }
    }
    // Ask about whoever spoke the most first.
    unknown.sort_by_key(|a| std::cmp::Reverse(a.speech_ms));
    named.sort_by_key(|a| std::cmp::Reverse(a.speech_ms));
    Some(MeetingVoices { unknown, named })
}

/// Assigns `raw_name` to `speaker_id` in finished meeting `id`, records a
/// time-anchored `Correction::VoiceNamed`, updates `manifest.json` and
/// Hex-owned Markdown, and optionally enrolls clean CAM++ embeddings into the
/// persistent voice profile store.
pub fn name_voice(
    id: &str,
    speaker_id: &SpeakerId,
    raw_name: &str,
    remember: bool,
) -> Result<String, String> {
    let name = SpeakerName::parse(raw_name)
        .ok_or_else(|| "Enter a valid speaker name (not You, Them, or Speaker N).".to_owned())?;
    let meetings_root = root().map_err(|e| format!("{e:#}"))?;
    name_voice_in(&meetings_root, id, speaker_id, name, remember, None)
}

pub(super) fn name_voice_in(
    meetings_root: &Path,
    id: &str,
    speaker_id: &SpeakerId,
    name: SpeakerName,
    remember: bool,
    store_override: Option<&Path>,
) -> Result<String, String> {
    if !plausible_id(id) {
        return Err("No meeting has that id.".into());
    }
    let directory = meetings_root.join(id);
    if !directory.join("manifest.json").is_file() {
        return Err("No meeting has that id.".into());
    }
    let _claim =
        InProgress::claim(id).ok_or_else(|| "Wait for notes to finish first.".to_owned())?;
    let mut manifest = read_manifest(&directory).map_err(|e| format!("{e:#}"))?;
    match meeting_is_active(&directory) {
        Some(false) => {}
        Some(true) => return Err("Wait for this meeting to finish first.".into()),
        None => return Err("Hex is still working on this meeting.".into()),
    }
    if manifest.status != MeetingStatus::Complete || !final_transcript_exists(&directory) {
        return Err("Only finished meetings can have speakers named.".into());
    }
    if manifest.speakers.find(speaker_id).is_none() {
        return Err("That speaker is no longer in this meeting.".into());
    }
    let entries = read_ndjson::<TranscriptEntry>(&directory.join("transcript.ndjson"))
        .map_err(|e| format!("{e:#}"))?;
    let clips = pick_clips_for_speaker(&entries, speaker_id);
    let anchor = clips
        .first()
        .map(|c| Interval::new(c.start_ms, c.end_ms))
        .or_else(|| longest_entry_span(&entries, speaker_id))
        .ok_or_else(|| "No spoken lines found for that speaker.".to_owned())?;

    evidence::correct(
        &directory,
        Correction::VoiceNamed {
            during: anchor,
            name: name.clone(),
        },
    )
    .map_err(|e| format!("couldn't save speaker correction: {e:#}"))?;

    let mut profile_id: Option<String> = None;
    if remember {
        let speech_ms = speaker_speech_ms(&entries, speaker_id);
        let embeddings = extract_speaker_embeddings(&directory, &entries, speaker_id, &clips);
        if !embeddings.is_empty() {
            let mut store = match store_override {
                Some(path) => ProfileStore::load_from(path),
                None => ProfileStore::load_default(),
            };
            let pid = store.enroll_labelled(
                name.clone(),
                embeddings,
                speech_ms,
                false,
                crate::desktop::events::now_ms(),
            );
            let saved = match store_override {
                Some(path) => store.save_to(path),
                None => store.save_default(),
            };
            if let Err(err) = saved {
                tracing::warn!(%err, meeting = id, "could not persist voice profile");
            } else {
                profile_id = Some(pid);
            }
        }
    }

    manifest.speakers.set_voice_identity(
        speaker_id,
        Some(name.clone()),
        NameSource::User,
        profile_id,
    );
    refresh_meeting_exports(&directory, &mut manifest, &entries)?;
    Ok(name.as_str().to_owned())
}

/// One-click Fix ("Not <name>"): rolls back automatic voiceprint evidence this
/// meeting added, records `Correction::VoiceExcluded`, and reverts the speaker
/// back to anonymous `Speaker N` so it returns to **Who spoke?**.
pub fn reject_auto_match(id: &str, speaker_id: &SpeakerId) -> Result<(), String> {
    let meetings_root = root().map_err(|e| format!("{e:#}"))?;
    reject_auto_match_in(&meetings_root, id, speaker_id, None)
}

pub(super) fn reject_auto_match_in(
    meetings_root: &Path,
    id: &str,
    speaker_id: &SpeakerId,
    store_override: Option<&Path>,
) -> Result<(), String> {
    if !plausible_id(id) {
        return Err("No meeting has that id.".into());
    }
    let directory = meetings_root.join(id);
    if !directory.join("manifest.json").is_file() {
        return Err("No meeting has that id.".into());
    }
    let _claim =
        InProgress::claim(id).ok_or_else(|| "Wait for notes to finish first.".to_owned())?;
    let mut manifest = read_manifest(&directory).map_err(|e| format!("{e:#}"))?;
    match meeting_is_active(&directory) {
        Some(false) => {}
        Some(true) => return Err("Wait for this meeting to finish first.".into()),
        None => return Err("Hex is still working on this meeting.".into()),
    }
    let Some(spk) = manifest.speakers.find(speaker_id).cloned() else {
        return Err("That speaker is no longer in this meeting.".into());
    };
    let entries = read_ndjson::<TranscriptEntry>(&directory.join("transcript.ndjson"))
        .map_err(|e| format!("{e:#}"))?;
    let clips = pick_clips_for_speaker(&entries, speaker_id);
    let anchor = clips
        .first()
        .map(|c| Interval::new(c.start_ms, c.end_ms))
        .or_else(|| longest_entry_span(&entries, speaker_id));

    if let Some(pid) = spk.profile.as_deref() {
        let mut store = match store_override {
            Some(path) => ProfileStore::load_from(path),
            None => ProfileStore::load_default(),
        };
        if store.remove_auto_for_meeting(pid, id) > 0 {
            let _ = match store_override {
                Some(path) => store.save_to(path),
                None => store.save_default(),
            };
        }
        if let Some(during) = anchor {
            evidence::correct(
                &directory,
                Correction::VoiceExcluded {
                    during,
                    profile: pid.to_owned(),
                },
            )
            .map_err(|e| format!("couldn't save exclusion: {e:#}"))?;
        }
    }

    // Revert to anonymous cluster label so the Who spoke? card asks again.
    if spk.voice.is_some() {
        manifest
            .speakers
            .set_voice_identity(speaker_id, None, NameSource::Voice, None);
    } else {
        let vc = VoiceCluster::numbered(1).expect("1 is valid");
        manifest
            .speakers
            .set_voice_identity(speaker_id, None, NameSource::Voice, None);
        if let Some(slot) = manifest.speakers.0.iter_mut().find(|s| s.id == *speaker_id) {
            slot.voice = Some(vc);
        }
    }
    refresh_meeting_exports(&directory, &mut manifest, &entries)?;
    Ok(())
}

/// Returns summaries of all saved voice profiles (names & counts only; never vectors).
pub fn saved_profiles() -> Vec<ProfileSummary> {
    ProfileStore::load_default().summaries()
}

/// Forgets one saved voice profile by id.
pub fn forget_profile(profile_id: &str) -> Result<bool, String> {
    let mut store = ProfileStore::load_default();
    let removed = store.forget(profile_id);
    if removed {
        store.save_default().map_err(|e| format!("{e:#}"))?;
    }
    Ok(removed)
}

/// Forgets every saved voice profile.
#[allow(dead_code)]
pub fn forget_all_profiles() -> Result<usize, String> {
    let mut store = ProfileStore::load_default();
    let removed = store.forget_all();
    if removed > 0 {
        store.save_default().map_err(|e| format!("{e:#}"))?;
    }
    Ok(removed)
}

/// Plays `[start_ms, end_ms]` of meeting `id`'s `system.wav` strictly from
/// memory on a background thread. Calling again or calling [`stop_clip`] stops
/// the previous clip cleanly.
pub fn play_clip(id: &str, start_ms: u64, end_ms: u64, wake: impl Fn() + Send + 'static) {
    let generation = CLIP_GENERATION.fetch_add(1, Ordering::AcqRel) + 1;
    let id = id.to_owned();
    let _ = thread::Builder::new()
        .name("hex-speaker-clip".into())
        .spawn(move || {
            let _ = play_clip_blocking(&id, start_ms, end_ms, generation);
            wake();
        });
}

/// Stops any currently playing speaker sample clip.
pub fn stop_clip() {
    CLIP_GENERATION.fetch_add(1, Ordering::AcqRel);
}

fn play_clip_blocking(id: &str, start_ms: u64, end_ms: u64, generation: u64) -> Result<(), String> {
    if !plausible_id(id) || crate::audio::audio_output_disabled() {
        return Ok(());
    }
    let directory = root().map_err(|e| format!("{e:#}"))?.join(id);
    let clamped_end = end_ms.min(start_ms.saturating_add(CLIP_MAX_MS));
    if clamped_end <= start_ms {
        return Ok(());
    }
    let mut wav = WavSpanReader::open(&directory.join("system.wav"))
        .ok_or_else(|| "Recording audio is unavailable.".to_owned())?;
    let (samples, _) = wav
        .read_range_ms(start_ms, clamped_end)
        .ok_or_else(|| "Could not read clip audio.".to_owned())?;
    if samples.is_empty() || CLIP_GENERATION.load(Ordering::Acquire) != generation {
        return Ok(());
    }
    let mut sink = crate::audio::open_default_output_sink()
        .map_err(|e| format!("No audio output is available: {e}"))?;
    sink.log_on_drop(false);
    if CLIP_GENERATION.load(Ordering::Acquire) != generation {
        return Ok(());
    }
    let player = Player::connect_new(sink.mixer());
    let seconds = samples.len() as f64 / SAMPLE_RATE as f64;
    let channels = std::num::NonZeroU16::new(1).expect("1 > 0");
    let rate = std::num::NonZeroU32::new(SAMPLE_RATE as u32).expect("rate > 0");
    player.append(SamplesBuffer::new(channels, rate, samples));
    let limit = Duration::from_secs_f64(seconds) + Duration::from_secs(3);
    let started = Instant::now();
    while !player.empty() {
        if CLIP_GENERATION.load(Ordering::Acquire) != generation {
            player.stop();
            return Ok(());
        }
        if started.elapsed() > limit {
            break;
        }
        thread::sleep(CLIP_CHECK);
    }
    let drained = Instant::now() + CLIP_DRAIN;
    while Instant::now() < drained {
        if CLIP_GENERATION.load(Ordering::Acquire) != generation {
            break;
        }
        thread::sleep(CLIP_CHECK);
    }
    Ok(())
}

fn refresh_meeting_exports(
    directory: &Path,
    manifest: &mut crate::meeting::MeetingManifest,
    entries: &[TranscriptEntry],
) -> Result<(), String> {
    write_manifest(directory, manifest).map_err(|e| format!("{e:#}"))?;
    crate::meeting::publish_transcript_files(directory, manifest, entries)
        .map_err(|e| format!("{e:#}"))?;
    let had_export = manifest
        .export_path
        .as_ref()
        .is_some_and(|path| path.exists());
    match crate::meeting::notes::rewrite_export_transcript(manifest, entries) {
        Ok(()) if had_export => manifest.export_error = None,
        Ok(()) => {}
        Err(error) => {
            tracing::warn!(%error, meeting = manifest.id, "could not refresh meeting Markdown");
            manifest.export_error = Some(error.to_string());
        }
    }
    notes_file::refresh(manifest);
    write_manifest(directory, manifest).map_err(|e| format!("{e:#}"))?;
    Ok(())
}

fn longest_entry_span(entries: &[TranscriptEntry], speaker_id: &SpeakerId) -> Option<Interval> {
    entries
        .iter()
        .filter(|e| e.source == MeetingSource::System && e.speaker.as_ref() == Some(speaker_id))
        .max_by_key(|e| e.end_ms.saturating_sub(e.start_ms))
        .map(|e| Interval::new(e.start_ms, e.end_ms))
}

fn extract_speaker_embeddings(
    directory: &Path,
    entries: &[TranscriptEntry],
    speaker_id: &SpeakerId,
    clips: &[SpeakerClipCandidate],
) -> Vec<super::campplus::Embedding> {
    let Some(model_path) = model::installed_or_kick_background() else {
        return Vec::new();
    };
    let Some(embedder) = shared_embedder(&model_path) else {
        return Vec::new();
    };
    let Some(mut wav) = WavSpanReader::open(&directory.join("system.wav")) else {
        return Vec::new();
    };
    let mut spans: Vec<(u64, u64)> = clips.iter().map(|c| (c.start_ms, c.end_ms)).collect();
    if spans.is_empty()
        && let Some(iv) = longest_entry_span(entries, speaker_id)
    {
        spans.push((iv.start_ms(), iv.end_ms()));
    }
    let mut out = Vec::new();
    for (s, e) in spans.into_iter().take(3) {
        if let Some((samples, _)) = wav.read_range_ms(s, e)
            && let Some(emb) = embedder.embed(&samples)
        {
            out.push(emb);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meeting::MeetingManifest;

    fn test_root(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hex-speaker-edit-{tag}-{}-{}",
            std::process::id(),
            crate::desktop::events::now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn base_manifest(id: &str) -> MeetingManifest {
        serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "id": id,
            "title": "Team sync",
            "status": "complete",
            "created_at_ms": 1_790_000_000_000_u64,
            "ended_at_ms": 1_790_000_120_000_u64,
            "duration_ms": 120_000,
            "system": {"file": "system.wav", "samples": 1_920_000, "dropped_packets": 0},
            "microphone": {"file": "microphone.wav", "samples": 1_920_000, "dropped_packets": 0},
            "error": null
        }))
        .unwrap()
    }

    #[test]
    fn name_and_reject_round_trip_without_audio() {
        let root = test_root("roundtrip");
        let id = "2026-12-21T10-00-00Z-abc123";
        let meeting_dir = root.join(id);
        std::fs::create_dir_all(&meeting_dir).unwrap();

        let mut manifest = base_manifest(id);
        let s1 = manifest
            .speakers
            .add_voice(VoiceCluster::numbered(1).unwrap());
        write_manifest(&meeting_dir, &manifest).unwrap();

        let entries = [TranscriptEntry {
            start_ms: 1_000,
            end_ms: 4_500,
            source: MeetingSource::System,
            text: "Let us finalize the Windows release today.".into(),
            speaker: Some(s1.clone()),
        }];
        let line = serde_json::to_string(&entries[0]).unwrap();
        std::fs::write(meeting_dir.join("transcript.ndjson"), format!("{line}\n")).unwrap();
        std::fs::write(
            meeting_dir.join("transcript.md"),
            "**Speaker 1**\n\nLet us finalize the Windows release today.\n",
        )
        .unwrap();

        let voices = inspect_in(&meeting_dir).unwrap();
        assert_eq!(voices.unknown.len(), 1);
        assert_eq!(voices.named.len(), 0);

        let store_path = root.join("profiles.json");
        let assigned = name_voice_in(
            &root,
            id,
            &s1,
            SpeakerName::parse("Priya").unwrap(),
            false,
            Some(&store_path),
        )
        .unwrap();
        assert_eq!(assigned, "Priya");

        let after_name = inspect_in(&meeting_dir).unwrap();
        assert_eq!(after_name.unknown.len(), 0);
        assert_eq!(after_name.named.len(), 1);
        assert_eq!(after_name.named[0].name.as_str(), "Priya");
        assert_eq!(after_name.named[0].from, NameSource::User);

        reject_auto_match_in(&root, id, &s1, Some(&store_path)).unwrap();
        let after_reject = inspect_in(&meeting_dir).unwrap();
        assert_eq!(after_reject.unknown.len(), 1);
        assert_eq!(after_reject.named.len(), 0);

        let _ = std::fs::remove_dir_all(&root);
    }
}
