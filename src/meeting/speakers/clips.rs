//! Sentence-aligned playable clip selection for unnamed voice clusters.
//!
//! Picks up to 3 clean, non-overlapping 2–6 s sentences per anonymous speaker
//! cluster so the **Who spoke?** card can show real text alongside a Play
//! button. Audio is cut from `<meeting>/system.wav` strictly in memory (<= 192
//! KB at 16 kHz mono PCM16) and never persisted separately.

use std::path::Path;

use super::SpeakerId;
use super::fbank::SAMPLE_RATE;
use super::voiceprints::WavSpanReader;
use crate::meeting::{MeetingSource, TranscriptEntry};

const MIN_CLIP_MS: u64 = 1_800;
const MAX_CLIP_MS: u64 = 6_000;
const PAD_MS: u64 = 150;
const MAX_CANDIDATES: usize = 3;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpeakerClipCandidate {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub speech_ms: u64,
}

/// Returns up to 3 clean sample clips for `speaker_id`, preferring whole
/// sentences between 2 and 6 seconds that don't overlap any other speaker.
pub fn pick_clips_for_speaker(
    entries: &[TranscriptEntry],
    speaker_id: &SpeakerId,
) -> Vec<SpeakerClipCandidate> {
    let other_spans: Vec<(u64, u64)> = entries
        .iter()
        .filter(|e| e.source == MeetingSource::System && e.speaker.as_ref() != Some(speaker_id))
        .map(|e| (e.start_ms, e.end_ms))
        .collect();

    let mut ranked: Vec<(i32, SpeakerClipCandidate)> = Vec::new();
    for entry in entries {
        if entry.source != MeetingSource::System || entry.speaker.as_ref() != Some(speaker_id) {
            continue;
        }
        let text = entry.text.trim();
        let word_count = text.split_whitespace().count();
        if word_count < 3 {
            continue;
        }
        let dur = entry.end_ms.saturating_sub(entry.start_ms);
        if dur < 1_000 {
            continue;
        }
        let overlaps_other = other_spans
            .iter()
            .any(|&(s, e)| s < entry.end_ms && e > entry.start_ms);
        if overlaps_other {
            continue;
        }
        let padded_start = entry.start_ms.saturating_sub(PAD_MS);
        let raw_end = entry.end_ms.saturating_add(PAD_MS);
        let clipped_end = raw_end.min(padded_start.saturating_add(MAX_CLIP_MS));
        let clip_dur = clipped_end.saturating_sub(padded_start);

        // Prefer 2.5–5.5 s utterances with 5–16 words.
        let mut score = 0_i32;
        if (MIN_CLIP_MS..=MAX_CLIP_MS).contains(&dur) {
            score += 40;
        }
        if (2_500..=5_500).contains(&dur) {
            score += 20;
        }
        if (5..=16).contains(&word_count) {
            score += 20;
        }
        score += (word_count.min(12) as i32) * 2;
        ranked.push((
            score,
            SpeakerClipCandidate {
                start_ms: padded_start,
                end_ms: clipped_end,
                text: text.to_owned(),
                speech_ms: clip_dur,
            },
        ));
    }

    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.start_ms.cmp(&b.1.start_ms)));

    let mut chosen: Vec<SpeakerClipCandidate> = Vec::new();
    for (_, cand) in ranked {
        if chosen.len() >= MAX_CANDIDATES {
            break;
        }
        // Spread candidates apart in time when possible.
        let too_close = chosen
            .iter()
            .any(|c| cand.start_ms.abs_diff(c.start_ms) < 8_000);
        if !too_close || chosen.is_empty() {
            chosen.push(cand);
        }
    }
    chosen
}

/// Computes total speaking time in ms for `speaker_id` across remote entries.
pub fn speaker_speech_ms(entries: &[TranscriptEntry], speaker_id: &SpeakerId) -> u64 {
    entries
        .iter()
        .filter(|e| e.source == MeetingSource::System && e.speaker.as_ref() == Some(speaker_id))
        .map(|e| e.end_ms.saturating_sub(e.start_ms))
        .sum()
}

/// Cuts `[start_ms, end_ms]` from `<meeting_dir>/system.wav` as 16 kHz mono
/// PCM16 WAV bytes (capped at 6 s / ~192 KB).
#[allow(dead_code)]
pub fn extract_wav_clip(directory: &Path, start_ms: u64, end_ms: u64) -> Option<Vec<u8>> {
    let clamped_end = end_ms.min(start_ms.saturating_add(MAX_CLIP_MS));
    if clamped_end <= start_ms {
        return None;
    }
    let mut wav = WavSpanReader::open(&directory.join("system.wav"))?;
    let (samples, _) = wav.read_range_ms(start_ms, clamped_end)?;
    if samples.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&(SAMPLE_RATE as u32).to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE as u32 * 2).to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for s in samples {
        let pcm = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(start_ms: u64, end_ms: u64, speaker: &str, text: &str) -> TranscriptEntry {
        TranscriptEntry {
            start_ms,
            end_ms,
            source: MeetingSource::System,
            text: text.to_owned(),
            speaker: SpeakerId::parse(speaker),
        }
    }

    #[test]
    fn prefers_clean_non_overlapping_sentence_within_cap() {
        let entries = vec![
            entry(0, 800, "s1", "Yeah ok"),
            entry(
                1_000,
                4_200,
                "s1",
                "Let us ship the release tomorrow morning.",
            ),
            entry(4_000, 7_000, "s2", "Sounds good to me thanks."),
            entry(
                20_000,
                32_000,
                "s1",
                "Here is a very long sentence that gets capped to six seconds cleanly.",
            ),
        ];
        let s1 = SpeakerId::parse("s1").unwrap();
        let clips = pick_clips_for_speaker(&entries, &s1);
        assert_eq!(clips.len(), 1);
        assert!(clips[0].text.contains("very long sentence"));
        assert!(clips[0].end_ms - clips[0].start_ms <= MAX_CLIP_MS);
    }
}
