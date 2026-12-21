//! Post-meeting **Who spoke?** card and recognized-voices strip.
//!
//! Surfaces unnamed voice clusters (`Speaker 1`, `Speaker 2`, …) ordered by
//! speaking time with a real sentence quote, in-memory Play/Stop button, name
//! field with one-click suggestions from remembered voices, and a **Remember
//! this voice** toggle (on by default). Also displays auto-recognized speakers
//! with a one-click **Not `<name>`** Fix action.

use std::collections::{HashMap, HashSet};

use rune::{El, TextEdit, col, row, text};
use rune_kit::{Button, ButtonVariant, ControlSize, TextInput};

use super::super::Ui;
use super::super::controls::{DESCRIPTION, Paint};
use super::super::platform::MeetingRequest;
use super::{Meeting, ask, length};
use crate::meeting::{MeetingVoices, NameSource, ProfileSummary, SpeakerId};

/// Per-pane transient UI state for naming unknown speakers.
#[derive(Default)]
pub(in crate::rune_ui) struct State {
    /// Draft text inputs keyed by `<meeting_id>:<speaker_id>`.
    drafts: HashMap<String, TextEdit>,
    /// Speakers whose "Remember this voice" toggle the user explicitly turned off.
    dont_remember: HashSet<String>,
    /// Currently playing sample clip (`(meeting_id, speaker_id)`), if any.
    playing: Option<(String, String)>,
    /// Saved voice profile summaries refreshed when the pane loads.
    profiles: Vec<ProfileSummary>,
    profiles_loaded: bool,
    /// User dismissed the "Who spoke?" card for this meeting id in the current view.
    dismissed: HashSet<String>,
    /// Inline status/error message for the last speaker action.
    error: Option<String>,
    /// Last meeting id whose profiles were refreshed.
    profiles_meeting: Option<String>,
}

impl State {
    pub(super) fn reset_selection(&mut self) {
        self.error = None;
        if self.playing.take().is_some() {
            crate::meeting::stop_clip();
        }
    }

    pub(super) fn ensure_profiles(&mut self, meeting_id: &str) {
        if !self.profiles_loaded || self.profiles_meeting.as_deref() != Some(meeting_id) {
            self.profiles = crate::meeting::saved_profiles();
            self.profiles_loaded = true;
            self.profiles_meeting = Some(meeting_id.to_owned());
        }
    }

    pub(super) fn refresh_profiles(&mut self) {
        self.profiles = crate::meeting::saved_profiles();
        self.profiles_loaded = true;
    }

    fn key(meeting_id: &str, speaker_id: &SpeakerId) -> String {
        format!("{meeting_id}:{speaker_id}")
    }

    fn draft(&self, meeting_id: &str, speaker_id: &SpeakerId) -> TextEdit {
        self.drafts
            .get(&Self::key(meeting_id, speaker_id))
            .cloned()
            .unwrap_or_default()
    }

    fn remember(&self, meeting_id: &str, speaker_id: &SpeakerId) -> bool {
        !self
            .dont_remember
            .contains(&Self::key(meeting_id, speaker_id))
    }
}

/// Renders the **Who spoke?** card (for unnamed clusters) and/or the
/// **Recognized voices** strip (with one-click Fix / "Not <name>").
pub(super) fn block(ui: &Ui, p: Paint, meeting: &Meeting) -> Option<El> {
    if meeting.status != super::Status::Complete {
        return None;
    }
    let voices: &MeetingVoices = meeting.voices.as_ref()?;
    let auto_named: Vec<_> = voices
        .named
        .iter()
        .filter(|v| v.from == NameSource::Voiceprint)
        .collect();
    let show_who_spoke =
        !voices.unknown.is_empty() && !ui.meetings.speakers_ui.dismissed.contains(&meeting.id);
    if !show_who_spoke && auto_named.is_empty() {
        return None;
    }

    let mut stack = col().key("speakers-review").gap(12.0);

    // 1. Compact strip for automatically recognized voices with one-click Fix.
    if !auto_named.is_empty() {
        let mut chips = row()
            .key("recognized-voices")
            .gap(8.0)
            .flex_wrap()
            .center_y();
        chips = chips.child(
            text("Recognized:")
                .key("recognized-label")
                .font(p.k.ty.small_medium)
                .color(p.muted()),
        );
        for voice in &auto_named {
            let meeting_id = meeting.id.clone();
            let spk_id = voice.speaker_id.clone();
            let label = format!("{} — Not {}?", voice.name.as_str(), voice.name.as_str());
            chips = chips.child(
                Button::new(label)
                    .variant(ButtonVariant::Neutral)
                    .control_size(ControlSize::Small)
                    .on_press(move |ui: &mut Ui| {
                        let ok = ask(
                            ui,
                            MeetingRequest::RejectSpeaker {
                                id: meeting_id.clone(),
                                speaker_id: spk_id.clone(),
                            },
                        );
                        if ok {
                            ui.meetings.speakers_ui.dismissed.remove(&meeting_id);
                            ui.meetings.speakers_ui.error = None;
                            ui.meetings.speakers_ui.refresh_profiles();
                        }
                    })
                    .build(p.k)
                    .key(format!("reject-speaker-{}", voice.speaker_id)),
            );
        }
        stack = stack.child(chips);
    }

    // 2. Who spoke? card for unknown voice clusters.
    if show_who_spoke {
        let mut card = col()
            .key("who-spoke-card")
            .gap(12.0)
            .px(16.0)
            .py(16.0)
            .radius(p.k.radius.lg)
            .fill(p.k.c.layer_01)
            .border(p.hair, p.k.c.border_muted);

        let meeting_id_skip = meeting.id.clone();
        card = card.child(
            row()
                .key("who-spoke-header")
                .gap(8.0)
                .center_y()
                .child(
                    col()
                        .grow(1.0)
                        .shrink()
                        .gap(2.0)
                        .child(
                            text("Who spoke?")
                                .key("who-spoke-title")
                                .font(p.k.ty.body_medium)
                                .color(p.text()),
                        )
                        .child(
                            text("Listen to a short sample and tag each voice once. Hex will recognize them in future meetings.")
                                .key("who-spoke-subtitle")
                                .font(DESCRIPTION)
                                .color(p.muted())
                                .wrap(),
                        ),
                )
                .child(
                    Button::new("Skip for now")
                        .variant(ButtonVariant::Ghost)
                        .control_size(ControlSize::Small)
                        .on_press(move |ui: &mut Ui| {
                            crate::meeting::stop_clip();
                            ui.meetings.speakers_ui.playing = None;
                            ui.meetings
                                .speakers_ui
                                .dismissed
                                .insert(meeting_id_skip.clone());
                        })
                        .build(p.k)
                        .key("who-spoke-skip"),
                ),
        );

        if let Some(err) = &ui.meetings.speakers_ui.error {
            card = card.child(
                text(err.clone())
                    .key("who-spoke-error")
                    .font(p.k.ty.small)
                    .color(p.k.c.danger.fg)
                    .wrap(),
            );
        }

        let known_profiles = ui.meetings.speakers_ui.profiles.clone();
        for voice in &voices.unknown {
            let state_key = State::key(&meeting.id, &voice.speaker_id);
            let draft = ui
                .meetings
                .speakers_ui
                .draft(&meeting.id, &voice.speaker_id);
            let remember = ui
                .meetings
                .speakers_ui
                .remember(&meeting.id, &voice.speaker_id);
            let is_playing = ui
                .meetings
                .speakers_ui
                .playing
                .as_ref()
                .is_some_and(|(mid, sid)| {
                    mid == &meeting.id && sid == &voice.speaker_id.to_string()
                });
            let first_clip = voice.clips.first();
            let dur_label = if voice.speech_ms >= 60_000 {
                length(voice.speech_ms)
            } else {
                format!("{}s", (voice.speech_ms / 1_000).max(1))
            };

            let mut row_card = col()
                .key(format!("who-spoke-row-{}", voice.speaker_id))
                .gap(8.0)
                .px(12.0)
                .py(12.0)
                .radius(p.k.radius.md)
                .fill(p.k.c.layer_02);

            // Top line: cluster heading + speaking time + Play/Stop button
            let mut top = row().gap(8.0).center_y().child(
                row()
                    .grow(1.0)
                    .shrink()
                    .gap(8.0)
                    .center_y()
                    .child(
                        text(format!("Speaker {}", voice.cluster.number()))
                            .font(p.k.ty.small_medium)
                            .color(p.text()),
                    )
                    .child(text(dur_label).font(p.meta()).color(p.muted())),
            );
            if let Some(clip) = first_clip
                && meeting.has_saved_audio
            {
                let mid = meeting.id.clone();
                let sid_str = voice.speaker_id.to_string();
                let start_ms = clip.start_ms;
                let end_ms = clip.end_ms;
                top = top.child(
                    Button::new(if is_playing { "Stop" } else { "Play sample" })
                        .variant(ButtonVariant::Neutral)
                        .control_size(ControlSize::Small)
                        .on_press(move |ui: &mut Ui| {
                            if ui
                                .meetings
                                .speakers_ui
                                .playing
                                .as_ref()
                                .is_some_and(|(m, s)| m == &mid && s == &sid_str)
                            {
                                crate::meeting::stop_clip();
                                ui.meetings.speakers_ui.playing = None;
                            } else {
                                ui.meetings.speakers_ui.playing =
                                    Some((mid.clone(), sid_str.clone()));
                                let _ = ask(
                                    ui,
                                    MeetingRequest::PlaySpeakerClip {
                                        id: mid.clone(),
                                        start_ms,
                                        end_ms,
                                    },
                                );
                            }
                        })
                        .build(p.k)
                        .key(format!("play-speaker-{}", voice.speaker_id)),
                );
            }
            row_card = row_card.child(top);

            if let Some(clip) = first_clip {
                row_card = row_card.child(
                    text(format!("“{}”", clip.text))
                        .font(DESCRIPTION)
                        .color(p.muted())
                        .wrap(),
                );
            }

            // Input row: name field + Remember toggle + Save button
            let edit_key = state_key.clone();
            let submit_mid = meeting.id.clone();
            let submit_sid = voice.speaker_id.clone();
            let submit_key = state_key.clone();
            let rem_key = state_key.clone();
            let save_mid = meeting.id.clone();
            let save_sid = voice.speaker_id.clone();
            let save_key = state_key.clone();

            let controls = row()
                .gap(8.0)
                .center_y()
                .flex_wrap()
                .child(
                    TextInput::new(&draft)
                        .label("Speaker name")
                        .width(Some(180.0))
                        .on_edit(move |ui: &mut Ui| {
                            ui.meetings
                                .speakers_ui
                                .drafts
                                .entry(edit_key.clone())
                                .or_default()
                        })
                        .on_submit(move |ui: &mut Ui, _| {
                            submit_name(ui, &submit_mid, &submit_sid, &submit_key);
                        })
                        .build(p.k)
                        .key(format!("name-input-{}", voice.speaker_id)),
                )
                .child(
                    Button::new(if remember {
                        "Remember voice: On"
                    } else {
                        "Remember voice: Off"
                    })
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press(move |ui: &mut Ui| {
                        let ui_state = &mut ui.meetings.speakers_ui;
                        if ui_state.dont_remember.contains(&rem_key) {
                            ui_state.dont_remember.remove(&rem_key);
                        } else {
                            ui_state.dont_remember.insert(rem_key.clone());
                        }
                    })
                    .build(p.k)
                    .key(format!("remember-voice-{}", voice.speaker_id)),
                )
                .child(
                    Button::new("Save")
                        .variant(ButtonVariant::Contrast)
                        .control_size(ControlSize::Small)
                        .on_press(move |ui: &mut Ui| {
                            submit_name(ui, &save_mid, &save_sid, &save_key);
                        })
                        .build(p.k)
                        .key(format!("save-speaker-{}", voice.speaker_id)),
                );
            row_card = row_card.child(controls);

            // One-click suggestions from already remembered voices.
            if !known_profiles.is_empty() {
                let mut sugg = row()
                    .gap(6.0)
                    .center_y()
                    .flex_wrap()
                    .child(text("Or pick:").font(p.meta()).color(p.muted()));
                for prof in known_profiles.iter().take(6) {
                    let mid = meeting.id.clone();
                    let sid = voice.speaker_id.clone();
                    let sk = state_key.clone();
                    let pname = prof.name.clone();
                    sugg = sugg.child(
                        Button::new(prof.name.clone())
                            .variant(ButtonVariant::Neutral)
                            .control_size(ControlSize::Small)
                            .on_press(move |ui: &mut Ui| {
                                ui.meetings
                                    .speakers_ui
                                    .drafts
                                    .insert(sk.clone(), TextEdit::new(pname.clone()));
                                submit_name(ui, &mid, &sid, &sk);
                            })
                            .build(p.k)
                            .key(format!("suggest-{}-{}", voice.speaker_id, prof.id)),
                    );
                }
                row_card = row_card.child(sugg);
            }

            card = card.child(row_card);
        }

        // Compact known-voices manager with Forget buttons.
        if !known_profiles.is_empty() {
            let mut known_row = row()
                .key("known-voices-row")
                .gap(6.0)
                .center_y()
                .flex_wrap()
                .child(text("Saved voices:").font(p.meta()).color(p.muted()));
            for prof in &known_profiles {
                let pid = prof.id.clone();
                known_row = known_row.child(
                    Button::new(format!("{} ×", prof.name))
                        .variant(ButtonVariant::Ghost)
                        .control_size(ControlSize::Small)
                        .on_press(move |ui: &mut Ui| {
                            if ask(ui, MeetingRequest::ForgetVoice(pid.clone())) {
                                ui.meetings.speakers_ui.refresh_profiles();
                            }
                        })
                        .build(p.k)
                        .key(format!("forget-voice-{}", prof.id)),
                );
            }
            card = card.child(known_row);
        }

        stack = stack.child(card);
    }

    Some(stack)
}

fn submit_name(ui: &mut Ui, meeting_id: &str, speaker_id: &SpeakerId, state_key: &str) {
    let raw = ui
        .meetings
        .speakers_ui
        .drafts
        .get(state_key)
        .map(|d| d.text.trim().to_owned())
        .unwrap_or_default();
    if raw.is_empty() {
        ui.meetings.speakers_ui.error = Some("Enter a name before saving.".into());
        return;
    }
    let remember = !ui.meetings.speakers_ui.dont_remember.contains(state_key);
    let ok = ask(
        ui,
        MeetingRequest::NameSpeaker {
            id: meeting_id.to_owned(),
            speaker_id: speaker_id.clone(),
            name: raw,
            remember,
        },
    );
    if ok {
        ui.meetings.speakers_ui.drafts.remove(state_key);
        ui.meetings.speakers_ui.error = None;
        if ui
            .meetings
            .speakers_ui
            .playing
            .as_ref()
            .is_some_and(|(m, s)| m == meeting_id && s == &speaker_id.to_string())
        {
            crate::meeting::stop_clip();
            ui.meetings.speakers_ui.playing = None;
        }
        ui.meetings.speakers_ui.refresh_profiles();
    } else {
        ui.meetings.speakers_ui.error = ui.meetings.action_error.take();
    }
}
