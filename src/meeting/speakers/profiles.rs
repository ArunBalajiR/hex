//! Persistent cross-meeting speaker voice profiles for Windows/macOS/Linux.
//!
//! Stores L2-normalized 192-d CAM++ prototype embeddings (never audio) in an
//! owner-only JSON file (`<support>/voices/profiles.json`) so a voice named
//! once in a meeting is recognized automatically in later meetings, while
//! unknown voices are surfaced to the user in the **Who spoke?** card.
//!
//! Matching uses Transcripted-style conservative guards:
//! - Adaptive similarity threshold by enrolled speech / seed count.
//! - Runner-up margin guard (ambiguous voices abstain instead of guessing).
//! - Immature-profile bonus (newly created profiles need higher similarity).
//! - One-to-one matching (two clusters in one meeting never share a profile).
//! - Capped `auto` adaptation that is evicted first and rolled back on Fix.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use color_eyre::eyre::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::SpeakerName;
use super::campplus::Embedding;
use super::model::CAMPPLUS;
use crate::durable::{rename_atomic, sync_directory};
use crate::meeting::set_owner_only;

const STORE_VERSION: u32 = 1;
const STORE_DIR: &str = "voices";
const STORE_FILE: &str = "profiles.json";

/// Maximum ground-truth embeddings kept from explicit user tags per profile.
const MAX_LABELLED: usize = 24;
/// Maximum automatic adaptation embeddings kept per profile (evicted first).
const MAX_AUTO: usize = 8;
/// Maximum representative prototypes stored per profile.
const MAX_PROTOTYPES: usize = 5;

/// Conservative cross-meeting CAM++ cosine thresholds (prefer false-reject
/// over assigning the wrong person's name).
pub(in crate::meeting::speakers) const ACCEPT_MANY_SEEDS: f32 = 0.72; // 4+ seeds or >= 10s
pub(in crate::meeting::speakers) const ACCEPT_FEW_SEEDS: f32 = 0.76; // 2–3 seeds
pub(in crate::meeting::speakers) const ACCEPT_ONE_SEED: f32 = 0.80; // 1 seed
pub(in crate::meeting::speakers) const IMMATURE_MEETING_BONUS: f32 = 0.06; // 1 meeting
pub(in crate::meeting::speakers) const DEVELOPING_MEETING_BONUS: f32 = 0.03; // 2 meetings
pub(in crate::meeting::speakers) const MARGIN_MIN: f32 = 0.08;
pub(in crate::meeting::speakers) const MIN_MATCH_SPEECH_MS: u64 = 3_000;
/// Threshold for cautious automatic adaptation after a confident match.
pub(in crate::meeting::speakers) const AUTO_ENROLL_COSINE: f32 = 0.84;
pub(in crate::meeting::speakers) const AUTO_ENROLL_MARGIN: f32 = 0.12;
pub(in crate::meeting::speakers) const AUTO_ENROLL_MIN_SPEECH_MS: u64 = 6_000;

/// Model pin tying stored vectors to one embedding space.
pub(in crate::meeting::speakers) fn current_model_pin() -> String {
    let pin = CAMPPLUS.sha256.get(..16).unwrap_or(CAMPPLUS.sha256);
    format!("{}.{pin}", CAMPPLUS.name)
}

pub(in crate::meeting::speakers) fn default_store_path() -> Result<PathBuf> {
    Ok(crate::app_paths::support_dir()?
        .join(STORE_DIR)
        .join(STORE_FILE))
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(in crate::meeting) struct AutoSource {
    pub(in crate::meeting) meeting: String,
    pub(in crate::meeting) count: usize,
}

#[derive(Clone, Deserialize, Serialize)]
struct SavedProfile {
    id: String,
    name: String,
    #[serde(default)]
    is_me: bool,
    #[serde(default)]
    prototypes: Vec<String>,
    #[serde(default)]
    labelled: Vec<String>,
    #[serde(default)]
    auto: Vec<String>,
    #[serde(default)]
    auto_sources: Vec<AutoSource>,
    #[serde(default)]
    speech_ms: u64,
    #[serde(default)]
    meetings_count: u32,
    #[serde(default)]
    created_ms: u64,
    #[serde(default)]
    updated_ms: u64,
}

#[derive(Clone, Deserialize, Serialize)]
struct SavedStore {
    version: u32,
    model: String,
    #[serde(default)]
    profiles: Vec<SavedProfile>,
}

/// Public non-biometric summary of a saved voice profile for UI & CLI.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ProfileSummary {
    pub id: String,
    pub name: String,
    pub is_me: bool,
    pub labelled_count: usize,
    pub auto_count: usize,
    pub speech_ms: u64,
    pub meetings_count: u32,
    pub updated_ms: u64,
}

/// One in-RAM voice profile backed by zeroizing [`Embedding`] vectors.
#[derive(Clone)]
pub(in crate::meeting::speakers) struct VoiceProfile {
    pub(in crate::meeting::speakers) id: String,
    pub(in crate::meeting::speakers) name: SpeakerName,
    pub(in crate::meeting::speakers) is_me: bool,
    prototypes: Vec<Embedding>,
    labelled: Vec<Embedding>,
    auto: Vec<Embedding>,
    auto_sources: Vec<AutoSource>,
    pub(in crate::meeting::speakers) speech_ms: u64,
    pub(in crate::meeting::speakers) meetings_count: u32,
    created_ms: u64,
    updated_ms: u64,
}

impl VoiceProfile {
    fn summary(&self) -> ProfileSummary {
        ProfileSummary {
            id: self.id.clone(),
            name: self.name.as_str().to_owned(),
            is_me: self.is_me,
            labelled_count: self.labelled.len(),
            auto_count: self.auto.len(),
            speech_ms: self.speech_ms,
            meetings_count: self.meetings_count,
            updated_ms: self.updated_ms,
        }
    }

    fn rebuild_prototypes(&mut self) {
        let mut all: Vec<&Embedding> = Vec::with_capacity(self.labelled.len() + self.auto.len());
        all.extend(self.labelled.iter());
        all.extend(self.auto.iter());
        if all.is_empty() {
            self.prototypes.clear();
            return;
        }
        let dim = all[0].dim();
        let mut mean = vec![0.0_f32; dim];
        let mut used = 0usize;
        for emb in &all {
            if emb.dim() == dim {
                for (m, v) in mean.iter_mut().zip(emb.as_slice()) {
                    *m += *v;
                }
                used += 1;
            }
        }
        let mut protos = Vec::with_capacity(MAX_PROTOTYPES);
        if used > 0
            && let Some(avg) = Embedding::from_raw(mean)
        {
            protos.push(avg);
        }
        // Keep up to MAX_PROTOTYPES - 1 most diverse labelled exemplars.
        for emb in self.labelled.iter().rev() {
            if protos.len() >= MAX_PROTOTYPES {
                break;
            }
            if emb.dim() != dim {
                continue;
            }
            let max_sim = protos
                .iter()
                .map(|p| p.cosine(emb))
                .fold(f32::NEG_INFINITY, f32::max);
            if max_sim < 0.88 {
                protos.push(emb.clone());
            }
        }
        self.prototypes = protos;
    }

    fn best_similarity(&self, candidate: &Embedding) -> Option<f32> {
        let mut best: Option<f32> = None;
        for proto in &self.prototypes {
            if proto.dim() != candidate.dim() {
                continue;
            }
            let sim = proto.cosine(candidate);
            best = Some(best.map_or(sim, |prev| prev.max(sim)));
        }
        best
    }

    fn required_threshold(&self, seed_count: usize, speech_ms: u64) -> f32 {
        let base = if seed_count >= 4 || speech_ms >= 10_000 {
            ACCEPT_MANY_SEEDS
        } else if seed_count >= 2 {
            ACCEPT_FEW_SEEDS
        } else {
            ACCEPT_ONE_SEED
        };
        let bonus = match self.meetings_count {
            0..=1 => IMMATURE_MEETING_BONUS,
            2 => DEVELOPING_MEETING_BONUS,
            _ => 0.0,
        };
        (base + bonus).min(0.95)
    }
}

/// Result of matching one meeting cluster against stored profiles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::meeting::speakers) struct ProfileMatch {
    pub(in crate::meeting::speakers) cluster_index: usize,
    pub(in crate::meeting::speakers) profile_id: String,
    pub(in crate::meeting::speakers) name: SpeakerName,
    pub(in crate::meeting::speakers) score_milli: i32,
    pub(in crate::meeting::speakers) margin_milli: i32,
    pub(in crate::meeting::speakers) auto_enroll_eligible: bool,
}

/// Cluster query passed to [`ProfileStore::match_clusters`].
pub(in crate::meeting::speakers) struct ClusterQuery<'a> {
    pub(in crate::meeting::speakers) cluster_index: usize,
    pub(in crate::meeting::speakers) centroid: &'a Embedding,
    pub(in crate::meeting::speakers) sub_centroids: &'a [Embedding],
    pub(in crate::meeting::speakers) seed_count: usize,
    pub(in crate::meeting::speakers) speech_ms: u64,
}

/// Persistent store of named speaker voiceprints.
#[derive(Clone)]
pub(in crate::meeting::speakers) struct ProfileStore {
    model: String,
    profiles: Vec<VoiceProfile>,
}

impl Default for ProfileStore {
    fn default() -> Self {
        Self {
            model: current_model_pin(),
            profiles: Vec::new(),
        }
    }
}

impl ProfileStore {
    pub(in crate::meeting::speakers) fn load_default() -> Self {
        match default_store_path() {
            Ok(path) => Self::load_from(&path),
            Err(_) => Self::default(),
        }
    }

    pub(in crate::meeting::speakers) fn load_from(path: &Path) -> Self {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(err) => {
                tracing::warn!(%err, "could not read speaker profiles file");
                return Self::default();
            }
        };
        let saved: SavedStore = match serde_json::from_slice(&bytes) {
            Ok(s) => s,
            Err(err) => {
                backup_unreadable(path, &bytes);
                tracing::warn!(%err, "speaker profiles file was unreadable; backed up and starting fresh");
                return Self::default();
            }
        };
        let expected_model = current_model_pin();
        if saved.version != STORE_VERSION || saved.model != expected_model {
            tracing::warn!(
                saved_version = saved.version,
                saved_model = %saved.model,
                "speaker profiles model pin changed; ignoring incompatible vectors"
            );
            return Self::default();
        }
        let mut profiles = Vec::with_capacity(saved.profiles.len());
        for sp in saved.profiles {
            let Some(name) = SpeakerName::parse(&sp.name) else {
                continue;
            };
            let labelled = decode_embeddings(&sp.labelled);
            let auto = decode_embeddings(&sp.auto);
            let mut prototypes = decode_embeddings(&sp.prototypes);
            let mut profile = VoiceProfile {
                id: sp.id,
                name,
                is_me: sp.is_me,
                prototypes: Vec::new(),
                labelled,
                auto,
                auto_sources: sp.auto_sources,
                speech_ms: sp.speech_ms,
                meetings_count: sp.meetings_count,
                created_ms: sp.created_ms,
                updated_ms: sp.updated_ms,
            };
            if prototypes.is_empty() {
                profile.rebuild_prototypes();
            } else {
                prototypes.truncate(MAX_PROTOTYPES);
                profile.prototypes = prototypes;
            }
            if !profile.prototypes.is_empty() {
                profiles.push(profile);
            }
        }
        Self {
            model: expected_model,
            profiles,
        }
    }

    pub(in crate::meeting::speakers) fn save_default(&self) -> Result<()> {
        let path = default_store_path()?;
        self.save_to(&path)
    }

    pub(in crate::meeting::speakers) fn save_to(&self, path: &Path) -> Result<()> {
        let parent = path
            .parent()
            .ok_or_else(|| color_eyre::eyre::eyre!("profile path has no parent"))?;
        crate::app_paths::create_private_dir(parent)?;
        let saved = SavedStore {
            version: STORE_VERSION,
            model: self.model.clone(),
            profiles: self
                .profiles
                .iter()
                .map(|p| SavedProfile {
                    id: p.id.clone(),
                    name: p.name.as_str().to_owned(),
                    is_me: p.is_me,
                    prototypes: encode_embeddings(&p.prototypes),
                    labelled: encode_embeddings(&p.labelled),
                    auto: encode_embeddings(&p.auto),
                    auto_sources: p.auto_sources.clone(),
                    speech_ms: p.speech_ms,
                    meetings_count: p.meetings_count,
                    created_ms: p.created_ms,
                    updated_ms: p.updated_ms,
                })
                .collect(),
        };
        let tmp = path.with_extension("json.tmp");
        let written = (|| -> Result<()> {
            let mut file = File::create(&tmp)?;
            set_owner_only(&tmp, false)?;
            let json = serde_json::to_vec_pretty(&saved)?;
            file.write_all(&json)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = written.and_then(|()| rename_atomic(&tmp, path).map_err(Into::into)) {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        sync_directory(parent)?;
        Ok(())
    }

    pub(in crate::meeting::speakers) fn summaries(&self) -> Vec<ProfileSummary> {
        let mut out: Vec<ProfileSummary> =
            self.profiles.iter().map(VoiceProfile::summary).collect();
        out.sort_by_key(|a| a.name.to_lowercase());
        out
    }

    pub(in crate::meeting::speakers) fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }

    /// Matches meeting clusters against stored profiles with margin guards and
    /// one-to-one assignment (highest score wins if two clusters compete for
    /// the same profile).
    pub(in crate::meeting::speakers) fn match_clusters(
        &self,
        queries: &[ClusterQuery<'_>],
    ) -> Vec<ProfileMatch> {
        if self.profiles.is_empty() || queries.is_empty() {
            return Vec::new();
        }
        let mut candidates: Vec<(f32, f32, usize, &VoiceProfile)> = Vec::new();
        for q in queries {
            if q.speech_ms < MIN_MATCH_SPEECH_MS {
                continue;
            }
            let mut ranked: Vec<(f32, &VoiceProfile)> = self
                .profiles
                .iter()
                .filter_map(|profile| {
                    let mut best = profile.best_similarity(q.centroid)?;
                    for sub in q.sub_centroids {
                        if let Some(sim) = profile.best_similarity(sub) {
                            best = best.max(sim);
                        }
                    }
                    Some((best, profile))
                })
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            let Some((best_score, best_profile)) = ranked.first().copied() else {
                continue;
            };
            let runner_up = ranked.get(1).map_or(0.0, |&(s, _)| s.max(0.0));
            let margin = best_score - runner_up;
            let threshold = best_profile.required_threshold(q.seed_count, q.speech_ms);
            if best_score >= threshold && margin >= MARGIN_MIN {
                candidates.push((best_score, margin, q.cluster_index, best_profile));
            }
        }
        // Highest score wins each profile and each cluster (strict 1-to-1).
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
        let mut used_profiles = HashSet::new();
        let mut used_clusters = HashSet::new();
        let mut out = Vec::new();
        for (score, margin, cluster_index, profile) in candidates {
            if used_clusters.contains(&cluster_index) || used_profiles.contains(&profile.id) {
                continue;
            }
            used_clusters.insert(cluster_index);
            used_profiles.insert(profile.id.clone());
            let speech_ms = queries
                .iter()
                .find(|q| q.cluster_index == cluster_index)
                .map_or(0, |q| q.speech_ms);
            out.push(ProfileMatch {
                cluster_index,
                profile_id: profile.id.clone(),
                name: profile.name.clone(),
                score_milli: (score * 1000.0).round() as i32,
                margin_milli: (margin * 1000.0).round() as i32,
                auto_enroll_eligible: score >= AUTO_ENROLL_COSINE
                    && margin >= AUTO_ENROLL_MARGIN
                    && speech_ms >= AUTO_ENROLL_MIN_SPEECH_MS,
            });
        }
        out
    }

    /// Enrolls explicit user-labelled embeddings into an existing profile
    /// matching `name` (case-insensitive) or creates a new one. Returns the
    /// profile id.
    pub(in crate::meeting::speakers) fn enroll_labelled(
        &mut self,
        name: SpeakerName,
        embeddings: Vec<Embedding>,
        speech_ms: u64,
        is_me: bool,
        now_ms: u64,
    ) -> String {
        if let Some(profile) = self
            .profiles
            .iter_mut()
            .find(|p| p.name.as_str().eq_ignore_ascii_case(name.as_str()))
        {
            for emb in embeddings {
                if profile.labelled.len() >= MAX_LABELLED {
                    profile.labelled.remove(0);
                }
                profile.labelled.push(emb);
            }
            profile.speech_ms = profile.speech_ms.saturating_add(speech_ms);
            profile.meetings_count = profile.meetings_count.saturating_add(1);
            profile.is_me |= is_me;
            profile.updated_ms = now_ms;
            profile.rebuild_prototypes();
            return profile.id.clone();
        }
        let id = mint_profile_id();
        let mut labelled = embeddings;
        if labelled.len() > MAX_LABELLED {
            let drain = labelled.len() - MAX_LABELLED;
            labelled.drain(..drain);
        }
        let mut profile = VoiceProfile {
            id: id.clone(),
            name,
            is_me,
            prototypes: Vec::new(),
            labelled,
            auto: Vec::new(),
            auto_sources: Vec::new(),
            speech_ms,
            meetings_count: 1,
            created_ms: now_ms,
            updated_ms: now_ms,
        };
        profile.rebuild_prototypes();
        self.profiles.push(profile);
        id
    }

    /// Adds a cautious automatic-match embedding to `profile_id`, capped at
    /// `MAX_AUTO` and tracked per meeting so Fix can undo it cleanly.
    pub(in crate::meeting::speakers) fn enroll_auto(
        &mut self,
        profile_id: &str,
        meeting_id: &str,
        embedding: Embedding,
        now_ms: u64,
    ) {
        let Some(profile) = self.profiles.iter_mut().find(|p| p.id == profile_id) else {
            return;
        };
        if profile.auto.len() >= MAX_AUTO {
            profile.auto.remove(0);
        }
        profile.auto.push(embedding);
        if let Some(src) = profile
            .auto_sources
            .iter_mut()
            .find(|s| s.meeting == meeting_id)
        {
            src.count += 1;
        } else {
            profile.auto_sources.push(AutoSource {
                meeting: meeting_id.to_owned(),
                count: 1,
            });
            profile.meetings_count = profile.meetings_count.saturating_add(1);
        }
        profile.updated_ms = now_ms;
        profile.rebuild_prototypes();
    }

    /// Removes automatic evidence contributed by `meeting_id` (used by Fix /
    /// "Not <name>"). Ground-truth labelled embeddings stay intact.
    pub(in crate::meeting::speakers) fn remove_auto_for_meeting(
        &mut self,
        profile_id: &str,
        meeting_id: &str,
    ) -> usize {
        let Some(profile) = self.profiles.iter_mut().find(|p| p.id == profile_id) else {
            return 0;
        };
        let Some(pos) = profile
            .auto_sources
            .iter()
            .position(|s| s.meeting == meeting_id)
        else {
            return 0;
        };
        let removed = profile.auto_sources.remove(pos).count;
        let to_drop = removed.min(profile.auto.len());
        let start = profile.auto.len().saturating_sub(to_drop);
        profile.auto.drain(start..);
        profile.meetings_count = profile.meetings_count.saturating_sub(1).max(1);
        profile.rebuild_prototypes();
        to_drop
    }

    #[allow(dead_code)]
    pub(in crate::meeting::speakers) fn rename(&mut self, id: &str, name: SpeakerName) -> bool {
        let Some(profile) = self.profiles.iter_mut().find(|p| p.id == id) else {
            return false;
        };
        profile.name = name;
        true
    }

    pub(in crate::meeting::speakers) fn forget(&mut self, id: &str) -> bool {
        let before = self.profiles.len();
        self.profiles.retain(|p| p.id != id);
        self.profiles.len() < before
    }

    #[allow(dead_code)]
    pub(in crate::meeting::speakers) fn forget_all(&mut self) -> usize {
        let count = self.profiles.len();
        self.profiles.clear();
        count
    }
}

fn mint_profile_id() -> String {
    let mut bytes = [0_u8; 8];
    let _ = getrandom::fill(&mut bytes);
    let mut out = String::with_capacity(18);
    out.push_str("p_");
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn backup_unreadable(path: &Path, bytes: &[u8]) {
    let hash = Sha256::digest(bytes);
    let tag: String = hash.iter().take(4).map(|b| format!("{b:02x}")).collect();
    let backup = path.with_extension(format!("json.unreadable-{tag}"));
    let _ = fs::write(&backup, bytes);
    let _ = set_owner_only(&backup, false);
}

fn encode_embeddings(embeddings: &[Embedding]) -> Vec<String> {
    embeddings
        .iter()
        .map(|emb| {
            let slice = emb.as_slice();
            let mut raw = Vec::with_capacity(slice.len() * 4);
            for v in slice {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            b64_encode(&raw)
        })
        .collect()
}

fn decode_embeddings(encoded: &[String]) -> Vec<Embedding> {
    let mut out = Vec::with_capacity(encoded.len());
    for s in encoded {
        let Some(raw) = b64_decode(s) else { continue };
        if !raw.len().is_multiple_of(4) || raw.is_empty() {
            continue;
        }
        let floats: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        if let Some(emb) = Embedding::from_raw(floats) {
            out.push(emb);
        }
    }
    out
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_TABLE[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_TABLE[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn b64_val(b: u8) -> Option<u32> {
    match b {
        b'A'..=b'Z' => Some((b - b'A') as u32),
        b'a'..=b'z' => Some((b - b'a' + 26) as u32),
        b'0'..=b'9' => Some((b - b'0' + 52) as u32),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn b64_decode(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let v0 = b64_val(chunk[0])?;
        let v1 = b64_val(chunk[1])?;
        let p2 = chunk[2] == b'=';
        let p3 = chunk[3] == b'=';
        let v2 = if p2 { 0 } else { b64_val(chunk[2])? };
        let v3 = if p3 { 0 } else { b64_val(chunk[3])? };
        let n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((n >> 16) & 0xFF) as u8);
        if !p2 {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if !p3 {
            out.push((n & 0xFF) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(axis: usize, noise: f32) -> Embedding {
        let mut v = vec![0.0_f32; 16];
        v[axis] = 1.0;
        v[(axis + 1) % 16] = noise;
        Embedding::from_raw(v).unwrap()
    }

    fn temp_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hex-profiles-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("profiles.json")
    }

    #[test]
    fn round_trip_and_corruption_backup() {
        let path = temp_path("rt");
        let mut store = ProfileStore::default();
        store.enroll_labelled(
            SpeakerName::parse("Alice").unwrap(),
            vec![unit_vec(0, 0.0)],
            12_000,
            false,
            1_000,
        );
        store.save_to(&path).unwrap();

        let loaded = ProfileStore::load_from(&path);
        assert_eq!(loaded.summaries().len(), 1);
        assert_eq!(loaded.summaries()[0].name, "Alice");

        fs::write(&path, b"{broken json").unwrap();
        let recovered = ProfileStore::load_from(&path);
        assert!(recovered.is_empty());
        let parent = path.parent().unwrap();
        let has_backup = fs::read_dir(parent)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().contains("unreadable-"));
        assert!(has_backup);
        let _ = fs::remove_dir_all(parent);
    }

    #[test]
    fn match_respects_margin_and_one_to_one() {
        let mut store = ProfileStore::default();
        store.enroll_labelled(
            SpeakerName::parse("Alice").unwrap(),
            vec![unit_vec(0, 0.0)],
            15_000,
            false,
            1,
        );
        store.enroll_labelled(
            SpeakerName::parse("Bob").unwrap(),
            vec![unit_vec(4, 0.0)],
            15_000,
            false,
            1,
        );
        // Promote both out of immature state.
        for p in &mut store.profiles {
            p.meetings_count = 3;
        }
        let alice_q = unit_vec(0, 0.05);
        let alice_q2 = unit_vec(0, 0.15);
        let queries = vec![
            ClusterQuery {
                cluster_index: 0,
                centroid: &alice_q,
                sub_centroids: &[],
                seed_count: 5,
                speech_ms: 12_000,
            },
            ClusterQuery {
                cluster_index: 1,
                centroid: &alice_q2,
                sub_centroids: &[],
                seed_count: 5,
                speech_ms: 12_000,
            },
        ];
        let matches = store.match_clusters(&queries);
        // Only the strongest cluster claims Alice; runner-up abstains.
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].cluster_index, 0);
        assert_eq!(matches[0].name.as_str(), "Alice");
    }

    #[test]
    fn auto_enroll_capped_and_removed_on_fix() {
        let mut store = ProfileStore::default();
        let id = store.enroll_labelled(
            SpeakerName::parse("Priya").unwrap(),
            vec![unit_vec(2, 0.0)],
            10_000,
            false,
            1,
        );
        for i in 0..12 {
            store.enroll_auto(&id, &format!("m{i}"), unit_vec(2, 0.02), 2 + i);
        }
        assert_eq!(store.profiles[0].auto.len(), MAX_AUTO);
        assert_eq!(store.profiles[0].labelled.len(), 1);
        let dropped = store.remove_auto_for_meeting(&id, "m11");
        assert_eq!(dropped, 1);
        assert_eq!(store.profiles[0].auto.len(), MAX_AUTO - 1);
        assert_eq!(store.profiles[0].labelled.len(), 1);
    }
}
