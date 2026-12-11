//! Audio devices: listing, choosing, and recognising virtual cables.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Whether a device records or plays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    /// Microphones and other inputs.
    Capture,
    /// Loudspeakers, headphones and other outputs.
    Render,
}

/// How a device is chosen.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "by", content = "value", rename_all = "lowercase")]
pub enum DeviceSelector {
    /// The system default device (follows changes of the default).
    #[default]
    Default,
    /// The default device for calls ("default communications device").
    Communications,
    /// A specific device by its system identifier.
    Id(String),
    /// A specific device by (the start of) its name; mainly for the command line.
    Name(String),
}

/// Virtual audio cables Tacet knows how to use. A cable is a pair of devices: whatever is
/// played into its playback side comes out of its recording side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VirtualKind {
    /// VB-Audio VB-CABLE.
    VbCable,
    /// VB-Audio CABLE A / CABLE B.
    VbCableA,
    VbCableB,
    /// VB-Audio Hi-Fi Cable.
    VbHiFiCable,
    /// VoiceMeeter virtual inputs/outputs.
    VoiceMeeter,
    /// Eugene Muzychenko's Virtual Audio Cable.
    VirtualAudioCable,
    /// The streaming devices Steam installs.
    SteamStreamingMicrophone,
    SteamStreamingSpeakers,
    /// The virtual devices of the open-source "Virtual Audio Driver".
    VirtualAudioDriver,
    /// A device that looks virtual but is not one of the above.
    Other,
}

impl VirtualKind {
    /// Whether the playback and the recording side of this kind form a cable (audio played
    /// into one comes out of the other).
    pub fn is_cable(self) -> bool {
        !matches!(self, VirtualKind::SteamStreamingSpeakers | VirtualKind::Other)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// System identifier; stable across restarts.
    pub id: String,
    /// Name as shown in the system's sound settings.
    pub name: String,
    pub direction: Direction,
    /// The system default device for its direction.
    pub is_default: bool,
    /// The system default device for calls.
    pub is_default_communications: bool,
    /// Sample rate and channel count of the system mixer for this device.
    pub sample_rate: u32,
    pub channels: u16,
    /// Set when the device belongs to a recognised virtual cable.
    pub virtual_kind: Option<VirtualKind>,
}

/// Recognise virtual devices by name.
pub fn classify(name: &str) -> Option<VirtualKind> {
    let n = name.to_ascii_lowercase();
    let has = |s: &str| n.contains(s);
    if has("vb-audio hi-fi cable") || has("hi-fi cable") {
        Some(VirtualKind::VbHiFiCable)
    } else if has("vb-audio cable a") || has("cable-a ") {
        Some(VirtualKind::VbCableA)
    } else if has("vb-audio cable b") || has("cable-b ") {
        Some(VirtualKind::VbCableB)
    } else if has("vb-audio virtual cable") {
        Some(VirtualKind::VbCable)
    } else if has("voicemeeter") {
        Some(VirtualKind::VoiceMeeter)
    } else if has("virtual audio cable") {
        Some(VirtualKind::VirtualAudioCable)
    } else if has("steam streaming microphone") {
        Some(VirtualKind::SteamStreamingMicrophone)
    } else if has("steam streaming speakers") {
        Some(VirtualKind::SteamStreamingSpeakers)
    } else if has("virtual audio driver") || has("virtual mic driver") {
        Some(VirtualKind::VirtualAudioDriver)
    } else if has("virtual")
        || has("cable")
        || has("krisp")
        || has("nvidia broadcast")
        || has("rtx voice")
        || has("steelseries sonar")
        || has("elgato wave")
        || has("voicemod")
        || has("obs virtual")
        || has("blackhole")
        || has("soundflower")
        || has("loopback audio")
    {
        Some(VirtualKind::Other)
    } else {
        None
    }
}

/// A cable that can serve as Tacet's virtual microphone: Tacet plays the cleaned-up voice
/// into `sink`, and call apps record from `source`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VirtualMicrophone {
    pub kind: VirtualKind,
    /// Playback side: where Tacet sends audio.
    pub sink: DeviceInfo,
    /// Recording side: what to select as "microphone" in call apps.
    pub source: DeviceInfo,
}

/// Find cables among `devices` that can carry the virtual microphone, best choice first.
pub fn virtual_microphones(devices: &[DeviceInfo]) -> Vec<VirtualMicrophone> {
    let mut found = Vec::new();
    for sink in devices.iter().filter(|d| d.direction == Direction::Render) {
        let Some(kind) = sink.virtual_kind.filter(|k| k.is_cable()) else { continue };
        // The recording side of the same cable. VoiceMeeter and VAC have several cables of
        // one kind, told apart by their names; pair those by the text in parentheses.
        let tag = |name: &str| name.rsplit_once('(').map(|(_, t)| t.trim_end_matches(')').to_ascii_lowercase());
        let source = devices
            .iter()
            .filter(|d| d.direction == Direction::Capture && d.virtual_kind == Some(kind))
            .find(|d| tag(&d.name) == tag(&sink.name))
            .or_else(|| devices.iter().find(|d| d.direction == Direction::Capture && d.virtual_kind == Some(kind)));
        if let Some(source) = source {
            found.push(VirtualMicrophone { kind, sink: sink.clone(), source: source.clone() });
        }
    }
    let rank = |k: VirtualKind| match k {
        VirtualKind::VbCable => 0,
        VirtualKind::VbCableA => 1,
        VirtualKind::VbCableB => 2,
        VirtualKind::VbHiFiCable => 3,
        VirtualKind::VirtualAudioCable => 4,
        VirtualKind::VirtualAudioDriver => 5,
        VirtualKind::SteamStreamingMicrophone => 6,
        VirtualKind::VoiceMeeter => 7,
        _ => 9,
    };
    // One cable can have several playback sides (VB-CABLE has an ordinary one and a 16-channel
    // one); they all come out of the same recording side, so they are one virtual microphone.
    // The ordinary side is the one to play into.
    found.sort_by_key(|v| (rank(v.kind), is_wide_twin(&v.sink.name)));
    let mut seen = std::collections::HashSet::new();
    found.retain(|v| seen.insert(v.source.id.clone()));
    found
}

/// The many-channel playback side that newer VB-CABLE drivers add next to the ordinary one.
fn is_wide_twin(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("16ch") || n.contains("16 ch")
}

/// The virtual cable that Windows currently plays everything into, if it does: its default
/// playback device is a cable. Installing a cable can leave Windows like that, and then nothing
/// is heard on the real loudspeakers.
pub fn default_output_cable(devices: &[DeviceInfo]) -> Option<&DeviceInfo> {
    devices.iter().find(|d| d.direction == Direction::Render && d.is_default && d.virtual_kind.is_some_and(|k| k.is_cable()))
}

/// Pick the device a selector refers to from a list.
pub fn resolve<'a>(devices: &'a [DeviceInfo], selector: &DeviceSelector, direction: Direction) -> Option<&'a DeviceInfo> {
    let mut candidates = devices.iter().filter(|d| d.direction == direction);
    match selector {
        DeviceSelector::Default => candidates.find(|d| d.is_default),
        DeviceSelector::Communications => {
            let all: Vec<&DeviceInfo> = candidates.collect();
            all.iter().find(|d| d.is_default_communications).or_else(|| all.iter().find(|d| d.is_default)).copied()
        }
        DeviceSelector::Id(id) => candidates.find(|d| &d.id == id),
        DeviceSelector::Name(name) => {
            let wanted = name.to_ascii_lowercase();
            let all: Vec<&DeviceInfo> = candidates.collect();
            all.iter()
                .find(|d| d.name.to_ascii_lowercase() == wanted)
                .or_else(|| all.iter().find(|d| d.name.to_ascii_lowercase().starts_with(&wanted)))
                .or_else(|| all.iter().find(|d| d.name.to_ascii_lowercase().contains(&wanted)))
                .copied()
        }
    }
}

/// List the active audio devices of the system.
pub fn list_devices() -> Result<Vec<DeviceInfo>> {
    #[cfg(windows)]
    {
        crate::windows::list_devices()
    }
    #[cfg(not(windows))]
    {
        anyhow::bail!("audio devices are only supported on Windows in this version")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(name: &str, direction: Direction) -> DeviceInfo {
        DeviceInfo {
            id: format!("id:{name}"),
            name: name.to_string(),
            direction,
            is_default: false,
            is_default_communications: false,
            sample_rate: 48_000,
            channels: 2,
            virtual_kind: classify(name),
        }
    }

    #[test]
    fn recognises_known_virtual_devices() {
        assert_eq!(classify("CABLE Input (VB-Audio Virtual Cable)"), Some(VirtualKind::VbCable));
        assert_eq!(classify("CABLE Output (VB-Audio Virtual Cable)"), Some(VirtualKind::VbCable));
        assert_eq!(classify("CABLE-A Input (VB-Audio Cable A)"), Some(VirtualKind::VbCableA));
        assert_eq!(classify("Hi-Fi Cable Input (VB-Audio Hi-Fi Cable)"), Some(VirtualKind::VbHiFiCable));
        assert_eq!(classify("VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)"), Some(VirtualKind::VoiceMeeter));
        assert_eq!(classify("Line 1 (Virtual Audio Cable)"), Some(VirtualKind::VirtualAudioCable));
        assert_eq!(classify("Microphone (Steam Streaming Microphone)"), Some(VirtualKind::SteamStreamingMicrophone));
        assert_eq!(classify("Speakers (Steam Streaming Microphone)"), Some(VirtualKind::SteamStreamingMicrophone));
        assert_eq!(classify("Speakers (Steam Streaming Speakers)"), Some(VirtualKind::SteamStreamingSpeakers));
        assert_eq!(classify("Krisp Microphone (Krisp Audio)"), Some(VirtualKind::Other));
        assert_eq!(classify("Krisp Speaker (Krisp Audio)"), Some(VirtualKind::Other));
        assert_eq!(classify("Microphone (NVIDIA Broadcast)"), Some(VirtualKind::Other));
        assert_eq!(classify("SteelSeries Sonar - Microphone"), Some(VirtualKind::Other));
        assert!(!VirtualKind::Other.is_cable());
        assert_eq!(classify("Microphone (Realtek(R) Audio)"), None);
        assert_eq!(classify("Headphones (2- G935 Gaming Headset)"), None);
    }

    #[test]
    fn pairs_cable_ends_and_prefers_vb_cable() {
        let devices = vec![
            dev("Speakers (Realtek(R) Audio)", Direction::Render),
            dev("Microphone (Realtek(R) Audio)", Direction::Capture),
            dev("Speakers (Steam Streaming Microphone)", Direction::Render),
            dev("Microphone (Steam Streaming Microphone)", Direction::Capture),
            dev("CABLE Input (VB-Audio Virtual Cable)", Direction::Render),
            dev("CABLE Output (VB-Audio Virtual Cable)", Direction::Capture),
            dev("Speakers (Steam Streaming Speakers)", Direction::Render),
        ];
        let mics = virtual_microphones(&devices);
        assert_eq!(mics.len(), 2);
        assert_eq!(mics[0].kind, VirtualKind::VbCable);
        assert_eq!(mics[0].sink.name, "CABLE Input (VB-Audio Virtual Cable)");
        assert_eq!(mics[0].source.name, "CABLE Output (VB-Audio Virtual Cable)");
        assert_eq!(mics[1].kind, VirtualKind::SteamStreamingMicrophone);
        assert!(virtual_microphones(&devices[..2]).is_empty());
    }

    #[test]
    fn a_cable_with_two_playback_sides_is_one_virtual_microphone() {
        // The names a VB-CABLE driver of late 2026 shows.
        let mut devices = vec![
            dev("CABLE In 16ch (VB-Audio Virtual Cable)", Direction::Render),
            dev("Headphones (Realtek(R) Audio)", Direction::Render),
            dev("CABLE Input (VB-Audio Virtual Cable)", Direction::Render),
            dev("CABLE Output (VB-Audio Virtual Cable)", Direction::Capture),
            dev("Microphone (Realtek(R) Audio)", Direction::Capture),
        ];
        for d in devices.iter_mut() {
            d.virtual_kind = classify(&d.name);
        }
        let mics = virtual_microphones(&devices);
        assert_eq!(mics.len(), 1, "{mics:?}");
        assert_eq!(mics[0].sink.name, "CABLE Input (VB-Audio Virtual Cable)");
        assert_eq!(mics[0].source.name, "CABLE Output (VB-Audio Virtual Cable)");

        assert!(default_output_cable(&devices).is_none());
        devices[1].is_default = true;
        assert!(default_output_cable(&devices).is_none(), "real headphones are fine");
        devices[1].is_default = false;
        devices[2].is_default = true;
        assert_eq!(default_output_cable(&devices).map(|d| d.name.as_str()), Some("CABLE Input (VB-Audio Virtual Cable)"));
    }

    #[test]
    fn selectors_resolve() {
        let mut devices = vec![
            dev("Speakers (Realtek(R) Audio)", Direction::Render),
            dev("Headphones (USB Headset)", Direction::Render),
            dev("Microphone (USB Headset)", Direction::Capture),
        ];
        devices[0].is_default = true;
        devices[1].is_default_communications = true;
        devices[2].is_default = true;
        let pick = |s: DeviceSelector, d| resolve(&devices, &s, d).map(|x| x.name.clone());
        assert_eq!(pick(DeviceSelector::Default, Direction::Render).unwrap(), "Speakers (Realtek(R) Audio)");
        assert_eq!(pick(DeviceSelector::Communications, Direction::Render).unwrap(), "Headphones (USB Headset)");
        // No dedicated communications microphone: fall back to the default one.
        assert_eq!(pick(DeviceSelector::Communications, Direction::Capture).unwrap(), "Microphone (USB Headset)");
        assert_eq!(pick(DeviceSelector::Name("headphones".into()), Direction::Render).unwrap(), "Headphones (USB Headset)");
        assert_eq!(pick(DeviceSelector::Id("id:Microphone (USB Headset)".into()), Direction::Capture).unwrap(), "Microphone (USB Headset)");
        assert!(pick(DeviceSelector::Name("nothing".into()), Direction::Render).is_none());
        // Selectors survive a round trip through settings files.
        let json = serde_json::to_string(&DeviceSelector::Id("abc".into())).unwrap();
        assert_eq!(serde_json::from_str::<DeviceSelector>(&json).unwrap(), DeviceSelector::Id("abc".into()));
        assert_eq!(serde_json::from_str::<DeviceSelector>(r#"{"by":"default"}"#).unwrap(), DeviceSelector::Default);
    }
}
