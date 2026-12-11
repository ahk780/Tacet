//! Tacet meeting assistant: transcription, speaker labels, notes, translation and speech
//! synthesis. Everything runs on this machine; nothing is sent anywhere unless the user points
//! Tacet at a language-model server of their own choosing.

pub mod audio;
pub mod calendar;
pub mod export;
pub mod http;
pub mod interpret;
pub mod isolator;
pub mod live;
pub mod llm;
pub mod meetings;
pub mod models;
pub mod notes;
pub mod paths;
pub mod pronounce;
pub mod recording;
pub mod segment;
pub mod speakers;
pub mod speech;
pub mod transcribe;
pub mod transcript;
pub mod translate;
pub mod vocabulary;
pub mod voice;
pub mod webhook;

pub use models::{ModelKind, ModelSpec, ModelStatus, ModelStore, Progress, Stage, CATALOGUE};

/// Versions of the speech library in use.
pub fn speech_runtime() -> String {
    format!("sherpa-onnx {} (ONNX Runtime {})", sherpa_onnx::version(), sherpa_onnx::onnxruntime_version())
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_speech_library_links() {
        let v = super::speech_runtime();
        assert!(v.contains("sherpa-onnx 2."), "{v}");
    }
}
