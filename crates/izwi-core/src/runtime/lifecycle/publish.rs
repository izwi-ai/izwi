use crate::catalog::ModelFamily;
use crate::error::Result;
use crate::runtime::lifecycle::controller::ModelLifecycleController;
use crate::runtime::lifecycle::instantiate::{InstantiatedModelLoad, InstantiatedPayload};

impl ModelLifecycleController {
    pub(super) async fn publish_loaded_model(
        &self,
        instantiated: InstantiatedModelLoad,
    ) -> Result<()> {
        let InstantiatedModelLoad {
            family,
            variant,
            model_path,
            payload,
        } = instantiated;

        match family {
            ModelFamily::ParakeetAsr
            | ModelFamily::WhisperAsr
            | ModelFamily::Qwen3Asr
            | ModelFamily::Qwen3ForcedAligner
            | ModelFamily::SortformerDiarization
            | ModelFamily::Qwen3Chat
            | ModelFamily::Qwen3MoeChat
            | ModelFamily::Qwen35Chat
            | ModelFamily::Qwen35MoeChat
            | ModelFamily::Qwen38Chat
            | ModelFamily::Lfm2Chat
            | ModelFamily::Lfm3Chat
            | ModelFamily::Gemma3Chat
            | ModelFamily::Inkling2Chat
            | ModelFamily::SovOmniChat
            | ModelFamily::Qwen4Chat
            | ModelFamily::Voxtral
            | ModelFamily::VibeVoiceAsr
            | ModelFamily::NemotronAsr
            | ModelFamily::GraniteSpeechAsr
            | ModelFamily::GraniteSpeech5Asr
            | ModelFamily::RumbleAsr
            | ModelFamily::CohereTranscribe2Asr
            | ModelFamily::NemotronTranscribeAsr
            | ModelFamily::SovTranscribeAsr
            | ModelFamily::Lfm25Audio
            | ModelFamily::Lfm3Audio
            | ModelFamily::Qwen3Tts
            | ModelFamily::KokoroTts
            | ModelFamily::VoxtralTts
            | ModelFamily::VibeVoiceTts
            | ModelFamily::FishS2Tts
            | ModelFamily::Audio8Tts
            | ModelFamily::FishDrama3Tts
            | ModelFamily::ChatterboxTts
            | ModelFamily::MingTts
            | ModelFamily::Maya1Tts
            | ModelFamily::Maya2Tts => {
                if matches!(
                    family,
                    ModelFamily::Qwen3Tts
                        | ModelFamily::KokoroTts
                        | ModelFamily::Lfm25Audio
                        | ModelFamily::Lfm3Audio
                        | ModelFamily::VoxtralTts
                        | ModelFamily::VibeVoiceTts
                        | ModelFamily::FishS2Tts
                        | ModelFamily::Audio8Tts
                        | ModelFamily::FishDrama3Tts
                        | ModelFamily::ChatterboxTts
                        | ModelFamily::MingTts
                        | ModelFamily::Maya1Tts
                        | ModelFamily::Maya2Tts
                ) {
                    self.set_active_tts_variant(variant).await;
                }
            }
            ModelFamily::Tokenizer => {
                if let InstantiatedPayload::Tokenizer(Some(tokenizer)) = payload {
                    let mut guard = self.tokenizer.write().await;
                    *guard = Some(tokenizer);
                }

                let mut codec_guard = self.codec.write().await;
                codec_guard.load_weights(&model_path)?;
            }
        }

        Ok(())
    }
}
