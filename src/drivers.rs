//! Builds the gateway for each provider driver. Drivers are added as their tests are ported.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::embeddings::EmbeddingGateway;
use crate::gateway::TextGateway;

pub(crate) fn text_gateway(driver: &str, _settings: &Map<String, Value>) -> Option<Arc<dyn TextGateway>> {
    match driver {
        "openai" => Some(Arc::new(crate::gateway::openai::OpenAiGateway::new())),
        "anthropic" => Some(Arc::new(crate::gateway::anthropic::AnthropicGateway::new())),
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        "mistral" => Some(Arc::new(crate::gateway::mistral::MistralGateway::new())),
        "ollama" => Some(Arc::new(crate::gateway::ollama::OllamaGateway::new())),
        "cohere" => Some(Arc::new(crate::gateway::cohere::CohereGateway)),
        _ => None,
    }
}

pub(crate) fn embedding_gateway(driver: &str) -> Option<Arc<dyn EmbeddingGateway>> {
    match driver {
        "openai" => Some(Arc::new(crate::gateway::openai::OpenAiGateway::new())),
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        "cohere" => Some(Arc::new(crate::gateway::cohere::CohereGateway)),
        "voyageai" => Some(Arc::new(crate::gateway::voyageai::VoyageAiGateway)),
        "jina" => Some(Arc::new(crate::gateway::jina::JinaGateway)),
        "mistral" => Some(Arc::new(crate::gateway::mistral::MistralGateway::new())),
        "ollama" => Some(Arc::new(crate::gateway::ollama::OllamaGateway::new())),
        _ => None,
    }
}

pub(crate) fn image_gateway(driver: &str) -> Option<Arc<dyn crate::image::ImageGateway>> {
    match driver {
        "openai" => Some(Arc::new(crate::gateway::openai::OpenAiGateway::new())),
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        _ => None,
    }
}

pub(crate) fn audio_gateway(driver: &str) -> Option<Arc<dyn crate::audio::AudioGateway>> {
    match driver {
        "openai" => Some(Arc::new(crate::gateway::openai::OpenAiGateway::new())),
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        "eleven" => Some(Arc::new(crate::gateway::elevenlabs::ElevenLabsGateway)),
        "mistral" => Some(Arc::new(crate::gateway::mistral::MistralGateway::new())),
        _ => None,
    }
}

pub(crate) fn transcription_gateway(driver: &str) -> Option<Arc<dyn crate::transcription::TranscriptionGateway>> {
    match driver {
        "openai" => Some(Arc::new(crate::gateway::openai::OpenAiGateway::new())),
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        "eleven" => Some(Arc::new(crate::gateway::elevenlabs::ElevenLabsGateway)),
        "mistral" => Some(Arc::new(crate::gateway::mistral::MistralGateway::new())),
        _ => None,
    }
}

pub(crate) fn classification_gateway(driver: &str) -> Option<Arc<dyn crate::classification::ClassificationGateway>> {
    match driver {
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        _ => None,
    }
}

pub(crate) fn file_gateway(driver: &str) -> Option<Arc<dyn crate::files::FileGateway>> {
    match driver {
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        _ => None,
    }
}

pub(crate) fn store_gateway(driver: &str) -> Option<Arc<dyn crate::stores::StoreGateway>> {
    match driver {
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        _ => None,
    }
}

pub(crate) fn reranking_gateway(driver: &str) -> Option<Arc<dyn crate::reranking::RerankingGateway>> {
    match driver {
        "cohere" => Some(Arc::new(crate::gateway::cohere::CohereGateway)),
        "jina" => Some(Arc::new(crate::gateway::jina::JinaGateway)),
        "voyageai" => Some(Arc::new(crate::gateway::voyageai::VoyageAiGateway)),
        _ => None,
    }
}
