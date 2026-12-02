/// The AI labs the SDK ships drivers for (PHP's `Laravel\Ai\Enums\Lab`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lab {
    Anthropic,
    Azure,
    Bedrock,
    Cohere,
    DeepSeek,
    ElevenLabs,
    Gemini,
    Groq,
    Jina,
    LaravelCloud,
    Mistral,
    Ollama,
    OpenAI,
    OpenAICompatible,
    OpenResponses,
    OpenRouter,
    TypeSafe,
    VoyageAI,
    XAI,
}

impl Lab {
    pub const ALL: [Lab; 19] = [
        Lab::Anthropic, Lab::Azure, Lab::Bedrock, Lab::Cohere, Lab::DeepSeek, Lab::ElevenLabs,
        Lab::Gemini, Lab::Groq, Lab::Jina, Lab::LaravelCloud, Lab::Mistral, Lab::Ollama, Lab::OpenAI,
        Lab::OpenAICompatible, Lab::OpenResponses, Lab::OpenRouter, Lab::TypeSafe, Lab::VoyageAI, Lab::XAI,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Lab::Anthropic => "anthropic",
            Lab::Azure => "azure",
            Lab::Bedrock => "bedrock",
            Lab::Cohere => "cohere",
            Lab::DeepSeek => "deepseek",
            Lab::ElevenLabs => "eleven",
            Lab::Gemini => "gemini",
            Lab::Groq => "groq",
            Lab::Jina => "jina",
            Lab::LaravelCloud => "laravel-cloud",
            Lab::Mistral => "mistral",
            Lab::Ollama => "ollama",
            Lab::OpenAI => "openai",
            Lab::OpenAICompatible => "openai-compatible",
            Lab::OpenResponses => "open-responses",
            Lab::OpenRouter => "openrouter",
            Lab::TypeSafe => "typesafe",
            Lab::VoyageAI => "voyageai",
            Lab::XAI => "xai",
        }
    }

    /// PHP's `Lab::tryFrom()`.
    pub fn try_from_str(value: &str) -> Option<Lab> {
        Lab::ALL.into_iter().find(|lab| lab.as_str() == value)
    }
}

impl std::fmt::Display for Lab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<Lab> for String {
    fn from(lab: Lab) -> String {
        lab.as_str().to_string()
    }
}
