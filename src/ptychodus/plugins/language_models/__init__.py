"""Language-model providers for the agent, one per service hosting chat models.

None imports an LLM SDK or touches the network to register, so every provider is
offered whether or not its service can be reached from this machine.
"""

from ptychodus.api.language_model import WireProtocol
from ptychodus.api.plugins import PluginRegistry

from .alcf import ALCFLanguageModelProvider
from .anthropic_api import AnthropicLanguageModelProvider
from .argo import ArgoLanguageModelProvider
from .google_api import GoogleLanguageModelProvider
from .openai_api import OpenAILanguageModelProvider
from .openai_compatible import OpenAICompatibleLanguageModelProvider

__all__ = [
    'ALCFLanguageModelProvider',
    'AnthropicLanguageModelProvider',
    'ArgoLanguageModelProvider',
    'GoogleLanguageModelProvider',
    'OpenAICompatibleLanguageModelProvider',
    'OpenAILanguageModelProvider',
]


def register_plugins(registry: PluginRegistry) -> None:
    chat_only = frozenset({WireProtocol.OPENAI_CHAT_COMPLETIONS})
    chat_and_responses = chat_only | {WireProtocol.OPENAI_RESPONSES}

    registry.language_model_providers.register_plugin(
        ALCFLanguageModelProvider(
            'sophia',
            framework='vllm',
            protocols=chat_only,
            default_model='google/gemma-4-31B-it',
        ),
        simple_name='ALCFSophia',
        display_name='ALCF Sophia',
    )
    registry.language_model_providers.register_plugin(
        ALCFLanguageModelProvider(
            'metis',
            framework='api',
            protocols=chat_and_responses,
            default_model='gemma-4-31B-it',
        ),
        simple_name='ALCFMetis',
        display_name='ALCF Metis',
    )
    registry.language_model_providers.register_plugin(
        ALCFLanguageModelProvider(
            'minerva',
            framework='api',
            protocols=chat_and_responses,
            default_model='mistral-large-4-nvfp4',
        ),
        simple_name='ALCFMinerva',
        display_name='ALCF Minerva',
    )
    registry.language_model_providers.register_plugin(
        ALCFLanguageModelProvider(
            'tara',
            framework='api',
            protocols=chat_and_responses,
            default_model='mistral-large-4',
        ),
        simple_name='ALCFTara',
        display_name='ALCF Tara',
    )
    registry.language_model_providers.register_plugin(
        AnthropicLanguageModelProvider(), simple_name='Anthropic', display_name='Anthropic'
    )
    registry.language_model_providers.register_plugin(
        ArgoLanguageModelProvider(), simple_name='Argo', display_name='Argo (ANL)'
    )
    registry.language_model_providers.register_plugin(
        GoogleLanguageModelProvider(), simple_name='Google', display_name='Google Gemini'
    )
    registry.language_model_providers.register_plugin(
        OpenAILanguageModelProvider(), simple_name='OpenAI', display_name='OpenAI'
    )
    registry.language_model_providers.register_plugin(
        OpenAICompatibleLanguageModelProvider(),
        simple_name='OpenAICompatible',
        display_name='OpenAI-compatible (local)',
    )
