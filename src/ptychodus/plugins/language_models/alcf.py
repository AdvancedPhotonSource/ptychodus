"""The ALCF Inference Endpoints, open-weight models hosted on Argonne's clusters.

Each cluster serves OpenAI-style APIs under ``<root>/<cluster>/<framework>/v1`` and
reports its models' capabilities at ``<root>/<cluster>/models``. Every request carries a
Globus access token as its bearer token; ``alcf-tokens get-token inference`` prints one,
valid for 48 hours. The service acts as the token's owner for every request it sends.

A model is reached through its native protocol where the cluster serves it: OpenAI's
``gpt`` models through Responses, every other model through Chat Completions. Anthropic
Messages is never chosen: no model served is Anthropic-native, and ALCF takes only a
bearer token where the Anthropic client sends ``x-api-key``.
"""

from __future__ import annotations
from collections.abc import Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from ptychodus.api.language_model import (
    LanguageModelEndpoint,
    LanguageModelProvider,
    LanguageModelProviderError,
    WireProtocol,
    read_credential,
    require_confidential_url,
)
from ptychodus.api.options import expect_options

from ._listing import fetch_json


class ALCFProtocol(StrEnum):
    AUTO = 'auto'
    CHAT_COMPLETIONS = 'openai-chat-completions'
    RESPONSES = 'openai-responses'


class ALCFOptions(BaseModel):
    base_url: str = Field(
        'https://inference-api.alcf.anl.gov/resource_server',
        title='Base URL:',
        description=(
            'ALCF inference API root URL, above the cluster. The access token is read from '
            'ALCF_ACCESS_TOKEN; "alcf-tokens get-token inference" prints one, valid for 48 '
            'hours.'
        ),
    )
    protocol: ALCFProtocol = Field(
        ALCFProtocol.AUTO,
        title='Wire Protocol:',
        description=(
            "The protocol models are reached through; 'auto' picks the model's native "
            'protocol among those the cluster serves.'
        ),
    )


def get_native_protocol(model_id: str) -> WireProtocol:
    """Return Responses for OpenAI's ``gpt`` models and Chat Completions for any other.

    An organization prefix (``openai/``) is ignored.
    """
    name = model_id.rsplit('/', 1)[-1]
    return (
        WireProtocol.OPENAI_RESPONSES
        if name.startswith('gpt')
        else WireProtocol.OPENAI_CHAT_COMPLETIONS
    )


def _is_agent_capable(item: Any) -> bool:
    """Return whether a model's advertised capabilities include chat and tool calling."""
    capabilities = item.get('capabilities')

    if not isinstance(capabilities, dict):
        return False

    tool_calling = capabilities.get('tool_calling') or {}
    return 'chat_completions' in capabilities.get('api_protocols', ()) and bool(
        tool_calling.get('supported')
    )


class ALCFLanguageModelProvider(LanguageModelProvider):
    """One ALCF cluster, reached with the token in ``ALCF_ACCESS_TOKEN``.

    *framework* is the cluster's path segment below the cluster name, and *protocols* the
    wire protocols its chat models serve.
    """

    def __init__(
        self,
        cluster: str,
        *,
        framework: str,
        protocols: frozenset[WireProtocol],
        default_model: str,
    ) -> None:
        self._cluster = cluster
        self._framework = framework
        self._protocols = protocols
        self._default_model = default_model

    def get_default_options(self) -> BaseModel:
        return ALCFOptions()

    def get_default_model(self) -> str:
        return self._default_model

    def list_models(self, options: BaseModel, *, timeout: float = 10.0) -> Sequence[str]:
        """Return the models on this cluster that can chat and call tools."""
        root_url, api_key, _ = self._read(options)
        url = f'{root_url}/{self._cluster}/models'
        body = fetch_json(url, headers={'Authorization': f'Bearer {api_key}'}, timeout=timeout)

        try:
            return [
                str(item['id'])
                for item in body
                if item.get('framework') == self._framework and _is_agent_capable(item)
            ]
        except (AttributeError, KeyError, TypeError) as exc:
            raise LanguageModelProviderError(f'{url} did not answer with a model list.') from exc

    def resolve(self, options: BaseModel, model_id: str) -> LanguageModelEndpoint:
        root_url, api_key, protocol = self._read(options)
        base_url = f'{root_url}/{self._cluster}/{self._framework}/v1'
        return LanguageModelEndpoint(
            self._choose_protocol(protocol, model_id), base_url, model_id, api_key=api_key
        )

    def _choose_protocol(self, protocol: ALCFProtocol, model_id: str) -> WireProtocol:
        if protocol == ALCFProtocol.AUTO:
            native = get_native_protocol(model_id)
            return native if native in self._protocols else WireProtocol.OPENAI_CHAT_COMPLETIONS

        chosen = WireProtocol(protocol.value)

        if chosen not in self._protocols:
            served = ', '.join(sorted(self._protocols))
            raise LanguageModelProviderError(
                f'ALCF {self._cluster} does not serve "{chosen}"; it serves {served}.'
            )

        return chosen

    def _read(self, options: BaseModel) -> tuple[str, str, ALCFProtocol]:
        declared = expect_options(options, ALCFOptions)
        root_url = declared.base_url.rstrip('/')
        require_confidential_url(root_url)
        return root_url, read_credential('ALCF_ACCESS_TOKEN'), declared.protocol
