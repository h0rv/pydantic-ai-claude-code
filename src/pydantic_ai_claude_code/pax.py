"""Pax plugin that runs `claude-code:NAME` models through `ClaudeCodeModel`.

Needs the `pax` extra. Pax enters and closes the model it gets from `resolve`, so the SDK client lives
exactly as long as the run. Sign-in stays with Claude Code, so this plugin adds no `/login`.
"""

from collections.abc import Sequence

from pydantic_ai_pax.plugins import ModelProvider, Plugin

from .model import ClaudeCodeModel

PREFIX = 'claude-code'


def resolve(name: str) -> ClaudeCodeModel:
    """Build the model for `claude-code:NAME`; Pax calls this in a worker thread."""
    return ClaudeCodeModel(name)


class ClaudeCodePlugin(Plugin):
    """Registers the `claude-code:` model provider."""

    def get_model_providers(self) -> Sequence[ModelProvider]:
        return (
            ModelProvider(
                prefix=PREFIX,
                resolve=resolve,
                models=('haiku', 'sonnet', 'opus'),
                settings_from='anthropic',
            ),
        )
