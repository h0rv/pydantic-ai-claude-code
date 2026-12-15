"""The Pax plugin offers `claude-code:` models and leaves sign-in to Claude Code."""

from io import StringIO

import pytest
from pydantic_ai_pax.plugins import PluginHost, load_plugin
from rich.console import Console

from pydantic_ai_claude_code import ClaudeCodeModel
from pydantic_ai_claude_code.pax import ClaudeCodePlugin

pytestmark = pytest.mark.anyio


async def test_plugin__should_offer_claude_code_models_and_no_login() -> None:
    host = PluginHost(name='claude-code', console=Console(file=StringIO()), settings={})
    plugin = load_plugin(ClaudeCodePlugin, host)
    (provider,) = plugin.model_providers
    assert provider.names == ('claude-code:haiku', 'claude-code:sonnet', 'claude-code:opus')
    assert provider.settings_from == 'anthropic'
    assert plugin.logins == ()
    async with provider.resolve('claude-opus-5-5') as model:
        assert isinstance(model, ClaudeCodeModel)
        assert model.model_name == 'claude-opus-5-5'
