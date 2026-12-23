#
# Copyright (c) 2026, Anam
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The URL :class:`AnamVideoService` starts its session at, with the real Anam SDK."""

from typing import Any
from unittest.mock import patch

import anam._api
import pytest
from anam import PersonaConfig
from conftest import _Harness, _wait_until
from pipecat.pipeline.worker import ProcessorUnusablePolicy

from pipecat_anam import AnamVideoService


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "url"),
    [
        ({}, "https://api.anam.ai/v1/engine/session"),
        ({"api_version": None}, "https://api.anam.ai/v1/engine/session"),
        # A value the caller sets is passed on as it is, even an empty one.
        ({"api_version": ""}, "https://api.anam.ai//engine/session"),
        ({"api_version": "v9"}, "https://api.anam.ai/v9/engine/session"),
    ],
)
async def test_session_starts_at_the_versioned_url(options: dict[str, Any], url: str) -> None:
    urls: list[str] = []

    async def post(url: str, *args: Any, **kwargs: Any) -> tuple[int, str]:
        urls.append(url)
        return 503, "{}"

    service = AnamVideoService(api_key="k", persona_config=PersonaConfig(), **options)
    with patch.object(anam._api, "_post", post):
        harness = _Harness(service, ProcessorUnusablePolicy.CONTINUE)
        await harness.start()
        await _wait_until(lambda: bool(urls))
        await harness.cancel()
    assert urls == [url]
