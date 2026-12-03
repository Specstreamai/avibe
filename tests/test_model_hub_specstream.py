"""MH-SEARCH-SERVICES-001: keyed SpecStream search catalog row.

Protects the opt-in keyed SpecStream row: Bearer key, POST JSON body with the
fast tier, results read from ``data.sources``, exact status mapping and list
billing. The transport test uses a local aiohttp server only.
"""
from __future__ import annotations

import json

import aiohttp
import pytest
from aiohttp import web

from core.agent_core.messages import HostedCost
from core.handlers.model_hub.adapter import SearchResponse
from core.handlers.model_hub.search_services import map_response, search_request
from vibe.model_hub_runtime import adapter as runtime_adapter
from vibe.model_hub_runtime import api_key_vendors

SPECSTREAM_ENDPOINT = "https://api.specstream.ai/v1/web-search"


def _service():
    service = api_key_vendors.search_service("specstream", "search")
    assert service is not None
    return service


def test_specstream_keyed_catalog_row_is_opt_in_and_fast_tier():
    entry = api_key_vendors.api_key_vendor_entry("specstream")
    assert entry is not None and not entry.built_in and entry.protocol == "search"
    service = _service()
    assert service["service_id"] == "specstream/search"
    assert service["endpoint"] == SPECSTREAM_ENDPOINT
    assert service["auth"] == "bearer"
    assert service["free_check"] is None
    assert service["tool_only"] is True
    assert "auto_enroll" not in service
    assert "default_enabled" not in service and "default_in_chain" not in service
    assert search_request(service, "agent search", 5) == {"q": "agent search", "num": 5, "speed": "fast"}


def test_specstream_reads_sources_inside_data():
    service = _service()
    body = json.dumps({
        "data": {
            "sources": [
                {
                    "url": "https://docs.python.org/3/library/asyncio-task.html",
                    "title": "Coroutines and Tasks",
                    "snippet": "TaskGroup cancels the remaining tasks.",
                    "published": "2026-11-28",
                    "highlights": ["TaskGroup cancels the remaining tasks."],
                },
                {"title": "No URL", "snippet": "skipped"},
                {"url": "https://example.com/b", "title": "B", "snippet": "Second.", "published": None},
            ],
        },
    }).encode("utf-8")
    ok = map_response(service, SearchResponse(200, {}, body), sent=True, results=5, say=lambda key: key)
    assert ok.record == {
        "status": "completed",
        "sources": [
            {
                "url": "https://docs.python.org/3/library/asyncio-task.html",
                "title": "Coroutines and Tasks",
                "snippet": "TaskGroup cancels the remaining tasks.",
                "page_age": "2026-11-28",
            },
            {"url": "https://example.com/b", "title": "B", "snippet": "Second."},
        ],
    }
    assert ok.billable is True and ok.uncertain is False
    assert ok.cost == HostedCost(basis="list", usd=0.001)


def test_specstream_top_level_sources_are_not_read_as_results():
    service = _service()
    body = json.dumps({"sources": [{"url": "https://example.com", "title": "x", "snippet": "y"}]}).encode("utf-8")
    res = map_response(service, SearchResponse(200, {}, body), sent=True, results=5, say=lambda key: key)
    assert res.record["error_code"] == "service_unreadable"


@pytest.mark.parametrize(("status", "expected_code", "expected_blocker", "expected_cooling"), [
    (401, "service_key_invalid", "models.source.needs_action.credential_revoked", False),
    (402, "service_balance", "models.source.needs_action.balance_exhausted", False),
    (400, "service_refused", None, False),
    (422, "service_refused", None, False),
    (429, "service_unavailable", None, True),
])
def test_specstream_error_statuses(status, expected_code, expected_blocker, expected_cooling):
    service = _service()
    body = json.dumps({"error": {"code": "x", "message": f"status {status}", "details": {}}}).encode("utf-8")
    res = map_response(service, SearchResponse(status, {}, body), sent=True, results=5, say=lambda key: key)
    assert res.record["error_code"] == expected_code
    assert res.blocker == expected_blocker
    assert res.cooling is expected_cooling
    assert res.billable is False


@pytest.mark.asyncio
async def test_specstream_sends_bearer_key_and_json_body(monkeypatch):
    seen = []

    async def handle(request: web.Request) -> web.Response:
        seen.append({
            "method": request.method,
            "path": request.path,
            "query": request.query_string,
            "auth": request.headers.get("Authorization"),
            "x_api_key": request.headers.get("x-api-key"),
            "body": await request.json(),
        })
        return web.json_response({"data": {"sources": [{"url": "https://example.com", "title": "t", "snippet": "s"}]}})

    app = web.Application()
    app.router.add_post("/v1/web-search", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    real_session = aiohttp.ClientSession

    class LocalSession:
        def __init__(self, **kwargs):
            self.session = real_session(**kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            await self.session.close()

        def request(self, method, url, **kwargs):
            assert url == SPECSTREAM_ENDPOINT
            return self.session.request(method, f"http://127.0.0.1:{port}/v1/web-search", **kwargs)

    class Store:
        def read_api_key(self, _ref):
            return "test-only-search-key"

        def credential_metadata(self, _ref):
            return {"vendor": "specstream"}

    monkeypatch.setattr(runtime_adapter.aiohttp, "ClientSession", LocalSession)
    adapter = runtime_adapter.CLIProxyEngineAdapter(supervisor=object(), state_store=Store())
    request = search_request(_service(), "agent search", 5)
    try:
        response = await adapter.search("src_test", "specstream", "specstream/search", "cred_test", request)
    finally:
        await runner.cleanup()
    assert response.http_status == 200 and not response.error
    assert seen == [{
        "method": "POST",
        "path": "/v1/web-search",
        "query": "",
        "auth": "Bearer test-only-search-key",
        "x_api_key": None,
        "body": {"q": "agent search", "num": 5, "speed": "fast"},
    }]
