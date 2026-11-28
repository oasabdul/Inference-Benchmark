from __future__ import annotations

import httpx

from inference_benchmark.prometheus import DEFAULT_QUERIES, collect_prometheus_snapshot


def _handler(request: httpx.Request) -> httpx.Response:
    query = request.url.params.get("query", "")
    if "DCGM_FI_DEV_GPU_UTIL" in query:
        return httpx.Response(
            200,
            json={
                "status": "success",
                "data": {
                    "result": [{"metric": {"instance": "gpu-01"}, "value": [1700000000, "72.5"]}]
                },
            },
        )
    if "vllm:num_requests_running" in query:
        return httpx.Response(
            200,
            json={
                "status": "success",
                "data": {
                    "result": [{"metric": {"model_name": "chat"}, "value": [1700000000, "3"]}]
                },
            },
        )
    if "time_to_first_token" in query:
        return httpx.Response(
            200,
            json={
                "status": "success",
                "data": {"result": [{"metric": {}, "value": [1700000000, "NaN"]}]},
            },
        )
    return httpx.Response(
        200,
        json={
            "status": "success",
            "data": {"result": [{"metric": {}, "value": [1700000000, "0"]}]},
        },
    )


async def test_prometheus_snapshot_success() -> None:
    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        snapshot = await collect_prometheus_snapshot(
            client, "http://prometheus.test:9090", phase="start"
        )
    assert snapshot["phase"] == "start"
    assert snapshot["available"] is True
    assert snapshot["url"] == "http://prometheus.test:9090"
    assert len(snapshot["queries"]) == len(DEFAULT_QUERIES)
    util = next(item for item in snapshot["queries"] if "GPU_UTIL" in item["query"])
    assert util["value"] == 72.5
    assert util["labels"]["instance"] == "gpu-01"
    ttft = next(item for item in snapshot["queries"] if "time_to_first_token" in item["query"])
    assert ttft["status"] == "ok"
    assert ttft["value"] is None


async def test_prometheus_snapshot_query_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        snapshot = await collect_prometheus_snapshot(client, "http://prom.test", phase="end")
    assert snapshot["available"] is False
    assert all(item["status"] == "error" for item in snapshot["queries"])
    assert "HTTP 500" in (snapshot["queries"][0]["error"] or "")


async def test_prometheus_snapshot_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        snapshot = await collect_prometheus_snapshot(client, "http://prom.test", phase="start")
    assert snapshot["available"] is False
    assert all("ConnectError" in (item["error"] or "") for item in snapshot["queries"])


async def test_prometheus_redacts_url() -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        snapshot = await collect_prometheus_snapshot(
            client, "http://prom.test:9090?api_key=secret", phase="start"
        )
    assert "secret" not in snapshot["url"]


def test_queries_documented() -> None:
    assert len(DEFAULT_QUERIES) == 7
    assert any("DCGM" in query for query in DEFAULT_QUERIES)
    assert any("vllm" in query for query in DEFAULT_QUERIES)
