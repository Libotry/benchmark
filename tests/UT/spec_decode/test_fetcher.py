"""Unit tests for spec_decode.fetcher — HTTP metrics retrieval and error handling."""

from unittest.mock import MagicMock, patch

import requests

from ais_bench.benchmark.spec_decode.fetcher import (
    _METRICS_FETCH_TIMEOUT,
    fetch_spec_decode_metrics_with_error,
)

_METRICS_URL = "http://127.0.0.1:8000/metrics"

_VALID_METRICS_BODY = """\
# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0"} 12
vllm:spec_decode_num_draft_tokens_total{engine="0"} 48
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 30
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 12
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 10
"""

_NO_SPEC_DECODE_BODY = """\
# TYPE vllm:request_success_total counter
vllm:request_success_total{engine="0"} 100
"""


class TestFetchSpecDecodeMetricsWithError:
    """Tests for fetch_spec_decode_metrics_with_error."""

    @patch("ais_bench.benchmark.spec_decode.fetcher.requests.get")
    def test_fetch_success_returns_snapshot(self, mock_get):
        """HTTP 200 with valid spec decode metrics returns (snapshot, None)."""
        response = MagicMock(status_code=200, text=_VALID_METRICS_BODY)
        mock_get.return_value = response

        snapshot, err = fetch_spec_decode_metrics_with_error(_METRICS_URL)

        mock_get.assert_called_once_with(_METRICS_URL, timeout=_METRICS_FETCH_TIMEOUT)
        assert err is None
        assert snapshot is not None
        assert snapshot.num_drafts == 12
        assert snapshot.num_draft_tokens == 48
        assert snapshot.num_accepted_tokens == 30
        assert snapshot.accepted_per_pos == {0: 12, 1: 10}

    @patch("ais_bench.benchmark.spec_decode.fetcher.requests.get")
    def test_fetch_non_200_returns_http_error(self, mock_get):
        """Non-200 HTTP status returns (None, reason) with status code."""
        mock_get.return_value = MagicMock(status_code=503, text="Service Unavailable")

        snapshot, err = fetch_spec_decode_metrics_with_error(_METRICS_URL)

        assert snapshot is None
        assert err == "Metrics endpoint returned HTTP 503"

    @patch("ais_bench.benchmark.spec_decode.fetcher.requests.get")
    def test_fetch_without_spec_decode_metrics_returns_reason(self, mock_get):
        """HTTP 200 without spec decode counters returns (None, reason)."""
        mock_get.return_value = MagicMock(status_code=200, text=_NO_SPEC_DECODE_BODY)

        snapshot, err = fetch_spec_decode_metrics_with_error(_METRICS_URL)

        assert snapshot is None
        assert err == "No spec decode metrics found on server"

    @patch("ais_bench.benchmark.spec_decode.fetcher.requests.get")
    def test_fetch_request_exception_returns_error(self, mock_get):
        """Request failure returns (None, formatted exception message)."""
        mock_get.side_effect = requests.ConnectionError("connection refused")

        snapshot, err = fetch_spec_decode_metrics_with_error(_METRICS_URL)

        assert snapshot is None
        assert err is not None
        assert f"Failed to fetch metrics from {_METRICS_URL}" in err
        assert "connection refused" in err
