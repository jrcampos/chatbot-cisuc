"""Unit tests: an incomplete API fetch must fail the ingestion, not pass silently."""

import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("WORKSPACE", "/tmp/cisuc-test-workspace")

from preprocessing.ingestion.cisuc_scraper.crawlers.utils import api_retriever
from preprocessing.ingestion.cisuc_scraper.data_sources.api_data import APIDataSource


def _fake_post(failing_page=None, last_page=3):
    def post(url, params, **kwargs):
        page = params["page"]
        if page == failing_page:
            return Mock(status_code=500, text="Server Error")
        body = {"data": [{"id": page}], "meta": {"last_page": last_page}}
        return Mock(status_code=200, json=lambda: body)

    return post


def test_fetch_endpoint_collects_every_page(monkeypatch):
    monkeypatch.setattr(api_retriever.requests, "post", _fake_post())

    result = api_retriever.APIRetriever("token").fetch_endpoint("api-users")

    assert result == {"data": [{"id": 1}, {"id": 2}, {"id": 3}]}


@pytest.mark.parametrize("failing_page", [1, 2])
def test_fetch_endpoint_returns_none_when_any_page_fails(monkeypatch, failing_page):
    monkeypatch.setattr(api_retriever.requests, "post", _fake_post(failing_page))

    assert api_retriever.APIRetriever("token").fetch_endpoint("api-users") is None


@pytest.mark.parametrize("publications, expected", [({"data": []}, True), (None, False)])
def test_source_succeeds_only_with_every_endpoint(tmp_path, publications, expected):
    source = APIDataSource({})
    source.token = "token"
    source.output_dir = tmp_path
    source.format_manager = Mock()
    source.format_manager.convert_api_data.return_value = {"success": True}
    source.retriever = api_retriever.APIRetriever("token")
    source.retriever.fetch_all_endpoints = lambda timeout: {
        "api-users": {"data": []},
        "api-publications": publications,
    }

    assert source.fetch() is expected
