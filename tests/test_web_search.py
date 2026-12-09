"""web_search provider chain: parsers, fallback, fast failure.

Bing/so fixtures are trimmed fragments of real result pages fetched
from the cloud host (2026-12-09). Baidu served a captcha page there,
so its fixture is a synthetic block in Baidu's documented structure.
Bocha/Tavily JSON fixtures follow the public API docs and still need
verification with real keys.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
import backend  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_bing_real_fixture():
    results = backend.parse_bing_html(
        (FIXTURES / "bing_search.html").read_text(encoding="utf-8"))
    assert len(results) >= 2
    assert results[0]["url"].startswith("http")
    assert "CrewAI" in results[0]["title"]
    assert results[0]["snippet"]


def test_parse_so_real_fixture_uses_mdurl():
    results = backend.parse_so_html(
        (FIXTURES / "so_search.html").read_text(encoding="utf-8"))
    assert len(results) >= 2
    assert results[0]["url"] == "https://crewai.com/"
    assert "CrewAI" in results[0]["title"]


def test_parse_baidu_synthetic_fixture():
    page = ('<div class="result c-container new-pmd"><h3 class="t">'
            '<a href="https://example.com/a">标题<em>一</em></a></h3>'
            '<div class="c-abstract">摘要内容</div></div>')
    results = backend.parse_baidu_html(page)
    assert results == [{"title": "标题 一", "url": "https://example.com/a",
                        "snippet": "摘要内容"}]
    # captcha page yields nothing, chain moves on
    assert backend.parse_baidu_html("<title>安全验证码</title>") == []


def test_parse_duckduckgo_fixture():
    page = ('<a href="https://example.com" class="result-link">T</a>'
            '<td class="result-snippet">S</td>')
    assert backend.parse_duckduckgo_html(page) == [
        {"title": "T", "url": "https://example.com", "snippet": "S"}]


def test_parse_bocha_json():
    data = {"data": {"webPages": {"value": [
        {"name": "标题", "url": "https://example.com", "snippet": "摘要"}]}}}
    assert backend.parse_bocha_json(data) == [
        {"title": "标题", "url": "https://example.com", "snippet": "摘要"}]
    assert backend.parse_bocha_json({}) == []


def test_parse_tavily_json():
    data = {"results": [{"title": "T", "url": "https://example.com",
                         "content": "C", "score": 0.9}]}
    assert backend.parse_tavily_json(data) == [
        {"title": "T", "url": "https://example.com", "snippet": "C"}]
    assert backend.parse_tavily_json({}) == []


def test_fallback_primary_fails_then_backup():
    def boom(query, timeout):
        raise OSError("network unreachable")

    def ok(query, timeout):
        return [{"title": "T", "url": "https://example.com", "snippet": "S"}]

    out = backend.run_web_search(
        "q", providers=["bocha", "bing"],
        provider_funcs={"bocha": boom, "bing": ok})
    assert out["provider"] == "bing"
    assert out["results"][0]["url"] == "https://example.com"


def test_no_key_provider_skipped_not_failure(monkeypatch):
    monkeypatch.delenv("BOCHA_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert backend._search_bocha("q", 1) is None
    assert backend._search_tavily("q", 1) is None


def test_all_fail_fast_with_clear_error():
    def boom(query, timeout):
        raise OSError("down")

    start = time.time()
    out = backend.run_web_search(
        "q", providers=["bing", "baidu"],
        provider_funcs={"bing": boom, "baidu": boom})
    assert time.time() - start < 25
    assert out["results"] == []
    assert "all search providers failed" in out["error"]
    assert "bing" in out["error"] and "baidu" in out["error"]


def test_empty_results_move_to_next_provider():
    out = backend.run_web_search(
        "q", providers=["baidu", "bing"],
        provider_funcs={
            "baidu": lambda q, t: [],
            "bing": lambda q, t: [{"title": "T", "url": "https://e.com",
                                   "snippet": ""}]})
    assert out["provider"] == "bing"


def test_results_capped_at_8():
    many = [{"title": str(i), "url": "https://e.com/{}".format(i),
             "snippet": ""} for i in range(20)]
    out = backend.run_web_search(
        "q", providers=["bing"],
        provider_funcs={"bing": lambda q, t: many})
    assert len(out["results"]) == 8
