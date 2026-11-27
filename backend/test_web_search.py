import unittest
from unittest.mock import AsyncMock, patch

import httpx

import web_search
from web_search import (
    WebSearchBlocked,
    WebSearchError,
    parse_results,
    search_web,
)

REAL_CLIENT = httpx.AsyncClient

# Markup shaped like DuckDuckGo's HTML results page: an ad first (with a click
# tracker), organic results (one wrapped in a redirect), HTML entities.
PAGE = """
<html><body>
<div class="result results_links results_links_deep result--ad ">
  <h2 class="result__title"><a rel="nofollow" class="result__a"
     href="https://duckduckgo.com/y.js?ad_domain=amazon.com&amp;u3=https%3A%2F%2Fwww.bing.com%2Faclick">Low prices - Amazon (Ad)</a></h2>
  <a class="result__snippet" href="https://duckduckgo.com/y.js?x=1">Buy now! Only $1.</a>
</div>
<div class="result results_links results_links_deep web-result ">
  <div class="links_main links_deep result__body">
    <h2 class="result__title"><a rel="nofollow" class="result__a"
        href="https://www.backmarket.com/en-us/l/iphone-15-pro">How much does the iPhone 15 Pro cost? | Back Market</a></h2>
    <a class="result__url" href="https://www.backmarket.com/x"> www.backmarket.com/x </a>
    <a class="result__snippet" href="https://www.backmarket.com/x">prices starts at <b>$464.00</b>, but prices vary &amp; more</a>
  </div>
</div>
<div class="result results_links results_links_deep web-result ">
  <h2 class="result__title"><a rel="nofollow" class="result__a"
      href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fswappa.com%2Fprices%2Fiphone&amp;rut=abc">Apple iPhone 15 Pro Prices &#x27;26 - Swappa</a></h2>
  <a class="result__snippet" href="x">Pricing data updated daily.</a>
</div>
<div class="result results_links results_links_deep web-result ">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="javascript:alert(1)">Bad link</a></h2>
  <a class="result__snippet" href="x">should be dropped</a>
</div>
<div class="result results_links results_links_deep web-result ">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://www.backmarket.com/en-us/l/iphone-15-pro">Duplicate</a></h2>
</div>
<div class="result results_links results_links_deep web-result ">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://example.org/no-snippet">No snippet here</a></h2>
</div>
</body></html>
"""


class ParseTests(unittest.TestCase):
    def test_organic_results_only_with_clean_links(self):
        results = parse_results(PAGE)
        self.assertEqual(
            [(r.title, r.url, r.site) for r in results],
            [
                ("How much does the iPhone 15 Pro cost? | Back Market",
                 "https://www.backmarket.com/en-us/l/iphone-15-pro", "backmarket.com"),
                ("Apple iPhone 15 Pro Prices '26 - Swappa", "https://swappa.com/prices/iphone", "swappa.com"),
                ("No snippet here", "https://example.org/no-snippet", "example.org"),
            ],
        )

    def test_snippets_have_tags_and_entities_removed(self):
        first, second, third = parse_results(PAGE)
        self.assertEqual(first.snippet, "prices starts at $464.00 , but prices vary & more".replace(" ,", ","))
        self.assertEqual(second.snippet, "Pricing data updated daily.")
        self.assertEqual(third.snippet, "")

    def test_ads_javascript_links_and_duplicates_are_dropped(self):
        text = " ".join(f"{r.title} {r.url}" for r in parse_results(PAGE))
        self.assertNotIn("Amazon (Ad)", text)
        self.assertNotIn("javascript", text)
        self.assertNotIn("duckduckgo.com", text)
        self.assertNotIn("Duplicate", text)

    def test_broken_character_marks_are_removed(self):
        # Real result: "Nintendo� Switch 2" (DuckDuckGo sent U+FFFD for a symbol).
        page = (
            '<div class="result results_links web-result"><h2><a class="result__a" '
            'href="https://www.target.com/p">Nintendo� Switch 2 - Target</a></h2>'
            '<a class="result__snippet" href="x">Buy Nintendo� Switch 2 at Target.</a></div>'
        )
        (found,) = parse_results(page)
        self.assertEqual(found.title, "Nintendo Switch 2 - Target")
        self.assertEqual(found.snippet, "Buy Nintendo Switch 2 at Target.")

    def test_limit_and_garbage(self):
        self.assertEqual(len(parse_results(PAGE, limit=1)), 1)
        self.assertEqual(parse_results(""), [])
        self.assertEqual(parse_results("<div class='results_links'><a class='result__a'>"), [])
        self.assertEqual(parse_results("not html at all"), [])


def make_client(handler):
    def factory(**kwargs):
        return REAL_CLIENT(transport=httpx.MockTransport(handler), **kwargs)
    return factory


class SearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        web_search.reset_state()
        for patcher in (
            patch.object(web_search, "MIN_INTERVAL_SECONDS", 0.0),
            patch("web_search.asyncio.sleep", new=AsyncMock()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def run_search(self, handler, query="iphone 15 pro price"):
        with patch("web_search.httpx.AsyncClient", side_effect=make_client(handler)):
            return await search_web(query)

    async def test_returns_results_and_sends_only_the_query(self):
        seen = {}

        async def handler(request):
            seen["url"] = str(request.url)
            seen["body"] = (await request.aread()).decode()
            seen["headers"] = dict(request.headers)
            return httpx.Response(200, text=PAGE)

        results = await self.run_search(handler)
        self.assertEqual(len(results), 3)
        self.assertEqual(seen["url"], "https://html.duckduckgo.com/html/")
        self.assertEqual(seen["body"], "q=iphone+15+pro+price")  # nothing else is sent
        self.assertEqual(seen["headers"]["user-agent"], web_search.USER_AGENT)
        self.assertNotIn("cookie", seen["headers"])
        self.assertNotIn("authorization", seen["headers"])

    async def test_results_are_cached(self):
        calls = []

        async def handler(request):
            calls.append(1)
            return httpx.Response(200, text=PAGE)

        await self.run_search(handler, "Sony WH-1000XM5 price")
        await self.run_search(handler, "  sony   wh-1000xm5 PRICE ")
        self.assertEqual(len(calls), 1)

    async def test_cache_expires(self):
        calls = []

        async def handler(request):
            calls.append(1)
            return httpx.Response(200, text=PAGE)

        await self.run_search(handler)
        key = next(iter(web_search._cache))
        web_search._cache[key] = (web_search._cache[key][0] - web_search.CACHE_TTL_SECONDS - 1,
                                  web_search._cache[key][1])
        await self.run_search(handler)
        self.assertEqual(len(calls), 2)

    async def test_no_results_is_an_empty_list_not_an_error_and_is_not_cached(self):
        async def handler(request):
            return httpx.Response(200, text="<html><body>No results.</body></html>")

        self.assertEqual(await self.run_search(handler), [])
        self.assertEqual(web_search._cache, {})

    async def test_rate_limit_statuses_block_and_start_a_cooldown(self):
        calls = []

        async def handler(request):
            calls.append(1)
            return httpx.Response(202, text="<html>anomaly-modal</html>")

        with self.assertRaises(WebSearchBlocked) as error:
            await self.run_search(handler)
        self.assertIn("slow down", str(error.exception))
        # While cooling down, no request is made at all.
        with self.assertRaises(WebSearchBlocked) as again:
            await self.run_search(handler, "another query")
        self.assertEqual(len(calls), 1)
        self.assertRegex(str(again.exception), r"about \d+ seconds")

    async def test_each_blocked_status(self):
        for status in (202, 403, 418, 429):
            with self.subTest(status=status):
                web_search.reset_state()

                async def handler(request, status=status):
                    return httpx.Response(status, text="no")

                with self.assertRaises(WebSearchBlocked):
                    await self.run_search(handler)

    async def test_a_200_bot_check_page_is_also_a_block(self):
        async def handler(request):
            return httpx.Response(200, text="<html>Please complete the CAPTCHA</html>")

        with self.assertRaises(WebSearchBlocked):
            await self.run_search(handler)

    async def test_cooldown_ends(self):
        async def blocked(request):
            return httpx.Response(429, text="slow down")

        with self.assertRaises(WebSearchBlocked):
            await self.run_search(blocked)
        web_search._blocked_until = 0.0  # the cooldown has passed

        async def fine(request):
            return httpx.Response(200, text=PAGE)

        self.assertEqual(len(await self.run_search(fine)), 3)

    async def test_other_http_errors(self):
        async def handler(request):
            return httpx.Response(500, text="oops")

        with self.assertRaises(WebSearchError) as error:
            await self.run_search(handler)
        self.assertNotIsInstance(error.exception, WebSearchBlocked)
        self.assertIn("HTTP 500", str(error.exception))

    async def test_timeout_and_offline(self):
        async def slow(request):
            raise httpx.ReadTimeout("too slow", request=request)

        async def offline(request):
            raise httpx.ConnectError("no network", request=request)

        with self.assertRaises(WebSearchError) as timeout:
            await self.run_search(slow)
        self.assertIn("took too long", str(timeout.exception))
        with self.assertRaises(WebSearchError) as down:
            await self.run_search(offline, "q2")
        self.assertIn("couldn't reach the internet", str(down.exception))

    async def test_empty_query(self):
        with self.assertRaises(WebSearchError):
            await search_web("   ")

    async def test_long_queries_are_cut(self):
        seen = {}

        async def handler(request):
            seen["body"] = (await request.aread()).decode()
            return httpx.Response(200, text=PAGE)

        await self.run_search(handler, "x " * 500)
        self.assertLessEqual(len(seen["body"]), web_search.MAX_QUERY_CHARS * 3)

    async def test_searches_are_spaced_out(self):
        async def handler(request):
            return httpx.Response(200, text=PAGE)

        with patch.object(web_search, "MIN_INTERVAL_SECONDS", 6.0):
            await self.run_search(handler, "first query")
            await self.run_search(handler, "second query")
        sleeps = [call.args[0] for call in web_search.asyncio.sleep.await_args_list]
        self.assertEqual(len(sleeps), 1)  # the first needs no wait, the second waits
        self.assertGreater(sleeps[0], 5.0)
        self.assertLessEqual(sleeps[0], 6.0)

    async def test_concurrent_identical_searches_make_one_request(self):
        import asyncio
        calls = []

        async def handler(request):
            calls.append(1)
            await asyncio.sleep(0)
            return httpx.Response(200, text=PAGE)

        with patch("web_search.httpx.AsyncClient", side_effect=make_client(handler)):
            first, second = await asyncio.gather(search_web("same question"), search_web("same question"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(first, second)


class SettingTests(unittest.TestCase):
    def test_on_by_default_and_can_be_turned_off(self):
        import os
        env = {k: v for k, v in os.environ.items() if k != "WEB_SEARCH_ENABLED"}
        with patch.dict(os.environ, env, clear=True):
            self.assertTrue(web_search.web_search_enabled())
        for value, expected in [("off", False), ("0", False), ("false", False), ("on", True), ("", True)]:
            with self.subTest(value=value), patch.dict(os.environ, {"WEB_SEARCH_ENABLED": value}):
                self.assertEqual(web_search.web_search_enabled(), expected)


if __name__ == "__main__":
    unittest.main()
