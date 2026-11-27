import unittest

import lookup
from lookup import LookupIntent, compose, detect, extract_prices, site_name
from web_search import SearchResult


def result(title, snippet, url="https://www.example.com/page", site=None):
    host = site or url.split("/")[2].removeprefix("www.")
    return SearchResult(title, url, snippet, host)


class DetectTests(unittest.TestCase):
    def check(self, question, kind, query, **flags):
        intent = detect(question)
        self.assertIsNotNone(intent, question)
        self.assertEqual((intent.kind, intent.query), (kind, query), question)
        for name, value in flags.items():
            self.assertEqual(getattr(intent, name), value, f"{question}: {name}")

    def test_price_questions(self):
        self.check("How much does the iPhone 15 Pro cost?", "price", "iphone 15 pro price")
        self.check("how much is the Sony WH-1000XM5", "price", "sony wh-1000xm5 price")
        self.check("What is the price of a PS5?", "price", "ps5 price")
        self.check("What's the price of AirPods Pro", "price", "airpods pro price")
        self.check("how much does a haircut cost", "price", "haircut price")
        self.check("What does a Tesla Model 3 cost?", "price", "tesla model 3 price")
        self.check("how expensive is the Steam Deck", "price", "steam deck price")
        self.check("Hey Jarvis, can you tell me how much the new MacBook Air costs", "price", "new macbook air price")

    def test_cost_of_a_task(self):
        intent = detect("how much does it cost to fly to Paris")
        self.assertEqual(intent.query, "cost to fly to paris")
        self.assertEqual(intent.subject, "the cost to fly to paris")
        self.assertFalse(intent.needs_item)

    def test_explicit_lookups(self):
        self.check("Look up the Eiffel Tower", "search", "eiffel tower", reference=True)
        self.check("search for electric cars", "search", "electric cars", reference=True)
        self.check("search the web for best laptops", "search", "best laptops", reference=True)
        self.check("Google the tallest building", "search", "tallest building", reference=True)
        self.check("please look up how tall Mount Everest is", "search", "how tall mount everest is")

    def test_look_up_the_price_is_a_price_question(self):
        self.check("look up the price of AirPods Pro", "price", "airpods pro price")
        self.check("search for the cost of a Nintendo Switch", "price", "nintendo switch price")

    def test_news_winners_and_release_dates(self):
        self.check("latest news about OpenAI", "news", "openai news")
        self.check("what's the latest news on the Mars mission", "news", "mars mission news")
        self.check("who won the Super Bowl", "search", "who won the super bowl", reference=False, hint="winner")
        self.check("when does the Nintendo Switch 2 come out", "search", "nintendo switch 2 release date",
                   hint="release")
        self.check("what is the release date of the next Zelda", "search", "next zelda release date")

    def test_pointing_at_something_asks_which_one(self):
        for question in [
            "How much does this iPhone cost?", "how much does it cost", "How much is that?",
            "How much does my phone cost?", "what is the price of this", "look up this",
            "how much are those",
        ]:
            with self.subTest(question=question):
                self.assertTrue(detect(question).needs_item)
        # A model number is enough to name it.
        self.assertFalse(detect("How much does my iPhone 15 cost?").needs_item)

    def test_ordinary_questions_are_not_lookups(self):
        for question in [
            "What is the capital of France?", "Tell me a joke", "How many people are here?",
            "Where is my bottle?", "What do you see?", "What color is the cup?",
            "What did I say my favorite team was?", "My favorite team is the Bulls.",
            "Why is the sky blue?", "How tall is the Eiffel Tower?", "Who is the president?",
            "Do you see a phone?", "Remember that my locker number is 42.", "",
        ]:
            with self.subTest(question=question):
                self.assertIsNone(detect(question))

    def test_math_and_personal_questions_are_not_lookups(self):
        for question in [
            "How much is 5 plus 5?", "how much is 12 times 3", "How much do I weigh?",
            "How much did I pay for coffee?", "how much have I spent", "How much is my rent?",
            "How much do I owe", "what is my balance",
        ]:
            with self.subTest(question=question):
                self.assertIsNone(detect(question))

    def test_huge_input_is_handled(self):
        self.assertIsNone(detect("how " * 50_000))


class PriceExtractionTests(unittest.TestCase):
    def test_finds_real_prices_with_their_site(self):
        results = [
            result("How much does the iPhone 15 Pro cost? | November 2026 - Back Market",
                   "In November2026, iPhone 15 Pro prices starts at $464.00, but prices vary.",
                   "https://www.backmarket.com/x"),
            result("Sony headphones", "The WH-1000XM5, at only $170, is much more affordable.",
                   "https://www.howtogeek.com/y"),
        ]
        mentions = extract_prices(results)
        self.assertEqual([(m.text, m.site) for m in mentions],
                         [("$464", "backmarket.com"), ("$170", "howtogeek.com")])
        self.assertEqual(mentions[0].amount, 464.0)

    def test_starting_at_is_remembered(self):
        m = extract_prices([result("x", "Prices starting at $499 for the base model.")])[0]
        self.assertTrue(m.starting)
        m = extract_prices([result("x", "Now only $499.")])[0]
        self.assertFalse(m.starting)

    def test_skips_prices_that_are_not_the_price(self):
        for snippet in [
            "Was $999, now on sale.",
            "Save $50 on your order.",
            "Highest: $876.31 on Friday",
            "Average: $342 over three months",
            "Free shipping on orders over $35.",
            "Pay $33 per month for 24 months.",
            "Up to $200 off with trade-in.",
            "Get a $25 gift card.",
        ]:
            with self.subTest(snippet=snippet):
                self.assertEqual(extract_prices([result("Phone", snippet)]), [])

    def test_takes_the_current_price_not_the_history(self):
        snippet = "Current: $169.99; Highest: $876.31 on Friday; Lowest: $169.99; Average: $342"
        mentions = extract_prices([result("Price history", snippet, "https://pangoly.com/p")])
        self.assertEqual([m.text for m in mentions], ["$169.99"])

    def test_one_price_per_site_and_thousands_separators(self):
        results = [
            result("Laptop $1,299.99", "Also $1,199", "https://www.bestbuy.com/a"),
            result("Laptop again $1,100", "", "https://www.bestbuy.com/b"),
            result("Laptop", "£1,049 in the UK", "https://www.currys.co.uk/c"),
        ]
        mentions = extract_prices(results)
        self.assertEqual([(m.text, m.site) for m in mentions],
                         [("$1,299.99", "bestbuy.com"), ("£1,049", "currys.co.uk")])

    def test_price_change_uses_the_new_price(self):
        # Real Nintendo result: the old price came first, and the first version of
        # the code reported it as the current price.
        snippet = ("05/07/26 Price Revision for Nintendo Switch 2 System Beginning on September 1, 2026, "
                   "Nintendo of America will revise the MSRP of the Nintendo Switch 2 system in the U.S. "
                   "from $449.99 to $499.99.")
        mentions = extract_prices([result("Price Revision for Nintendo Switch 2", snippet, "https://www.nintendo.com/n")])
        self.assertEqual([m.text for m in mentions], ["$499.99"])
        self.assertFalse(mentions[0].starting)

    def test_a_price_range_is_not_a_price(self):
        self.assertEqual(extract_prices([result("Haircuts", "Prices range from $20 to $50 depending on the salon.")]), [])

    def test_bundle_discounts_are_not_the_price(self):
        # Real IGN result that was reported as "ign.com lists it at $50".
        snippet = "Nintendo Announces 2026 Black Friday Sale, Including $50 Switch 2 Bundle Discount Look forward to discounts."
        self.assertEqual(extract_prices([result("Switch 2 Black Friday Deal", snippet, "https://www.ign.com/x")]), [])
        self.assertEqual(extract_prices([result("x", "Get $20 off now")]), [])
        self.assertEqual(extract_prices([result("x", "$15 rebate on every purchase")]), [])

    def test_ignores_silly_amounts_and_non_prices(self):
        self.assertEqual(extract_prices([result("x", "Only $0.50. Costs $250,000. Version 2.0 ($) 15 Pro")]), [])


class SiteNameTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(site_name("www.bestbuy.com"), "Best Buy")
        self.assertEqual(site_name("backmarket.com"), "Back Market")
        self.assertEqual(site_name("en.wikipedia.org"), "Wikipedia")
        self.assertEqual(site_name("sameday.costco.com"), "Costco")
        self.assertEqual(site_name("www.smallshop.example.org"), "example.org")
        self.assertEqual(site_name("localhost"), "localhost")


PRICE_INTENT = LookupIntent("price", "iphone 15 pro", "iphone 15 pro price")


class ComposeTests(unittest.TestCase):
    def test_price_answer_names_sources_and_hedges(self):
        results = [
            result("Phone - Back Market", "Prices starts at $464.00 for refurbished.", "https://www.backmarket.com/x"),
            result("Phone - Target", "Read reviews and buy at Target.", "https://www.target.com/t"),
            result("Phone deal", "Only $499 right now", "https://www.bestbuy.com/b"),
        ]
        answer = compose(PRICE_INTENT, results)
        self.assertIn("Back Market lists it at $464.", answer.text.replace("starting at ", "at "))
        self.assertIn("Best Buy lists it at $499.", answer.text)
        self.assertIn("can be out of date", answer.text)
        self.assertIn("seller, condition and storage", answer.text)
        self.assertNotIn("http", answer.text)  # links are shown, not read aloud
        self.assertEqual(answer.confidence, "medium")  # two prices within 50%
        urls = [s["url"] for s in answer.sources]
        self.assertEqual(urls[:2], ["https://www.backmarket.com/x", "https://www.bestbuy.com/b"])
        self.assertTrue(all(set(s) == {"title", "url", "site"} for s in answer.sources))

    def test_wildly_different_prices_are_flagged_not_presented_as_fact(self):
        results = [
            result("a", "From $99", "https://www.ebay.com/a"),
            result("b", "Only $999", "https://www.amazon.com/b"),
        ]
        answer = compose(PRICE_INTENT, results)
        self.assertEqual(answer.confidence, "low")
        self.assertIn("These prices differ a lot", answer.text)
        self.assertIn("different models, bundles or conditions", answer.text)

    def test_no_price_found_says_so(self):
        answer = compose(PRICE_INTENT, [result("Shop phones", "Find low everyday prices.")])
        self.assertIn("none of the results showed a clear price", answer.text)
        self.assertNotIn("$", answer.text)
        self.assertEqual(answer.confidence, "low")
        self.assertEqual(len(answer.sources), 1)

    def test_no_results_at_all(self):
        answer = compose(PRICE_INTENT, [])
        self.assertIn("didn't find anything", answer.text)
        self.assertEqual(answer.sources, [])
        self.assertIsNone(answer.confidence)

    def test_at_most_three_prices_and_four_sources(self):
        results = [result(f"r{i}", f"Only ${100 + i}", f"https://shop{i}.example.com/p") for i in range(8)]
        answer = compose(PRICE_INTENT, results)
        self.assertEqual(answer.text.count(" lists it "), 3)
        self.assertEqual(len(answer.sources), 4)

    def test_look_up_prefers_an_encyclopedia_result_over_a_marketing_page(self):
        # Real result order for "look up the eiffel tower": the tower's own ticket
        # site came first, Wikipedia second.
        intent = LookupIntent("search", "eiffel tower", "eiffel tower", reference=True)
        results = [
            result("Eiffel Tower official site", "YOUR VISIT, YOUR EXPERIENCE. The best prices are guaranteed.",
                   "https://www.toureiffel.paris/en"),
            result("Eiffel Tower - Wikipedia", "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
                   "https://en.wikipedia.org/wiki/Eiffel_Tower"),
        ]
        answer = compose(intent, results)
        self.assertEqual(
            answer.text, "According to Wikipedia: The Eiffel Tower is a wrought-iron lattice tower in Paris, France."
        )
        self.assertEqual(answer.sources[0]["site"], "Wikipedia")  # the quoted page is listed first
        self.assertEqual(answer.confidence, "medium")

    def test_look_up_without_an_encyclopedia_quotes_the_top_result(self):
        intent = LookupIntent("search", "best laptops", "best laptops", reference=True)
        results = [result("Best laptops", "Our top picks for 2026.", "https://www.cnet.com/best")]
        answer = compose(intent, results)
        self.assertEqual(answer.text, "According to CNET: Our top picks for 2026.")
        self.assertEqual(answer.confidence, "low")

    def test_who_won_picks_the_snippet_that_holds_the_answer(self):
        # Real results for "who won the world series 2025": the Wikipedia intro
        # (first) never says who won; Baseball-Reference does.
        intent = detect("who won the World Series in 2025")
        results = [
            result("2025 World Series - Wikipedia",
                   "The 2025 World Series was the championship series of Major League Baseball's 2025 season.",
                   "https://en.wikipedia.org/wiki/2025_World_Series"),
            result("World Series Winners by Year - ESPN",
                   "View a comprehensive list of every single MLB World Series champion from 1903 to present.",
                   "https://www.espn.com/mlb/worldseries/history/winners"),
            result("2025 World Series - Los Angeles Dodgers over Toronto Blue Jays (4-3 ..",
                   "2025 World Series - Los Angeles Dodgers over Toronto Blue Jays (4-3) series statistics and schedule",
                   "https://www.baseball-reference.com/postseason/2025_WS.shtml"),
        ]
        answer = compose(intent, results)
        self.assertIn("According to Baseball-Reference:", answer.text)
        self.assertIn("Dodgers over Toronto Blue Jays", answer.text)
        self.assertEqual(answer.sources[0]["site"], "Baseball-Reference")
        self.assertEqual(answer.confidence, "low")  # a heuristic pick: always shown as unsure

    def test_real_world_series_snippets_pick_the_result_line(self):
        # Real full snippets: Wikipedia's is cut off at "The series was ..." and
        # mentions "champion" twice, but never says who won.
        intent = detect("Who won the World Series in 2025?")
        results = [
            result("2025 World Series - Wikipedia",
                   "The 2025 World Series (branded as the 2025 World Series presented by Capital One) was the "
                   "championship series of Major League Baseball 's (MLB) 2025 season. The 121st edition of the "
                   "World Series, it was a best-of-seven playoff between the National League (NL) champion and "
                   "defending World Series champion Los Angeles Dodgers and the American League (AL) champion "
                   "Toronto Blue Jays. The series was ...", "https://en.wikipedia.org/wiki/2025_World_Series"),
            result("World Series Winners by Year - ESPN",
                   "View a comprehensive list of every single MLB World Series champion from 1903 to present.",
                   "https://www.espn.com/mlb/worldseries/history/winners"),
            result("2025 World Series - Los Angeles Dodgers over Toronto Blue Jays (4-3 ..",
                   "2025 World Series - Los Angeles Dodgers over Toronto Blue Jays (4-3) series statistics and "
                   "schedule on Baseball-Reference.com", "https://www.baseball-reference.com/postseason/2025_WS.shtml"),
            result("2025 WORLD SERIES - Baseball Almanac",
                   "The 2025 World Series was the 121st edition of the World Series, a best-of-seven playoff between "
                   "the NL champion Los Angeles Dodgers, and the AL champion Toronto Blue Jays.",
                   "https://www.baseball-almanac.com/ws/yr2025ws.shtml"),
        ]
        answer = compose(intent, results)
        self.assertTrue(answer.text.startswith("According to Baseball-Reference: 2025 World Series - Los Angeles Dodgers over"),
                        answer.text)

    def test_the_sentence_that_states_the_answer_is_quoted(self):
        intent = detect("who won the world series")
        snippet = ("The 2025 World Series was held in October. It was a long and exciting series for everyone. "
                   "The Dodgers won the series four games to three. Fans celebrated downtown for days afterwards.")
        answer = compose(intent, [result("World Series", snippet, "https://www.espn.com/a")])
        self.assertEqual(answer.text, "According to ESPN: The Dodgers won the series four games to three.")

    def test_snippets_cut_off_mid_sentence_lose_the_unfinished_part(self):
        intent = LookupIntent("search", "x", "x", reference=True)
        answer = compose(intent, [result("t", "First complete sentence here, with enough words to count. The series was ...",
                                         "https://en.wikipedia.org/wiki/X")])
        self.assertEqual(answer.text, "According to Wikipedia: First complete sentence here, with enough words to count.")

    def test_pronunciation_guides_and_spacing_are_cleaned_for_speech(self):
        # Real Wikipedia text for the Eiffel Tower, plus the "Baseball 's" spacing bug.
        intent = LookupIntent("search", "eiffel tower", "eiffel tower", reference=True)
        snippet = ("The Eiffel Tower (/ ˈaɪfəl / ⓘ EYE-fəl; French: Tour Eiffel [tuʁ ɛfɛl] ⓘ) is a lattice tower on "
                   "the Champ de Mars in Paris, France. It was named after Major League Baseball 's founder.")
        text = compose(intent, [result("Eiffel Tower", snippet, "https://en.wikipedia.org/wiki/Eiffel_Tower")]).text
        self.assertEqual(
            text,
            "According to Wikipedia: The Eiffel Tower is a lattice tower on the Champ de Mars in Paris, France. "
            "It was named after Major League Baseball's founder.",
        )
        self.assertNotIn("ⓘ", text)

    def test_a_strong_winner_word_beats_a_league_champion_mention(self):
        intent = detect("who won the world series")
        results = [
            result("World Series", "The NL champion Dodgers and the AL champion Blue Jays played.", "https://a.example.com/1"),
            result("World Series result", "The Dodgers won the World Series in seven games.", "https://b.example.com/2"),
        ]
        self.assertIn("The Dodgers won the World Series", compose(intent, results).text)

    def test_release_date_picks_the_snippet_with_a_date(self):
        intent = detect("when does the Nintendo Switch 2 come out")
        results = [
            result("Switch 2", "Power up your play with Nintendo Switch 2.", "https://www.nintendo.com/a"),
            result("Nintendo Switch 2 release date", "Nintendo Switch 2 launches on June 5, 2025 worldwide.",
                   "https://www.ign.com/b"),
        ]
        self.assertIn("June 5, 2025", compose(intent, results).text)

    def test_news_is_labelled_as_news_and_takes_the_top_result(self):
        intent = LookupIntent("news", "openai", "openai news")
        results = [result("First", "First story.", "https://www.theverge.com/1"),
                   result("Second", "Second story.", "https://www.cnet.com/2")]
        self.assertEqual(compose(intent, results).text, "The top news result is from The Verge: First story.")

    def test_long_snippets_are_trimmed_at_a_sentence(self):
        long = "First sentence here. " + "Filler words go on and on. " * 30
        answer = compose(LookupIntent("search", "x", "x"), [result("t", long)])
        self.assertLess(len(answer.text), lookup.SNIPPET_CHARS + 60)
        self.assertTrue(answer.text.endswith("."))

    def test_results_without_summaries(self):
        answer = compose(LookupIntent("search", "x", "x"), [result("Title only", "")])
        self.assertIn("none had a summary", answer.text)

    def test_needs_item_asks_which_one(self):
        text = lookup.needs_item_answer(detect("How much does this iPhone cost?"))
        self.assertIn("Which one do you mean?", text)
        self.assertIn("iPhone 15 Pro", text)


if __name__ == "__main__":
    unittest.main()
