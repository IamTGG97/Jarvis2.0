import unittest

from statements import acknowledge, is_statement


class AcknowledgeTests(unittest.TestCase):
    def test_plain_facts_are_acknowledged_in_second_person(self):
        cases = {
            "My favorite team is the Chicago Bulls.": "Got it, your favorite team is the Chicago Bulls. I'll remember that.",
            "I have a dog named Biscuit.": "Got it, you have a dog named Biscuit. I'll remember that.",
            "My sister's name is Maya.": "Got it, your sister's name is Maya. I'll remember that.",
            "I study computer science.": "Got it, you study computer science. I'll remember that.",
            "I drink black coffee every morning.": "Got it, you drink black coffee every morning. I'll remember that.",
            "My favorite drink is mango lassi.": "Got it, your favorite drink is mango lassi. I'll remember that.",
            "My car is red": "Got it, your car is red. I'll remember that.",
            "My mug is the white one": "Got it, your mug is the white one. I'll remember that.",
            "I like the color blue.": "Got it, you like the color blue. I'll remember that.",
            "I'm a junior at Ohio State.": "Got it, you're a junior at Ohio State. I'll remember that.",
            "I am 20 years old.": "Got it, you are 20 years old. I'll remember that.",
            "I'm from Chicago": "Got it, you're from Chicago. I'll remember that.",
            "I'm allergic to peanuts.": "Got it, you're allergic to peanuts. I'll remember that.",
        }
        for transcript, expected in cases.items():
            with self.subTest(transcript=transcript):
                self.assertEqual(acknowledge(transcript), expected)

    def test_unfamiliar_sentence_shapes_are_left_to_the_model(self):
        # Not "my X is ..." or "I <fact verb> ...": the model may handle these.
        self.assertIsNone(acknowledge("My mom gave me a puppy."))

    def test_pronouns_are_swapped_everywhere(self):
        self.assertEqual(
            acknowledge("My name is George and my dog loves me."),
            "Got it, your name is George and your dog loves you. I'll remember that.",
        )
        self.assertEqual(
            acknowledge("I have a laptop and a phone of my own."),
            "Got it, you have a laptop and a phone of your own. I'll remember that.",
        )

    def test_whisper_output_without_punctuation_or_capitals(self):
        self.assertEqual(
            acknowledge("my favorite team is the chicago bulls"),
            "Got it, your favorite team is the chicago bulls. I'll remember that.",
        )

    def test_remember_that_lead_ins(self):
        self.assertEqual(
            acknowledge("Remember that my locker number is 42."),
            "Got it, your locker number is 42. I'll remember that.",
        )
        self.assertEqual(
            acknowledge("Hey Jarvis, please remember that I have a dentist appointment on Friday."),
            "Got it, you have a dentist appointment on Friday. I'll remember that.",
        )

    def test_long_statements_get_a_short_acknowledgement(self):
        long_fact = (
            "I have a very big family in different cities and states and countries "
            "across the entire world and I love visiting every one of them"
        )
        self.assertEqual(acknowledge(long_fact), "Got it. I'll remember that.")

    def test_questions_and_requests_go_to_the_language_model(self):
        for transcript in [
            "What is my favorite team?",
            "My favorite team is the Bulls, did they win?",
            "My bottle, what color is it?",
            "Which team do I root for?",
            "I want to know the capital of France.",
            "I need help with math.",
            "I would like a joke.",
            "I'm trying to find my keys.",
            "I was wondering what time it is",
            "Tell me what I said earlier",
            "Can you remember my name",
            "My name is George and what is yours",
            "I think the sky is green",
            "Do I have a dog?",
            "Remind me that I have class",
            "Please look up my favorite team",
            "I like how you answer, can you do more of that",
            "",
            "   ",
        ]:
            with self.subTest(transcript=transcript):
                self.assertIsNone(acknowledge(transcript))
                self.assertFalse(is_statement(transcript))

    def test_moods_and_chatter_are_not_stored_facts(self):
        for transcript in [
            "I'm tired.", "I'm ready", "I'm back", "I'm hungry", "I'm done", "I am sorry",
            "Hello", "Thanks Jarvis", "Okay", "Good morning", "That's cool",
        ]:
            with self.subTest(transcript=transcript):
                self.assertIsNone(acknowledge(transcript))

    def test_statements_about_groups_are_left_to_the_model(self):
        for transcript in ["We have a cat.", "Our house is blue.", "My wife and I live in Chicago.", "I like us"]:
            with self.subTest(transcript=transcript):
                self.assertIsNone(acknowledge(transcript))

    def test_visual_statements_are_not_swallowed(self):
        # Present-moment scene talk is not a fact to store.
        for transcript in ["I see a dog", "I'm holding a phone", "Look at my shirt"]:
            with self.subTest(transcript=transcript):
                self.assertIsNone(acknowledge(transcript))

    def test_curly_apostrophes_and_extra_spaces(self):
        self.assertEqual(
            acknowledge("My   sister’s name   is Maya."),
            "Got it, your sister's name is Maya. I'll remember that.",
        )

    def test_huge_input_is_rejected_quickly(self):
        self.assertIsNone(acknowledge("my dog is " + "very " * 5000 + "big"))


if __name__ == "__main__":
    unittest.main()
