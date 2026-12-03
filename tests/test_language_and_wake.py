from language import pick_transcript, reply_instruction, script_language
from wake import WakeWord


# ---------- language ----------
def test_script_language():
    assert script_language("What is the capital of Pakistan?") == "en"
    assert script_language("پاکستان کا دارالحکومت کیا ہے؟") == "ur"
    assert script_language("aap kaise hain") == "en"  # Roman Urdu is Latin script
    assert script_language("Karachi یعنی کراچی پاکستان کا سب سے بڑا شہر ہے") == "ur"


def test_pick_transcript_only_one_language_heard():
    res = {"en": ("", None), "ur": ("موسم کیسا ہے", 0.87)}
    assert pick_transcript(res, preferred="en") == ("موسم کیسا ہے", "ur")


def test_pick_transcript_prefers_higher_confidence():
    res = {"en": ("what is the weather", 0.95), "ur": ("واٹ از دا ویدر", 0.60)}
    assert pick_transcript(res, preferred="ur") == ("what is the weather", "en")


def test_pick_transcript_missing_confidence_and_stickiness():
    # Google often omits confidence (treated as 0.7); the last-used language wins ties.
    res = {"en": ("hello there", None), "ur": ("ہیلو", 0.75)}
    assert pick_transcript(res, preferred="en")[1] == "en"
    assert pick_transcript(res, preferred="ur")[1] == "ur"


def test_pick_transcript_nothing():
    assert pick_transcript({"en": ("", None)}, preferred="en") == ("", "en")


def test_reply_instruction():
    assert "Urdu script" in reply_instruction("ur")
    assert "Roman Urdu" in reply_instruction("auto")
    assert reply_instruction("en") == "Reply in English."


# ---------- wake word ----------
def test_wake_exact_with_request():
    assert WakeWord("hey assistant").match("Hey assistant, what's the time?") == (True, "what's the time?")


def test_wake_fuzzy_recognition_variants():
    w = WakeWord("hey assistant")
    assert w.match("hi assistant what's the weather")[0]
    assert w.match("hey assistants tell me a joke")[0]
    assert w.match("assistant, set a timer") == (True, "set a timer")


def test_wake_only_wake_word():
    assert WakeWord("hey assistant").match("hey assistant") == (True, "")


def test_wake_absent():
    w = WakeWord("hey assistant")
    assert w.match("what's the weather in Lahore") == (False, "")
    assert w.match("hey what's up")[0] is False
    assert w.match("")[0] is False


def test_wake_disabled_passes_everything():
    w = WakeWord("")
    assert not w.enabled
    assert w.match("anything at all") == (True, "anything at all")


def test_script_hint_only_for_latin_text():
    from language import script_hint
    assert "reply in English" in script_hint("What is my name?")
    assert script_hint("میرا نام کیا ہے؟") is None
