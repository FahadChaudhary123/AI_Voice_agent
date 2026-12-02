"""Urdu layout helpers for the Tk window (no window is opened)."""
from gui import rtl_line


def test_urdu_words_reversed_letters_kept():
    line = "پاکستان کا سب سے بڑا شہر"
    assert rtl_line(line) == "شہر بڑا سے سب کا پاکستان"


def test_english_run_inside_urdu_keeps_its_order():
    line = "میرا پسندیدہ شہر New York City ہے"
    assert rtl_line(line) == "ہے New York City شہر پسندیدہ میرا"


def test_numbers_stay_in_place():
    assert rtl_line("درجہ حرارت 21 ڈگری") == "ڈگری 21 حرارت درجہ"


def test_round_trip_is_identity():
    line = "آج لاہور میں موسم 21 ڈگری ہے"
    assert rtl_line(rtl_line(line)) == line
