from server.glossary import arabic_hotwords, arabic_prompt, fix_arabic, post_edit, term_hits


def test_post_edit_kbbi():
    assert post_edit("hadits ini sholat") == "Hadis ini salat"
    assert post_edit("dzikir setelah shalat") .startswith("Zikir")


def test_post_edit_leaves_unknown_words():
    text = "Matan hadis ini sahih"
    assert post_edit(text) == text


def test_fix_arabic_and_terms():
    assert "صلى الله عليه وسلم" in fix_arabic("قال النبي صلى الله عليه و سلم")
    hits = term_hits("قال النبي صلى الله عليه وسلم إن الحديث صحيح")
    assert any("hadis" in h for h in hits)


def test_arabic_prompt_is_context_tail_only():
    p = arabic_prompt("هذا آخر كلام الشيخ")
    assert p == "هذا آخر كلام الشيخ"
    assert arabic_prompt("") == ""


def test_arabic_hotwords_has_kitab_terms():
    h = arabic_hotwords()
    assert "حديث" in h and "فقه" in h
    assert h.count(",") <= 30
