from server.text import (
    clean_arabic,
    clean_indonesian,
    clock,
    collapse_loops,
    has_arabic,
    is_garbage,
    normalize_arabic,
    srt_time,
    strip_tashkeel,
)


def test_strip_tashkeel_and_normalize():
    assert strip_tashkeel("مُحَمَّدٌ") == "محمد"
    assert normalize_arabic("الحَدِيثُ الصَّحِيح") == "الحديث الصحيح"
    # alif & ta marbuta diseragamkan
    assert normalize_arabic("أُصُول") == "اصول"
    assert normalize_arabic("سُنَّة") == "سنه"


def test_has_arabic_and_garbage():
    assert has_arabic("الحمد لله")
    assert not has_arabic("alhamdulillah")
    assert is_garbage("")
    assert is_garbage("...")           # tanpa huruf
    assert is_garbage("hello world")   # bukan Arab
    assert not is_garbage("حديث")


def test_collapse_loops():
    text = "الحديث صحيح الحديث صحيح الحديث صحيح"
    out = collapse_loops(text)
    assert out.count("الحديث") == 1


def test_clean_arabic():
    assert clean_arabic("  الحديث ،  صحيح ") == "الحديث ، صحيح"
    assert clean_arabic("، الحديث") == "الحديث"


def test_clean_indonesian():
    out = clean_indonesian("Hadis  ini   sahih .")
    assert out == "Hadis ini sahih."


def test_time_formatters():
    assert srt_time(0) == "00:00:00,000"
    assert srt_time(3661.5) == "01:01:01,500"
    assert clock(61) == "01:01"
    assert clock(3661) == "1:01:01"
