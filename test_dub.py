from dub import Segment, batch_segments, merge_close_segments, normalize_segment_text


def test_batch_segments_groups_by_five():
    segments = [Segment(index=i, start=i, end=i + 1, text=f"s{i}") for i in range(12)]

    batches = batch_segments(segments, batch_size=5)

    assert len(batches) == 3
    assert [len(batch) for batch in batches] == [5, 5, 2]
    assert [seg.index for seg in batches[0]] == [0, 1, 2, 3, 4]
    assert [seg.index for seg in batches[2]] == [10, 11]


def test_merge_close_segments_combines_short_gaps():
    segments = [
        Segment(index=0, start=0.0, end=1.2, text="Hello"),
        Segment(index=1, start=1.3, end=2.1, text="world"),
        Segment(index=2, start=8.0, end=9.5, text="later"),
    ]

    merged = merge_close_segments(segments, gap_threshold=0.75)

    assert len(merged) == 2
    assert merged[0].start == 0.0
    assert merged[0].end == 2.1
    assert merged[0].text == "Hello world"
    assert merged[1].start == 8.0
    assert merged[1].end == 9.5


def test_normalize_segment_text_keeps_emotional_cues():
    assert normalize_segment_text("hahaha that was funny") == "Laughing. That was funny"
    assert normalize_segment_text("I am crying today") == "I am crying today"
    assert normalize_segment_text("  sobbing loudly  ") == "Crying. Loudly"
