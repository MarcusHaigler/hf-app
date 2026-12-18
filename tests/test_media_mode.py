from hf_app.controls.media import MediaMode


def test_reset_sequence_clears_media_history():
    mode = MediaMode()
    mode.update_media_sequence("Open_Palm")

    mode.reset_sequence()

    assert mode.last_message == (None, None)
    assert mode.last_sequence is None
    assert mode.curr_media_sequence == [None, None]


def test_media_consumer_updates_sequence_when_border_is_active():
    mode = MediaMode()
    calls = []
    sequence = (
        ("Pointing_Up", None),
        ("Pointing_Up", "left"),
    )
    mode.media_state_mapping[sequence] = lambda: calls.append("previous")

    mode.media_consumer("Pointing_Up", None, border_flag=True)
    mode.media_consumer("Pointing_Up", "left", border_flag=True)

    assert mode.curr_media_sequence == list(sequence)
    assert calls == ["previous"]
