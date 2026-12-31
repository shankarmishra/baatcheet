from baatcheet_lab.voice_lab_server import (
    ALLOWED_BRAIN_ACTIONS,
    _backfill_action_args,
    check_safety_block,
)


def test_allowed_brain_actions_include_screen_controls() -> None:
    for act in ("screen_click", "screen_scroll", "screen_nav", "screen_type"):
        assert act in ALLOWED_BRAIN_ACTIONS


def test_backfill_screen_actions() -> None:
    assert _backfill_action_args("screen_click", {}, "7 dabao") == {"target": "7"}
    assert _backfill_action_args("screen_click", {}, "tap Call") == {"target": "Call"}
    assert _backfill_action_args("screen_scroll", {}, "upar scroll karo") == {"direction": "up"}
    assert _backfill_action_args("screen_scroll", {}, "thoda neeche jaao") == {"direction": "down"}
    assert _backfill_action_args("screen_nav", {}, "home screen") == {"kind": "home"}
    assert _backfill_action_args("screen_type", {}, "type hello world") == {"text": "hello world"}


def test_safety_blocks_still_active() -> None:
    assert check_safety_block("read my OTP") is not None
    assert check_safety_block("pay 500 on UPI") is not None
    assert check_safety_block("delete all my photos") is not None
