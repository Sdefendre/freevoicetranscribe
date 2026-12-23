import threading
import unittest
from unittest.mock import patch

import Quartz

from fvt.hotkey import (
    ESCAPE_KEYCODE,
    F13_KEYCODE,
    FN_FLAG,
    LEFT_CONTROL_FLAG,
    RIGHT_CONTROL_FLAG,
    RIGHT_OPTION_FLAG,
    SPACE_KEYCODE,
    FnListener,
)


class HotkeyTests(unittest.TestCase):
    def _space_event(self, listener, *, active):
        actions = []
        listener._dispatch = actions.append
        listener._key_down = True
        listener.set_recording_active(active)

        def field(_event, requested):
            if requested == Quartz.kCGKeyboardEventAutorepeat:
                return 0
            return SPACE_KEYCODE

        event = object()
        with patch.object(Quartz, "CGEventGetIntegerValueField", side_effect=field):
            result = listener._callback(None, Quartz.kCGEventKeyDown, event, None)
        return event, result, actions

    def test_fn_space_is_not_suppressed_while_idle(self):
        listener = FnListener(lambda: None, lambda: None, lambda: None)
        event, result, actions = self._space_event(listener, active=False)
        self.assertIs(result, event)
        self.assertEqual(actions, [])

    def test_fn_space_is_suppressed_only_during_active_recording(self):
        listener = FnListener(lambda: None, lambda: None, lambda: None)
        _event, result, actions = self._space_event(listener, active=True)
        self.assertIsNone(result)
        self.assertEqual(actions, ["hands_free"])

    def _key_event(self, listener, keycode, *, repeat, key_up=False):
        def field(_event, requested):
            if requested == Quartz.kCGKeyboardEventAutorepeat:
                return 1 if repeat else 0
            return keycode

        event = object()
        event_type = Quartz.kCGEventKeyUp if key_up else Quartz.kCGEventKeyDown
        with patch.object(Quartz, "CGEventGetIntegerValueField", side_effect=field):
            return listener._callback(None, event_type, event, None), event

    def test_held_space_and_escape_stay_out_of_the_focused_app(self):
        listener = FnListener(lambda: None, lambda: None, lambda: None, lambda: None)
        actions = []
        listener._dispatch = actions.append
        listener._key_down = True
        listener.set_recording_active(True)

        space_down, space_event = self._key_event(listener, SPACE_KEYCODE, repeat=False)
        space_repeat, _event = self._key_event(listener, SPACE_KEYCODE, repeat=True)
        listener.set_recording_active(False)
        space_up, _event = self._key_event(
            listener, SPACE_KEYCODE, repeat=False, key_up=True
        )
        self.assertIsNone(space_down)
        self.assertIsNone(space_repeat)
        self.assertIsNone(space_up)
        self.assertEqual(actions, ["hands_free"])

        listener.set_recording_active(True)
        escape_down, _event = self._key_event(listener, ESCAPE_KEYCODE, repeat=False)
        escape_repeat, escape_event = self._key_event(
            listener, ESCAPE_KEYCODE, repeat=True
        )
        escape_up, _event = self._key_event(
            listener, ESCAPE_KEYCODE, repeat=False, key_up=True
        )
        self.assertIsNone(escape_down)
        self.assertIsNone(escape_repeat)
        self.assertIsNone(escape_up)
        self.assertEqual(actions, ["hands_free", "cancel"])
        self.assertIsNotNone(space_event)
        self.assertIsNotNone(escape_event)

    def test_missed_release_does_not_swallow_the_next_ordinary_space(self):
        listener = FnListener(lambda: None, lambda: None, lambda: None, lambda: None)
        listener._dispatch = lambda _action: None
        listener._key_down = True
        listener.set_recording_active(True)

        hidden_down, _event = self._key_event(listener, SPACE_KEYCODE, repeat=False)
        self.assertIsNone(hidden_down)

        # The matching release never reached the tap, then recording ended.
        listener.set_recording_active(False)
        listener._key_down = False
        later_down, later_event = self._key_event(listener, SPACE_KEYCODE, repeat=False)
        later_up, up_event = self._key_event(
            listener, SPACE_KEYCODE, repeat=False, key_up=True
        )
        self.assertIs(later_down, later_event)
        self.assertIs(later_up, up_event)

    def test_start_waits_for_run_loop_health_and_stop_is_bounded(self):
        listener = FnListener(
            lambda: None,
            lambda: None,
            startup_timeout=0.2,
            stop_timeout=0.2,
        )
        run_loop_stopped = threading.Event()
        with (
            patch.object(listener, "_create_tap", return_value=object()),
            patch.object(
                Quartz, "CFMachPortCreateRunLoopSource", return_value=object()
            ),
            patch.object(Quartz, "CFRunLoopGetCurrent", return_value=object()),
            patch.object(Quartz, "CFRunLoopAddSource"),
            patch.object(Quartz, "CGEventTapEnable"),
            patch.object(
                Quartz,
                "CFRunLoopRun",
                side_effect=lambda: run_loop_stopped.wait(1.0),
            ),
            patch.object(
                Quartz,
                "CFRunLoopStop",
                side_effect=lambda _loop: run_loop_stopped.set(),
            ),
            patch.object(Quartz, "CFMachPortInvalidate"),
        ):
            self.assertTrue(listener.start())
            self.assertTrue(listener.is_healthy)
            self.assertTrue(listener.stop())
            self.assertFalse(listener.is_healthy)

    def test_startup_failure_is_reported_before_start_returns(self):
        listener = FnListener(
            lambda: None,
            lambda: None,
            startup_timeout=0.2,
            stop_timeout=0.2,
        )
        with (
            patch.object(listener, "_create_tap", return_value=object()),
            patch.object(
                Quartz,
                "CFMachPortCreateRunLoopSource",
                side_effect=RuntimeError("source failed"),
            ),
            patch.object(Quartz, "CFMachPortInvalidate"),
        ):
            self.assertFalse(listener.start())
        self.assertFalse(listener.is_healthy)
        self.assertIn("could not start", listener.last_error.lower())

    def test_fn_flag_change_dispatches_press_and_release(self):
        listener = FnListener(lambda: None, lambda: None)
        actions = []
        listener._dispatch = actions.append
        event = object()

        with patch.object(Quartz, "CGEventGetFlags", return_value=FN_FLAG):
            listener._callback(None, Quartz.kCGEventFlagsChanged, event, None)
        with patch.object(Quartz, "CGEventGetFlags", return_value=0):
            listener._callback(None, Quartz.kCGEventFlagsChanged, event, None)

        self.assertEqual(actions, ["press", "release"])

    def test_right_option_ignores_fn_and_tracks_its_own_flag(self):
        listener = FnListener(lambda: None, lambda: None, record_key="right-option")
        actions = []
        listener._dispatch = actions.append
        event = object()

        with patch.object(Quartz, "CGEventGetFlags", return_value=FN_FLAG):
            listener._callback(None, Quartz.kCGEventFlagsChanged, event, None)
        self.assertEqual(actions, [])

        with patch.object(Quartz, "CGEventGetFlags", return_value=RIGHT_OPTION_FLAG):
            listener._callback(None, Quartz.kCGEventFlagsChanged, event, None)
        self.assertEqual(actions, ["press"])

    def test_left_control_ignores_right_control_and_tracks_press_and_release(self):
        listener = FnListener(lambda: None, lambda: None, record_key="left-control")
        actions = []
        listener._dispatch = actions.append
        event = object()

        for flags in (
            RIGHT_CONTROL_FLAG,
            RIGHT_CONTROL_FLAG | LEFT_CONTROL_FLAG,
            RIGHT_CONTROL_FLAG,
            0,
        ):
            with patch.object(Quartz, "CGEventGetFlags", return_value=flags):
                self.assertIs(
                    listener._callback(None, Quartz.kCGEventFlagsChanged, event, None),
                    event,
                )

        self.assertEqual(actions, ["press", "release"])

    def _f13_keydown(self, listener, *, repeat):
        def field(_event, requested):
            if requested == Quartz.kCGKeyboardEventAutorepeat:
                return 1 if repeat else 0
            return F13_KEYCODE

        event = object()
        with patch.object(Quartz, "CGEventGetIntegerValueField", side_effect=field):
            result = listener._callback(None, Quartz.kCGEventKeyDown, event, None)
        return event, result

    def test_f13_keydown_is_suppressed_and_dispatches_press(self):
        listener = FnListener(lambda: None, lambda: None, record_key="f13")
        actions = []
        listener._dispatch = actions.append
        _event, result = self._f13_keydown(listener, repeat=False)
        self.assertIsNone(result)
        self.assertEqual(actions, ["press"])

    def test_f13_autorepeat_is_swallowed_without_extra_press(self):
        listener = FnListener(lambda: None, lambda: None, record_key="f13")
        actions = []
        listener._dispatch = actions.append
        _event, first = self._f13_keydown(listener, repeat=False)
        _event, repeated = self._f13_keydown(listener, repeat=True)
        self.assertIsNone(first)
        self.assertIsNone(repeated)
        self.assertEqual(actions, ["press"])

    def test_set_record_key_rejects_unknown_ids(self):
        listener = FnListener(lambda: None, lambda: None)
        listener.set_record_key("banana")
        self.assertEqual(listener.record_key, "fn")
        listener.set_record_key("f13")
        self.assertEqual(listener.record_key, "f13")

    def test_uses_listen_only_tap_without_full_accessibility(self):
        listener = FnListener(lambda: None, lambda: None, record_key="left-control")
        with (
            patch.object(Quartz, "CGPreflightPostEventAccess", return_value=False),
            patch.object(Quartz, "CGEventTapCreate", return_value=None) as create,
        ):
            listener._create_tap()
        self.assertTrue(listener.listen_only)
        self.assertEqual(create.call_args.args[2], Quartz.kCGEventTapOptionListenOnly)

    def test_uses_filtering_tap_with_full_accessibility(self):
        listener = FnListener(lambda: None, lambda: None, record_key="left-control")
        with (
            patch.object(Quartz, "CGPreflightPostEventAccess", return_value=True),
            patch.object(Quartz, "CGEventTapCreate", return_value=None) as create,
        ):
            listener._create_tap()
        self.assertFalse(listener.listen_only)
        self.assertEqual(create.call_args.args[2], Quartz.kCGEventTapOptionDefault)

    def test_reports_input_monitoring_when_listen_only_tap_fails(self):
        listener = FnListener(lambda: None, lambda: None, record_key="left-control")
        with (
            patch.object(Quartz, "CGPreflightPostEventAccess", return_value=False),
            patch.object(Quartz, "CGEventTapCreate", return_value=None),
            patch.object(Quartz, "CGPreflightListenEventAccess", return_value=False),
            patch.object(Quartz, "CGRequestListenEventAccess") as request,
        ):
            self.assertFalse(listener.start())
        request.assert_called_once()
        self.assertIn("Input Monitoring", listener.last_error)


if __name__ == "__main__":
    unittest.main()
