"""Small native setup, menu-bar, and recording HUD surfaces."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import AppKit
import numpy as np
import objc
import rumps
from Foundation import NSAttributedString, NSObject, NSTimer

from .contracts import ScreenFrame
from .file_audio import (
    AUDIO_FILE_SUFFIXES,
    is_supported_audio_path,
    suggested_transcript_name,
    write_transcript_text,
)
from .models import PROFILE_ORDER, profile_for
from .state import AppSnapshot, AppState, DictationMode, PermissionState
from .storage import (
    KNOWN_APP_NAMES,
    RECORD_KEY_IDS,
    RECORD_KEY_MENU_LABELS,
    normalize_record_key,
)

HUD_WIDTH = 424
HUD_HEIGHT = 82
HUD_COMPACT_WIDTH = 178
HUD_COMPACT_HEIGHT = 36
HUD_IDLE_WIDTH = 44
HUD_IDLE_HEIGHT = 10
HUD_IDLE_STATES = {AppState.IDLE, AppState.SETUP_REQUIRED}
HUD_SCREEN_MARGIN = 12
HUD_BOTTOM_OFFSET = 72


def _label(frame, text: str, *, size: float = 13, bold: bool = False):
    field = AppKit.NSTextField.alloc().initWithFrame_(frame)
    field.setStringValue_(text)
    field.setBezeled_(False)
    field.setDrawsBackground_(False)
    field.setEditable_(False)
    field.setSelectable_(False)
    weight = AppKit.NSFontWeightSemibold if bold else AppKit.NSFontWeightRegular
    field.setFont_(AppKit.NSFont.systemFontOfSize_weight_(size, weight))
    return field


def _set_label_text(field, text: str, *, accessibility_label: str | None = None):
    """Keep visible and assistive text synchronized for dynamic labels."""
    changed = str(field.stringValue()) != text
    field.setStringValue_(text)
    field.setAccessibilityLabel_(accessibility_label or text)
    if changed:
        try:
            AppKit.NSAccessibilityPostNotification(
                field, AppKit.NSAccessibilityValueChangedNotification
            )
        except Exception:
            pass


def _set_button_state(
    button,
    title: str,
    *,
    enabled: bool,
    help_text: str | None = None,
) -> None:
    """Update every user-visible and VoiceOver-facing button property together."""
    changed = str(button.title()) != title
    button.setTitle_(title)
    button.setEnabled_(enabled)
    button.setAccessibilityLabel_(title)
    button.setAccessibilityHelp_(help_text or title)
    if changed:
        try:
            AppKit.NSAccessibilityPostNotification(
                button, AppKit.NSAccessibilityTitleChangedNotification
            )
        except Exception:
            pass


def _profile_segment_index(profile_id: str) -> int:
    try:
        return PROFILE_ORDER.index(profile_id)
    except ValueError:
        return PROFILE_ORDER.index("accurate")


def _segmented_profile_picker(frame, target, action: bytes):
    """Two-option Fast / Accurate control shared by setup and settings."""
    control = AppKit.NSSegmentedControl.alloc().initWithFrame_(frame)
    control.setSegmentCount_(len(PROFILE_ORDER))
    for index, profile_id in enumerate(PROFILE_ORDER):
        control.setLabel_forSegment_(profile_for(profile_id).label, index)
    control.setSelectedSegment_(_profile_segment_index("accurate"))
    control.setTarget_(target)
    control.setAction_(action)
    control.setSegmentStyle_(AppKit.NSSegmentStyleRounded)
    control.setTrackingMode_(AppKit.NSSegmentSwitchTrackingSelectOne)
    control.setAccessibilityLabel_("Speech model")
    control.setAccessibilityHelp_(
        "Fast is a smaller local Whisper model. Accurate is distil-large-v3."
    )
    return control


def _progress_bar(frame):
    indicator = AppKit.NSProgressIndicator.alloc().initWithFrame_(frame)
    indicator.setStyle_(AppKit.NSProgressIndicatorStyleBar)
    indicator.setIndeterminate_(False)
    indicator.setMinValue_(0.0)
    indicator.setMaxValue_(1.0)
    indicator.setDisplayedWhenStopped_(False)
    indicator.setHidden_(True)
    indicator.setAccessibilityLabel_("Speech model download progress")
    return indicator


def _sync_profile_picker(control, profile_id: str, *, enabled: bool) -> None:
    index = _profile_segment_index(profile_id)
    if int(control.selectedSegment()) != index:
        control.setSelectedSegment_(index)
    control.setEnabled_(enabled)


def _sync_progress_bar(indicator, progress: float | None) -> None:
    if progress is None:
        indicator.setHidden_(True)
        indicator.setDoubleValue_(0.0)
        return
    indicator.setHidden_(False)
    indicator.setDoubleValue_(min(1.0, max(0.0, float(progress))))


def _button(frame, title: str, target, action: bytes):
    button = AppKit.NSButton.alloc().initWithFrame_(frame)
    button.setBezelStyle_(AppKit.NSBezelStyleRounded)
    button.setTarget_(target)
    button.setAction_(action)
    _set_button_state(button, title, enabled=True)
    return button


def _display_option(selector: str) -> bool:
    workspace = AppKit.NSWorkspace.sharedWorkspace()
    method = getattr(workspace, selector, None)
    if method is None:
        return False
    try:
        return bool(method())
    except Exception:
        return False


def _is_dark_appearance(view=None) -> bool:
    try:
        appearance = (
            view.effectiveAppearance()
            if view is not None
            else AppKit.NSAppearance.currentDrawingAppearance()
        )
        match = appearance.bestMatchFromAppearancesWithNames_(
            [AppKit.NSAppearanceNameAqua, AppKit.NSAppearanceNameDarkAqua]
        )
        return str(match) == str(AppKit.NSAppearanceNameDarkAqua)
    except Exception:
        return False


def _hud_palette(*, dark: bool, reduce_transparency: bool, increase_contrast: bool):
    """Return an adaptive, deliberately neutral HUD palette."""
    alpha = 1.0 if reduce_transparency else 0.96
    background = AppKit.NSColor.colorWithCalibratedWhite_alpha_(
        0.12 if dark else 0.96, alpha
    )
    title = AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.94 if dark else 0.12, 1.0)
    detail = (
        title
        if increase_contrast
        else AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.72 if dark else 0.34, 1.0)
    )
    border = AppKit.NSColor.colorWithCalibratedWhite_alpha_(
        0.92 if dark else 0.14, 0.76 if increase_contrast else 0.18
    )
    return {
        "background": background,
        "border": border,
        "border_width": 2.0 if increase_contrast else 1.0,
        "title": title,
        "detail": detail,
        "neutral_mark": detail,
    }


def _hud_frame_for_screen(
    screen: ScreenFrame, *, compact: bool = False, idle: bool = False
):
    """Fit the HUD fully inside a supplied visible display frame."""
    width = max(1.0, float(screen.width))
    height = max(1.0, float(screen.height))
    margin_x = min(float(HUD_SCREEN_MARGIN), width / 2)
    margin_y = min(float(HUD_SCREEN_MARGIN), height / 2)
    desired_width = HUD_COMPACT_WIDTH if compact else HUD_WIDTH
    desired_height = HUD_COMPACT_HEIGHT if compact else HUD_HEIGHT
    if idle:
        desired_width, desired_height = HUD_IDLE_WIDTH, HUD_IDLE_HEIGHT
    panel_width = min(float(desired_width), max(1.0, width - 2 * margin_x))
    panel_height = min(float(desired_height), max(1.0, height - 2 * margin_y))

    min_x = float(screen.x) + margin_x
    max_x = float(screen.x) + width - panel_width - margin_x
    centered_x = float(screen.x) + (width - panel_width) / 2
    x = min(max(centered_x, min_x), max_x) if max_x >= min_x else centered_x

    min_y = float(screen.y) + margin_y
    max_y = float(screen.y) + height - panel_height - margin_y
    preferred_y = float(screen.y) + (HUD_SCREEN_MARGIN if idle else HUD_BOTTOM_OFFSET)
    y = min(max(preferred_y, min_y), max_y) if max_y >= min_y else min_y
    return AppKit.NSMakeRect(x, y, panel_width, panel_height)


def _post_accessibility_announcement(view, text: str, *, high_priority: bool) -> None:
    try:
        AppKit.NSAccessibilityPostNotificationWithUserInfo(
            view,
            AppKit.NSAccessibilityAnnouncementRequestedNotification,
            {
                AppKit.NSAccessibilityAnnouncementKey: text,
                AppKit.NSAccessibilityPriorityKey: (
                    AppKit.NSAccessibilityPriorityHigh
                    if high_priority
                    else AppKit.NSAccessibilityPriorityMedium
                ),
            },
        )
    except Exception:
        # Assistive notifications should never block dictation.
        pass


class HUDView(AppKit.NSView):
    def initWithFrame_(self, frame):
        self = objc.super(HUDView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.snapshot = AppSnapshot()
        self.level = 0.0
        self.reduce_transparency = _display_option(
            "accessibilityDisplayShouldReduceTransparency"
        )
        self.increase_contrast = _display_option(
            "accessibilityDisplayShouldIncreaseContrast"
        )
        self.setAccessibilityElement_(True)
        self.setAccessibilityRole_(AppKit.NSAccessibilityGroupRole)
        return self

    def setSnapshot_(self, snapshot: AppSnapshot) -> None:
        self.snapshot = snapshot
        self.setAccessibilityLabel_(f"{snapshot.title}. {snapshot.detail}")
        self.setNeedsDisplay_(True)

    def drawRect_(self, rect) -> None:
        snapshot = self.snapshot
        palette = _hud_palette(
            dark=_is_dark_appearance(self),
            reduce_transparency=self.reduce_transparency,
            increase_contrast=self.increase_contrast,
        )
        palette["background"].setFill()
        compact = snapshot.state is not AppState.ERROR
        idle = snapshot.state in HUD_IDLE_STATES
        radius = 5 if idle else (18 if compact else 11)
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            self.bounds(), radius, radius
        )
        path.fill()
        palette["border"].setStroke()
        path.setLineWidth_(palette["border_width"])
        path.stroke()

        bounds = self.bounds()
        center_y = bounds.size.height / 2
        if idle:
            palette["neutral_mark"].setFill()
            AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                AppKit.NSMakeRect((bounds.size.width - 12) / 2, center_y - 1, 12, 2),
                1,
                1,
            ).fill()
            return
        self._draw_state_mark(snapshot, palette, center_y)

        text_x = 46
        text_width = max(80, bounds.size.width - text_x - 102)

        title_attrs = {
            AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(
                14, AppKit.NSFontWeightSemibold
            ),
            AppKit.NSForegroundColorAttributeName: palette["title"],
        }
        if compact:
            NSAttributedString.alloc().initWithString_attributes_(
                snapshot.title, title_attrs
            ).drawInRect_(
                AppKit.NSMakeRect(40, center_y - 10, bounds.size.width - 48, 20)
            )
            if snapshot.state is AppState.RECORDING:
                self._draw_meter(AppKit.NSColor.systemRedColor())
            return

        detail_attrs = {
            AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_(11.5),
            AppKit.NSForegroundColorAttributeName: palette["detail"],
        }
        NSAttributedString.alloc().initWithString_attributes_(
            snapshot.title, title_attrs
        ).drawInRect_(
            AppKit.NSMakeRect(text_x, bounds.size.height - 34, text_width, 20)
        )
        NSAttributedString.alloc().initWithString_attributes_(
            snapshot.detail, detail_attrs
        ).drawInRect_(AppKit.NSMakeRect(text_x, 12, text_width, 30))

    def viewDidChangeEffectiveAppearance(self) -> None:
        objc.super(HUDView, self).viewDidChangeEffectiveAppearance()
        self.setNeedsDisplay_(True)

    @objc.python_method
    def _draw_state_mark(self, snapshot, palette, center_y: float) -> None:
        center_x = 23
        if snapshot.state is AppState.RECORDING:
            color = AppKit.NSColor.systemRedColor()
            color.setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(center_x - 6, center_y - 6, 12, 12)
            ).fill()
            return

        if snapshot.state is AppState.ERROR:
            color = AppKit.NSColor.systemOrangeColor()
            color.setStroke()
            ring = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(center_x - 7, center_y - 7, 14, 14)
            )
            ring.setLineWidth_(2)
            ring.stroke()
            color.setFill()
            AppKit.NSBezierPath.fillRect_(
                AppKit.NSMakeRect(center_x - 1, center_y - 3, 2, 7)
            )
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(center_x - 1, center_y - 7, 2, 2)
            ).fill()
            return

        # A restrained insertion caret represents local processing and insertion.
        palette["neutral_mark"].setFill()
        AppKit.NSBezierPath.fillRect_(
            AppKit.NSMakeRect(center_x - 1, center_y - 9, 2, 18)
        )
        AppKit.NSBezierPath.fillRect_(
            AppKit.NSMakeRect(center_x - 4, center_y + 8, 8, 1.5)
        )
        AppKit.NSBezierPath.fillRect_(
            AppKit.NSMakeRect(center_x - 4, center_y - 9.5, 8, 1.5)
        )

    @objc.python_method
    def _draw_meter(self, color) -> None:
        color.setFill()
        base_x = self.bounds().size.width - 58
        center_y = self.bounds().size.height / 2
        for index in range(6):
            variation = 0.55 + 0.45 * math.sin(index * 1.7)
            height = 5 + min(1.0, self.level * 8) * 16 * variation
            rect = AppKit.NSMakeRect(
                base_x + index * 7,
                center_y - height / 2,
                4,
                height,
            )
            AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                rect, 2, 2
            ).fill()


class RecordingHUD(NSObject):
    def initWithCallbacks_(self, callbacks: dict[str, Callable[[], None]]):
        self = objc.super(RecordingHUD, self).init()
        if self is None:
            return None
        self._callbacks = callbacks
        self._panel = None
        self._view = None
        self._action_button = None
        self._timer = None
        self._latest_level = 0.0
        self._snapshot = AppSnapshot()
        self._last_announcement = None
        self._observing_display_options = False
        self._hud_idle = True
        return self

    @objc.python_method
    def _ensure_panel(self) -> None:
        if self._panel is not None:
            return
        frame = AppKit.NSMakeRect(0, 0, HUD_WIDTH, HUD_HEIGHT)
        self._panel = (
            AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                frame,
                AppKit.NSWindowStyleMaskBorderless
                | AppKit.NSWindowStyleMaskNonactivatingPanel,
                AppKit.NSBackingStoreBuffered,
                False,
            )
        )
        self._panel.setHidesOnDeactivate_(False)
        self._panel.setLevel_(AppKit.NSFloatingWindowLevel)
        self._panel.setOpaque_(False)
        self._panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        self._panel.setHasShadow_(True)
        self._panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        container = AppKit.NSView.alloc().initWithFrame_(frame)
        self._view = HUDView.alloc().initWithFrame_(frame)
        container.addSubview_(self._view)
        self._action_button = _button(
            AppKit.NSMakeRect(354, 25, 72, 30),
            "Dismiss",
            self,
            b"actionPressed:",
        )
        self._action_button.setHidden_(True)
        container.addSubview_(self._action_button)
        self._panel.setContentView_(container)
        self._observe_display_options()

    @objc.python_method
    def update(self, snapshot: AppSnapshot) -> None:
        self._ensure_panel()
        self._snapshot = snapshot
        self._view.setSnapshot_(snapshot)
        visible = snapshot.state in {
            AppState.SETUP_REQUIRED,
            AppState.IDLE,
            AppState.RECORDING,
            AppState.TRANSCRIBING,
            AppState.INSERTING,
            AppState.ERROR,
        }
        if not visible:
            self._hide()
            self._last_announcement = None
            return

        is_error = snapshot.state is AppState.ERROR
        self._action_button.setHidden_(not is_error)
        if is_error:
            title = "Setup" if snapshot.error_action == "setup" else "Dismiss"
            _set_button_state(
                self._action_button,
                title,
                enabled=True,
                help_text=(
                    "Open setup to resolve this problem."
                    if snapshot.error_action == "setup"
                    else "Dismiss this message."
                ),
            )
        self._panel.setIgnoresMouseEvents_(not is_error)
        self._position(snapshot)
        self._sync_display_options()
        self._panel.orderFrontRegardless()
        self._ensure_timer(snapshot.state is AppState.RECORDING)
        if snapshot.state in HUD_IDLE_STATES:
            self._last_announcement = None
        else:
            self._announce(snapshot)

    @objc.python_method
    def _position(self, snapshot: AppSnapshot) -> None:
        screen = snapshot.target_screen
        if screen is None:
            native_screen = AppKit.NSScreen.mainScreen()
            if native_screen is None:
                return
            native_frame = native_screen.visibleFrame()
            screen = ScreenFrame(
                x=float(native_frame.origin.x),
                y=float(native_frame.origin.y),
                width=float(native_frame.size.width),
                height=float(native_frame.size.height),
            )
        idle = snapshot.state in HUD_IDLE_STATES
        self._hud_idle = idle
        frame = _hud_frame_for_screen(
            screen, compact=snapshot.state is not AppState.ERROR, idle=idle
        )
        self._panel.setHasShadow_(not idle)
        self._panel.setFrame_display_(frame, True)
        self._layout_contents(frame.size.width, frame.size.height)

    @objc.python_method
    def _layout_contents(self, width: float, height: float) -> None:
        content = self._panel.contentView()
        content.setFrame_(AppKit.NSMakeRect(0, 0, width, height))
        self._view.setFrame_(AppKit.NSMakeRect(0, 0, width, height))
        button_width = min(76, max(58, width * 0.22))
        self._action_button.setFrame_(
            AppKit.NSMakeRect(
                max(8, width - button_width - 14),
                max(4, (height - 30) / 2),
                button_width,
                min(30, max(22, height - 8)),
            )
        )

    @objc.python_method
    def _observe_display_options(self) -> None:
        if self._observing_display_options:
            return
        center = AppKit.NSWorkspace.sharedWorkspace().notificationCenter()
        center.addObserver_selector_name_object_(
            self,
            b"displayOptionsChanged:",
            AppKit.NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification,
            None,
        )
        self._observing_display_options = True

    def displayOptionsChanged_(self, _notification) -> None:
        self._sync_display_options()

    @objc.python_method
    def _sync_display_options(self) -> None:
        if self._panel is None:
            return
        reduce_transparency = _display_option(
            "accessibilityDisplayShouldReduceTransparency"
        )
        increase_contrast = _display_option(
            "accessibilityDisplayShouldIncreaseContrast"
        )
        self._panel.setHasShadow_(not self._hud_idle and not reduce_transparency)
        if self._view is not None:
            self._view.reduce_transparency = reduce_transparency
            self._view.increase_contrast = increase_contrast
            self._view.setNeedsDisplay_(True)

    @objc.python_method
    def _announce(self, snapshot: AppSnapshot) -> None:
        announcement = f"{snapshot.title}. {snapshot.detail}".strip()
        if announcement == self._last_announcement:
            return
        self._last_announcement = announcement
        _post_accessibility_announcement(
            self._view,
            announcement,
            high_priority=snapshot.state in {AppState.RECORDING, AppState.ERROR},
        )

    @objc.python_method
    def update_audio(self, samples: np.ndarray) -> None:
        if samples is None or len(samples) == 0:
            return
        data = samples.astype(np.float32) / 32768.0
        self._latest_level = float(np.sqrt(np.mean(np.square(data))))

    @objc.python_method
    def _ensure_timer(self, needed: bool) -> None:
        if needed and self._timer is None:
            self._timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                1.0 / 24.0, self, b"timerFired:", None, True
            )
        elif not needed and self._timer is not None:
            self._timer.invalidate()
            self._timer = None

    def timerFired_(self, _timer) -> None:
        if self._view is not None:
            self._view.level = self._latest_level
            self._view.setNeedsDisplay_(True)

    @objc.python_method
    def _hide(self) -> None:
        self._ensure_timer(False)
        if self._panel is not None:
            self._panel.orderOut_(None)

    def actionPressed_(self, _sender) -> None:
        if self._snapshot.error_action == "setup":
            self._callbacks["setup"]()
        else:
            self._callbacks["dismiss"]()


class SetupWindow(NSObject):
    def initWithCoordinator_(self, coordinator):
        self = objc.super(SetupWindow, self).init()
        if self is None:
            return None
        self._coordinator = coordinator
        self._window = None
        self._message_title = None
        self._message_detail = None
        self._mic_status = None
        self._access_status = None
        self._model_status = None
        self._mic_button = None
        self._access_button = None
        self._model_button = None
        self._model_picker = None
        self._model_progress = None
        self._done_button = None
        self._snapshot = AppSnapshot()
        self._syncing_picker = False
        return self

    @objc.python_method
    def _ensure_window(self) -> None:
        if self._window is not None:
            return
        rect = AppKit.NSMakeRect(0, 0, 540, 468)
        self._window = (
            AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                rect,
                AppKit.NSWindowStyleMaskTitled
                | AppKit.NSWindowStyleMaskClosable
                | AppKit.NSWindowStyleMaskMiniaturizable,
                AppKit.NSBackingStoreBuffered,
                False,
            )
        )
        self._window.setTitle_("FreeVoiceTranscribe Setup")
        self._window.setReleasedWhenClosed_(False)
        self._window.center()
        content = self._window.contentView()

        title = _label(
            AppKit.NSMakeRect(28, 414, 484, 28),
            "Speak anywhere. Your audio stays on this Mac.",
            size=19,
            bold=True,
        )
        subtitle = _label(
            AppKit.NSMakeRect(28, 372, 484, 36),
            "Complete these three checks once. Recordings are deleted after local transcription.",
            size=12,
        )
        subtitle.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        content.addSubview_(title)
        content.addSubview_(subtitle)

        self._message_title = _label(
            AppKit.NSMakeRect(28, 330, 484, 22), "Checking local setup", bold=True
        )
        self._message_detail = _label(
            AppKit.NSMakeRect(28, 296, 484, 34),
            "The app will show the next required step here.",
            size=12,
        )
        self._message_detail.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        separator = AppKit.NSBox.alloc().initWithFrame_(
            AppKit.NSMakeRect(28, 290, 484, 1)
        )
        separator.setBoxType_(AppKit.NSBoxSeparator)
        content.addSubview_(self._message_title)
        content.addSubview_(self._message_detail)
        content.addSubview_(separator)

        picker_label = _label(
            AppKit.NSMakeRect(28, 252, 210, 22), "Speech model", bold=True
        )
        self._model_picker = _segmented_profile_picker(
            AppKit.NSMakeRect(248, 250, 168, 26),
            self,
            b"modelProfileChanged:",
        )
        self._mic_status, self._mic_button = self._add_row(
            content, 188, "Microphone", b"microphonePressed:"
        )
        self._access_status, self._access_button = self._add_row(
            content, 126, "Type in other apps", b"accessibilityPressed:"
        )
        self._model_status, self._model_button = self._add_row(
            content, 64, "Private speech model", b"modelPressed:"
        )
        self._model_progress = _progress_bar(AppKit.NSMakeRect(28, 50, 332, 12))
        content.addSubview_(picker_label)
        content.addSubview_(self._model_picker)
        content.addSubview_(self._model_progress)
        self._done_button = _button(
            AppKit.NSMakeRect(376, 16, 136, 32),
            "Start Dictating",
            self,
            b"donePressed:",
        )
        self._done_button.setKeyEquivalent_("\r")
        self._window.setDefaultButtonCell_(self._done_button.cell())
        content.addSubview_(self._done_button)

    @objc.python_method
    def _add_row(self, content, y: float, name: str, action: bytes):
        name_label = _label(AppKit.NSMakeRect(28, y + 23, 210, 22), name, bold=True)
        status = _label(AppKit.NSMakeRect(28, y, 300, 22), "Checking…", size=12)
        button = _button(AppKit.NSMakeRect(376, y + 4, 136, 32), "Allow", self, action)
        content.addSubview_(name_label)
        content.addSubview_(status)
        content.addSubview_(button)
        return status, button

    @objc.python_method
    def show(self) -> None:
        self._ensure_window()
        AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)

    @objc.python_method
    def update(self, snapshot: AppSnapshot) -> None:
        self._ensure_window()
        self._snapshot = snapshot
        readiness = snapshot.readiness
        _set_label_text(
            self._message_title,
            snapshot.title,
            accessibility_label=f"Current status: {snapshot.title}",
        )
        _set_label_text(
            self._message_detail,
            snapshot.detail,
            accessibility_label=f"Current status detail: {snapshot.detail}",
        )
        self._set_permission_row(
            self._mic_status,
            self._mic_button,
            readiness.microphone,
            name="Microphone",
            unknown_action="Allow",
        )
        self._set_permission_row(
            self._access_status,
            self._access_button,
            readiness.accessibility,
            name="Type in other apps",
            unknown_action="Open Settings",
        )

        profile = profile_for(readiness.model_profile)
        if readiness.model_ready:
            model_status = f"Ready — {profile.label} runs locally"
            _set_label_text(
                self._model_status,
                model_status,
                accessibility_label=f"Private speech model status: {model_status}",
            )
            _set_button_state(
                self._model_button,
                "Ready",
                enabled=False,
                help_text=model_status,
            )
        elif readiness.model_busy:
            model_status = "Preparing… keep the app open"
            if readiness.model_download_progress is not None:
                model_status = (
                    f"Downloading {profile.label}… "
                    f"{int(readiness.model_download_progress * 100)}%"
                )
            _set_label_text(
                self._model_status,
                model_status,
                accessibility_label=f"Private speech model status: {model_status}",
            )
            _set_button_state(
                self._model_button,
                "Preparing…",
                enabled=False,
                help_text=model_status,
            )
        else:
            model_status = (
                f"{profile.label} downloaded but not loaded"
                if readiness.model_present
                else f"{profile.label} needs a one-time download"
            )
            _set_label_text(
                self._model_status,
                model_status,
                accessibility_label=f"Private speech model status: {model_status}",
            )
            _set_button_state(
                self._model_button,
                "Load Model" if readiness.model_present else "Download Model",
                enabled=True,
                help_text=model_status,
            )
        self._syncing_picker = True
        _sync_profile_picker(
            self._model_picker,
            readiness.model_profile,
            enabled=not readiness.model_busy,
        )
        self._syncing_picker = False
        _sync_progress_bar(self._model_progress, readiness.model_download_progress)

        can_start = readiness.ready and snapshot.state is AppState.IDLE
        _set_button_state(
            self._done_button,
            "Start Dictating",
            enabled=can_start,
            help_text=(
                "Close setup and begin using hold-to-talk dictation."
                if can_start
                else snapshot.detail
            ),
        )

    @objc.python_method
    def _set_permission_row(
        self,
        status_label,
        button,
        state: PermissionState,
        *,
        name: str,
        unknown_action: str,
    ) -> None:
        if state is PermissionState.GRANTED:
            status = "Allowed"
            action = "Allowed"
            enabled = False
        elif state is PermissionState.RESTRICTED:
            status = "Restricted by this Mac"
            action = "Open Settings"
            enabled = True
        elif state is PermissionState.DENIED:
            status = "Not allowed"
            action = "Open Settings"
            enabled = True
        else:
            status = "Permission required"
            action = unknown_action
            enabled = True
        _set_label_text(
            status_label,
            status,
            accessibility_label=f"{name} status: {status}",
        )
        _set_button_state(
            button,
            action,
            enabled=enabled,
            help_text=f"{name}: {status}",
        )

    def microphonePressed_(self, _sender) -> None:
        if self._snapshot.readiness.microphone is PermissionState.UNKNOWN:
            self._coordinator.request_microphone()
        else:
            self._coordinator.open_microphone_settings()

    def accessibilityPressed_(self, _sender) -> None:
        self._coordinator.open_accessibility_settings()

    def modelPressed_(self, _sender) -> None:
        self._coordinator.download_model()

    def modelProfileChanged_(self, sender) -> None:
        if self._syncing_picker:
            return
        index = int(sender.selectedSegment())
        if 0 <= index < len(PROFILE_ORDER):
            self._coordinator.select_model_profile(PROFILE_ORDER[index])

    def donePressed_(self, _sender) -> None:
        self._window.orderOut_(None)


class SettingsWindow(NSObject):
    """Preferences for the hotkey, speech model, and optional writing model."""

    def initWithCoordinator_(self, coordinator):
        self = objc.super(SettingsWindow, self).init()
        if self is None:
            return None
        self._coordinator = coordinator
        self._window = None
        self._hotkey_popup = None
        self._summary = None
        self._status = None
        self._picker = None
        self._progress = None
        self._download_button = None
        self._writing_status = None
        self._writing_button = None
        self._tone_scroll = None
        self._tone_list = None
        self._bundle_field = None
        self._tone_field = None
        self._tone_fields: dict[object, str] = {}
        self._remove_buttons: dict[object, str] = {}
        self._rendered_tones: dict[str, str] | None = None
        self._snapshot = AppSnapshot()
        self._syncing_picker = False
        return self

    @objc.python_method
    def _ensure_window(self) -> None:
        if self._window is not None:
            return
        rect = AppKit.NSMakeRect(0, 0, 540, 780)
        self._window = (
            AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                rect,
                AppKit.NSWindowStyleMaskTitled
                | AppKit.NSWindowStyleMaskClosable
                | AppKit.NSWindowStyleMaskMiniaturizable,
                AppKit.NSBackingStoreBuffered,
                False,
            )
        )
        self._window.setTitle_("FreeVoiceTranscribe Settings")
        self._window.setReleasedWhenClosed_(False)
        self._window.center()
        content = self._window.contentView()

        hotkey_title = _label(
            AppKit.NSMakeRect(28, 736, 484, 28),
            "Dictation shortcut",
            size=19,
            bold=True,
        )
        hotkey_subtitle = _label(
            AppKit.NSMakeRect(28, 688, 484, 44),
            "Hold the hotkey to record, then release to insert. Double-tap to lock recording, then tap again to finish.",
            size=12,
        )
        hotkey_subtitle.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        hotkey_name = _label(
            AppKit.NSMakeRect(28, 652, 210, 22),
            "Push-to-talk hotkey",
            bold=True,
        )
        popup = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(
            AppKit.NSMakeRect(28, 616, 220, 26),
            False,
        )
        for key_id in RECORD_KEY_IDS:
            popup.addItemWithTitle_(RECORD_KEY_MENU_LABELS[key_id])
            popup.lastItem().setRepresentedObject_(key_id)
        popup.setTarget_(self)
        popup.setAction_(b"hotkeyChanged:")
        popup.setAccessibilityLabel_("Push-to-talk hotkey")
        popup.setAccessibilityHelp_(
            "Choose the key that starts and stops hold-to-talk recording."
        )
        self._hotkey_popup = popup
        hotkey_hint = _label(
            AppKit.NSMakeRect(28, 576, 484, 36),
            "Esc cancels. While you hold the hotkey, Space also locks recording.",
            size=12,
        )
        hotkey_hint.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)

        model_title = _label(
            AppKit.NSMakeRect(28, 536, 484, 22),
            "Speech model",
            size=17,
            bold=True,
        )
        intro = _label(
            AppKit.NSMakeRect(28, 496, 484, 36),
            "Choose a local model. Fast is smaller and quicker. Accurate is the default and more precise. Both stay on this Mac.",
            size=12,
        )
        intro.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self._picker = _segmented_profile_picker(
            AppKit.NSMakeRect(28, 460, 220, 28),
            self,
            b"modelProfileChanged:",
        )
        self._summary = _label(
            AppKit.NSMakeRect(28, 416, 484, 36),
            profile_for("accurate").detail,
            size=12,
        )
        self._summary.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self._status = _label(
            AppKit.NSMakeRect(28, 388, 484, 22),
            "Checking…",
            size=12,
        )
        self._progress = _progress_bar(AppKit.NSMakeRect(28, 362, 280, 12))
        self._download_button = _button(
            AppKit.NSMakeRect(376, 324, 140, 32),
            "Download Model",
            self,
            b"downloadPressed:",
        )
        writing_title = _label(
            AppKit.NSMakeRect(28, 284, 484, 22),
            "Writing model",
            size=17,
            bold=True,
        )
        writing_intro = _label(
            AppKit.NSMakeRect(28, 248, 484, 32),
            "Optional. Write and Command can clean up dictation with a small local model (~1 GB). File transcription stays raw.",
            size=12,
        )
        writing_intro.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self._writing_status = _label(
            AppKit.NSMakeRect(28, 220, 484, 22),
            "Checking…",
            size=12,
        )
        self._writing_button = _button(
            AppKit.NSMakeRect(376, 184, 140, 32),
            "Download Model",
            self,
            b"writingModelPressed:",
        )
        tones_title = _label(
            AppKit.NSMakeRect(28, 152, 484, 22),
            "Per-app tone",
            size=15,
            bold=True,
        )
        self._bundle_field = AppKit.NSTextField.alloc().initWithFrame_(
            AppKit.NSMakeRect(28, 120, 160, 24)
        )
        self._bundle_field.setPlaceholderString_("Bundle ID")
        self._tone_field = AppKit.NSTextField.alloc().initWithFrame_(
            AppKit.NSMakeRect(196, 120, 200, 24)
        )
        self._tone_field.setPlaceholderString_("Tone prompt")
        add_button = _button(
            AppKit.NSMakeRect(404, 116, 108, 28),
            "Add",
            self,
            b"addTonePressed:",
        )
        self._tone_scroll = AppKit.NSScrollView.alloc().initWithFrame_(
            AppKit.NSMakeRect(28, 12, 484, 100)
        )
        self._tone_scroll.setHasVerticalScroller_(True)
        self._tone_scroll.setBorderType_(AppKit.NSBezelBorder)
        self._tone_list = AppKit.NSView.alloc().initWithFrame_(
            AppKit.NSMakeRect(0, 0, 484, 100)
        )
        self._tone_scroll.setDocumentView_(self._tone_list)
        for view in (
            hotkey_title,
            hotkey_subtitle,
            hotkey_name,
            popup,
            hotkey_hint,
            model_title,
            intro,
            self._picker,
            self._summary,
            self._status,
            self._progress,
            self._download_button,
            writing_title,
            writing_intro,
            self._writing_status,
            self._writing_button,
            tones_title,
            self._bundle_field,
            self._tone_field,
            add_button,
            self._tone_scroll,
        ):
            content.addSubview_(view)
        self._sync_popup()
        self._rebuild_tone_rows()

    @objc.python_method
    def _sync_popup(self) -> None:
        if self._hotkey_popup is None:
            return
        current = normalize_record_key(getattr(self._coordinator, "record_key", "fn"))
        try:
            index = RECORD_KEY_IDS.index(current)
        except ValueError:
            index = 0
        self._hotkey_popup.selectItemAtIndex_(index)

    @objc.python_method
    def show(self) -> None:
        self._ensure_window()
        self._sync_popup()
        AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)

    @objc.python_method
    def update(self, snapshot: AppSnapshot) -> None:
        self._ensure_window()
        self._snapshot = snapshot
        self._sync_popup()
        readiness = snapshot.readiness
        profile = profile_for(readiness.model_profile)
        _set_label_text(
            self._summary,
            f"{profile.summary} {profile.detail}",
            accessibility_label=f"{profile.label} model: {profile.detail}",
        )
        if readiness.model_ready:
            status = f"{profile.label} is ready and runs locally."
            button_title = "Ready"
            button_enabled = False
        elif readiness.model_busy:
            if readiness.model_download_progress is not None:
                status = (
                    f"Downloading {profile.label}… "
                    f"{int(readiness.model_download_progress * 100)}%"
                )
            else:
                status = f"Preparing {profile.label}… keep the app open."
            button_title = "Preparing…"
            button_enabled = False
        elif readiness.model_present:
            status = f"{profile.label} is downloaded but not loaded yet."
            button_title = "Load Model"
            button_enabled = True
        else:
            status = f"{profile.label} is not on this Mac yet."
            button_title = f"Download {profile.label}"
            button_enabled = True
        _set_label_text(
            self._status,
            status,
            accessibility_label=f"Speech model status: {status}",
        )
        _set_button_state(
            self._download_button,
            button_title,
            enabled=button_enabled,
            help_text=status,
        )
        self._syncing_picker = True
        _sync_profile_picker(
            self._picker,
            readiness.model_profile,
            enabled=not readiness.model_busy,
        )
        self._syncing_picker = False
        _sync_progress_bar(self._progress, readiness.model_download_progress)
        self._update_writing_button(snapshot)
        self._rebuild_tone_rows()

    @objc.python_method
    def _update_writing_button(self, snapshot: AppSnapshot) -> None:
        if snapshot.writing_model_ready:
            status = "Ready — runs locally"
            title = "Ready"
            enabled = False
        elif snapshot.writing_model_busy:
            status = "Preparing… keep the app open"
            title = "Cancel"
            enabled = True
        elif snapshot.writing_model_present:
            status = "Downloaded but not loaded"
            title = "Load Model"
            enabled = True
        else:
            status = "One-time download, about 1 GB"
            title = "Download Model"
            enabled = True
        _set_label_text(
            self._writing_status,
            status,
            accessibility_label=f"Local writing model status: {status}",
        )
        _set_button_state(
            self._writing_button, title, enabled=enabled, help_text=status
        )

    @objc.python_method
    def _rebuild_tone_rows(self) -> None:
        if self._tone_list is None:
            return
        tones = {}
        reader = getattr(self._coordinator, "app_tones", None)
        if reader is not None:
            try:
                tones = dict(reader())
            except Exception:
                tones = {}
        if tones == self._rendered_tones:
            return
        self._rendered_tones = dict(tones)
        for child in list(self._tone_list.subviews() or []):
            child.removeFromSuperview()
        self._tone_fields = {}
        self._remove_buttons = {}
        row_height = 28
        height = max(100, row_height * max(1, len(tones)))
        self._tone_list.setFrame_(AppKit.NSMakeRect(0, 0, 464, height))
        for index, (bundle_id, prompt) in enumerate(sorted(tones.items())):
            y = height - ((index + 1) * row_height) + 2
            name = KNOWN_APP_NAMES.get(bundle_id, bundle_id)
            field = AppKit.NSTextField.alloc().initWithFrame_(
                AppKit.NSMakeRect(8, y, 350, 22)
            )
            field.setStringValue_(str(prompt))
            field.setTarget_(self)
            field.setAction_(b"toneEdited:")
            field.setAccessibilityLabel_(name if name == bundle_id else f"{name} tone")
            self._tone_fields[field] = bundle_id
            remove = _button(
                AppKit.NSMakeRect(364, y - 2, 88, 26),
                "Remove",
                self,
                b"removeTonePressed:",
            )
            self._remove_buttons[remove] = bundle_id
            self._tone_list.addSubview_(field)
            self._tone_list.addSubview_(remove)

    def hotkeyChanged_(self, sender) -> None:
        item = sender.selectedItem()
        if item is None:
            return
        key_id = normalize_record_key(item.representedObject())
        setter = getattr(self._coordinator, "set_record_key", None)
        if callable(setter):
            setter(key_id)

    def modelProfileChanged_(self, sender) -> None:
        if self._syncing_picker:
            return
        index = int(sender.selectedSegment())
        if 0 <= index < len(PROFILE_ORDER):
            self._coordinator.select_model_profile(PROFILE_ORDER[index])

    def downloadPressed_(self, _sender) -> None:
        self._coordinator.download_model()

    def writingModelPressed_(self, _sender) -> None:
        if self._snapshot.writing_model_busy:
            cancel = getattr(self._coordinator, "cancel_writing_model", None)
            if cancel is not None:
                cancel()
            return
        downloader = getattr(self._coordinator, "download_writing_model", None)
        if downloader is not None:
            downloader()

    def addTonePressed_(self, _sender) -> None:
        bundle_id = str(self._bundle_field.stringValue() or "").strip()
        prompt = str(self._tone_field.stringValue() or "").strip()
        if not bundle_id or not prompt:
            return
        tones = dict(self._coordinator.app_tones())
        tones[bundle_id] = prompt
        self._coordinator.set_app_tones(tones)
        self._bundle_field.setStringValue_("")
        self._tone_field.setStringValue_("")
        self._rebuild_tone_rows()

    def toneEdited_(self, sender) -> None:
        bundle_id = self._tone_fields.get(sender)
        if not bundle_id:
            return
        tones = dict(self._coordinator.app_tones())
        tones[bundle_id] = str(sender.stringValue() or "")
        self._coordinator.set_app_tones(tones)

    def removeTonePressed_(self, sender) -> None:
        bundle_id = self._remove_buttons.get(sender)
        if not bundle_id:
            return
        tones = dict(self._coordinator.app_tones())
        tones.pop(bundle_id, None)
        self._coordinator.set_app_tones(tones)
        self._rebuild_tone_rows()


class FileDropView(AppKit.NSView):
    def initWithCallback_(self, callback: Callable[[Path], None]):
        self = objc.super(FileDropView, self).initWithFrame_(
            AppKit.NSMakeRect(0, 0, 504, 88)
        )
        if self is None:
            return None
        self._callback = callback
        self.highlighted = False
        self.enabled = True
        self.registerForDraggedTypes_(
            [AppKit.NSPasteboardTypeFileURL, AppKit.NSFilenamesPboardType]
        )
        self.setAccessibilityElement_(True)
        self.setAccessibilityRole_(AppKit.NSAccessibilityGroupRole)
        self.setAccessibilityLabel_(
            "Drop a wav, mp3, m4a, or similar audio file to transcribe it on this Mac"
        )
        return self

    def draggingEntered_(self, sender):
        if not self.enabled or self._supported_path(sender) is None:
            return AppKit.NSDragOperationNone
        self.highlighted = True
        self.setNeedsDisplay_(True)
        return AppKit.NSDragOperationCopy

    def draggingExited_(self, _sender) -> None:
        self.highlighted = False
        self.setNeedsDisplay_(True)

    def prepareForDragOperation_(self, sender) -> bool:
        return self.enabled and self._supported_path(sender) is not None

    def performDragOperation_(self, sender) -> bool:
        self.highlighted = False
        self.setNeedsDisplay_(True)
        path = self._supported_path(sender)
        if path is None:
            return False
        self._callback(path)
        return True

    def drawRect_(self, _rect) -> None:
        dark = _is_dark_appearance(self)
        fill = AppKit.NSColor.colorWithCalibratedWhite_alpha_(
            0.18 if dark else 0.94, 1.0 if self.highlighted else 0.92
        )
        stroke = AppKit.NSColor.colorWithCalibratedWhite_alpha_(
            0.82 if self.highlighted else 0.55 if dark else 0.42,
            1.0,
        )
        fill.setFill()
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            AppKit.NSInsetRect(self.bounds(), 1, 1), 10, 10
        )
        path.fill()
        stroke.setStroke()
        path.setLineWidth_(2.0 if self.highlighted else 1.5)
        try:
            path.setLineDash_count_phase_([6.0, 4.0], 2, 0)
        except Exception:
            pass
        path.stroke()
        label = (
            "Drop a wav, mp3, or m4a file here"
            if self.enabled
            else "File transcription is busy"
        )
        color = AppKit.NSColor.colorWithCalibratedWhite_alpha_(
            0.86 if dark else 0.28, 1.0
        )
        attrs = {
            AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(
                13, AppKit.NSFontWeightMedium
            ),
            AppKit.NSForegroundColorAttributeName: color,
        }
        text = NSAttributedString.alloc().initWithString_attributes_(label, attrs)
        size = text.size()
        bounds = self.bounds()
        text.drawAtPoint_(
            AppKit.NSMakePoint(
                (bounds.size.width - size.width) / 2,
                (bounds.size.height - size.height) / 2,
            )
        )

    @objc.python_method
    def _supported_path(self, sender):
        for path in _paths_from_dragging(sender):
            if is_supported_audio_path(path):
                return path
        return None


def _paths_from_dragging(sender) -> list[Path]:
    pasteboard = sender.draggingPasteboard()
    paths: list[Path] = []
    try:
        urls = pasteboard.readObjectsForClasses_options_([AppKit.NSURL], None) or []
        for url in urls:
            if url.isFileURL():
                paths.append(Path(url.path()))
    except Exception:
        pass
    if paths:
        return paths
    try:
        names = pasteboard.propertyListForType_(AppKit.NSFilenamesPboardType) or []
        return [Path(name) for name in names]
    except Exception:
        return []


class FileTranscribeWindow(NSObject):
    def initWithCoordinator_(self, coordinator):
        self = objc.super(FileTranscribeWindow, self).init()
        if self is None:
            return None
        self._coordinator = coordinator
        self._window = None
        self._drop = None
        self._choose_button = None
        self._status = None
        self._progress = None
        self._result_view = None
        self._copy_button = None
        self._save_button = None
        self._close_button = None
        self._source_path: Path | None = None
        self._result_text = ""
        self._status_sticky = False
        self._snapshot = AppSnapshot()
        return self

    @objc.python_method
    def _ensure_window(self) -> None:
        if self._window is not None:
            return
        rect = AppKit.NSMakeRect(0, 0, 560, 520)
        self._window = (
            AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                rect,
                AppKit.NSWindowStyleMaskTitled
                | AppKit.NSWindowStyleMaskClosable
                | AppKit.NSWindowStyleMaskMiniaturizable,
                AppKit.NSBackingStoreBuffered,
                False,
            )
        )
        self._window.setTitle_("Transcribe Audio File")
        self._window.setReleasedWhenClosed_(False)
        self._window.center()
        content = self._window.contentView()

        title = _label(
            AppKit.NSMakeRect(28, 476, 504, 26),
            "Transcribe an audio file on this Mac",
            size=17,
            bold=True,
        )
        subtitle = _label(
            AppKit.NSMakeRect(28, 436, 504, 36),
            "Choose or drop a wav, mp3, m4a, or similar file. There is no five-minute limit. Long files are split into chunks.",
            size=12,
        )
        subtitle.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        content.addSubview_(title)
        content.addSubview_(subtitle)

        self._drop = FileDropView.alloc().initWithCallback_(self._start_path)
        self._drop.setFrame_(AppKit.NSMakeRect(28, 336, 504, 88))
        content.addSubview_(self._drop)

        self._choose_button = _button(
            AppKit.NSMakeRect(200, 296, 160, 32),
            "Choose File…",
            self,
            b"choosePressed:",
        )
        content.addSubview_(self._choose_button)

        self._status = _label(
            AppKit.NSMakeRect(28, 260, 504, 32),
            "Ready for a wav, mp3, m4a, or similar file.",
            size=12,
        )
        self._status.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        content.addSubview_(self._status)

        self._progress = AppKit.NSProgressIndicator.alloc().initWithFrame_(
            AppKit.NSMakeRect(28, 236, 504, 14)
        )
        self._progress.setStyle_(AppKit.NSProgressIndicatorStyleBar)
        self._progress.setIndeterminate_(False)
        self._progress.setMinValue_(0.0)
        self._progress.setMaxValue_(1.0)
        self._progress.setDoubleValue_(0.0)
        self._progress.setHidden_(True)
        content.addSubview_(self._progress)

        result_label = _label(
            AppKit.NSMakeRect(28, 208, 504, 20), "Transcript", bold=True
        )
        content.addSubview_(result_label)

        scroll = AppKit.NSScrollView.alloc().initWithFrame_(
            AppKit.NSMakeRect(28, 56, 504, 148)
        )
        scroll.setHasVerticalScroller_(True)
        scroll.setBorderType_(AppKit.NSBezelBorder)
        self._result_view = AppKit.NSTextView.alloc().initWithFrame_(
            scroll.contentView().bounds()
        )
        self._result_view.setEditable_(False)
        self._result_view.setRichText_(False)
        self._result_view.setFont_(AppKit.NSFont.systemFontOfSize_(13))
        self._result_view.setString_("")
        self._result_view.setAccessibilityLabel_("Transcript of the chosen audio file")
        scroll.setDocumentView_(self._result_view)
        content.addSubview_(scroll)

        self._copy_button = _button(
            AppKit.NSMakeRect(28, 16, 88, 32), "Copy", self, b"copyPressed:"
        )
        self._save_button = _button(
            AppKit.NSMakeRect(124, 16, 128, 32),
            "Save as Text…",
            self,
            b"savePressed:",
        )
        self._close_button = _button(
            AppKit.NSMakeRect(404, 16, 128, 32), "Close", self, b"closePressed:"
        )
        content.addSubview_(self._copy_button)
        content.addSubview_(self._save_button)
        content.addSubview_(self._close_button)

    @objc.python_method
    def show(self) -> None:
        self._ensure_window()
        AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)

    @objc.python_method
    def update(self, snapshot: AppSnapshot) -> None:
        self._ensure_window()
        previous = self._snapshot
        self._snapshot = snapshot
        working = snapshot.state is AppState.FILE_TRANSCRIBING
        model_ready = snapshot.readiness.model_ready
        can_choose = model_ready and not working
        self._drop.enabled = can_choose
        self._drop.setNeedsDisplay_(True)
        _set_button_state(
            self._choose_button,
            "Choose File…",
            enabled=can_choose,
            help_text=(
                "Choose an audio file to transcribe locally."
                if can_choose
                else snapshot.detail
            ),
        )

        status: str | None = None
        if working:
            self._status_sticky = False
            if snapshot.file_total > 0:
                status = snapshot.detail
                self._progress.setHidden_(False)
                self._progress.setIndeterminate_(False)
                self._progress.setMaxValue_(float(snapshot.file_total))
                self._progress.setDoubleValue_(float(snapshot.file_current))
                self._progress.stopAnimation_(None)
            else:
                status = snapshot.detail or "Reading the audio file locally."
                self._progress.setHidden_(False)
                self._progress.setIndeterminate_(True)
                self._progress.startAnimation_(None)
            _set_button_state(
                self._close_button,
                "Cancel",
                enabled=True,
                help_text="Stop transcribing this file.",
            )
        else:
            self._progress.stopAnimation_(None)
            self._progress.setHidden_(True)
            self._progress.setDoubleValue_(0.0)
            result = str(getattr(self._coordinator, "file_result", "") or "")
            if result:
                if (
                    result != self._result_text
                    or previous.state is AppState.FILE_TRANSCRIBING
                ):
                    self._result_text = result
                    self._result_view.setString_(result)
                    self._status_sticky = False
                    status = "Done. Copy the transcript or save it as a text file."
                elif not self._status_sticky:
                    status = "Done. Copy the transcript or save it as a text file."
            elif previous.state is AppState.FILE_TRANSCRIBING:
                self._result_text = ""
                self._result_view.setString_("")
                self._status_sticky = True
                status = f"{snapshot.title}. {snapshot.detail}".strip()
            elif not self._status_sticky:
                if not model_ready:
                    status = "Download the local speech model in Setup first."
                else:
                    status = "Ready for a wav, mp3, m4a, or similar file."
            _set_button_state(
                self._close_button,
                "Close",
                enabled=True,
                help_text="Close this window.",
            )

        if status is not None:
            _set_label_text(self._status, status, accessibility_label=status)
        has_result = bool(self._result_text)
        _set_button_state(
            self._copy_button,
            "Copy",
            enabled=has_result,
            help_text="Copy the transcript to the clipboard.",
        )
        _set_button_state(
            self._save_button,
            "Save as Text…",
            enabled=has_result,
            help_text="Save the transcript as a .txt file.",
        )

    @objc.python_method
    def _start_path(self, path: Path) -> None:
        if not is_supported_audio_path(path):
            self._status_sticky = True
            _set_label_text(
                self._status,
                "Choose a wav, mp3, m4a, or similar audio file.",
            )
            return
        self._source_path = path
        self._result_text = ""
        self._status_sticky = False
        self._result_view.setString_("")
        self._coordinator.transcribe_audio_file(path)

    def choosePressed_(self, _sender) -> None:
        panel = AppKit.NSOpenPanel.openPanel()
        panel.setCanChooseFiles_(True)
        panel.setCanChooseDirectories_(False)
        panel.setAllowsMultipleSelection_(False)
        panel.setTitle_("Transcribe Audio File")
        panel.setPrompt_("Transcribe")
        panel.setMessage_("Choose an audio file to transcribe on this Mac.")
        panel.setAllowedFileTypes_(
            sorted({suffix.lstrip(".") for suffix in AUDIO_FILE_SUFFIXES})
        )
        if panel.runModal() != AppKit.NSModalResponseOK:
            return
        url = panel.URL()
        if url is None:
            return
        self._start_path(Path(url.path()))

    def copyPressed_(self, _sender) -> None:
        if not self._result_text:
            return
        copy_transcript = getattr(self._coordinator, "copy_transcript", None)
        if callable(copy_transcript):
            copy_transcript(self._result_text)
            return
        self._coordinator.copy_last_transcript()

    def savePressed_(self, _sender) -> None:
        if not self._result_text:
            return
        panel = AppKit.NSSavePanel.savePanel()
        panel.setAllowedFileTypes_(["txt"])
        panel.setTitle_("Save Transcript")
        panel.setNameFieldStringValue_(
            suggested_transcript_name(self._source_path or Path("transcript.txt"))
        )
        if panel.runModal() != AppKit.NSModalResponseOK:
            return
        url = panel.URL()
        if url is None:
            return
        try:
            write_transcript_text(Path(url.path()), self._result_text)
            self._status_sticky = True
            _set_label_text(self._status, "Saved as a text file.")
        except OSError:
            self._status_sticky = True
            _set_label_text(self._status, "The transcript could not be saved.")

    def closePressed_(self, _sender) -> None:
        if self._snapshot.state is AppState.FILE_TRANSCRIBING:
            self._coordinator.cancel_file_transcription()
            return
        self._window.orderOut_(None)


class StatusBarApp(rumps.App):
    def __init__(self, coordinator):
        super().__init__(
            "FreeVoiceTranscribe",
            title="FVT",
            quit_button=None,
        )
        self._coordinator = coordinator
        self._snapshot = AppSnapshot()
        self._status_item = rumps.MenuItem("Starting", callback=None)
        self._status_item.set_callback(None)
        self._instruction_item = rumps.MenuItem(
            "Hold fn and speak. Release to insert.", callback=None
        )
        self._mode_dictate = rumps.MenuItem("Dictate", callback=self._set_mode_dictate)
        self._mode_write = rumps.MenuItem("Write", callback=self._set_mode_write)
        self._mode_command = rumps.MenuItem("Command", callback=self._set_mode_command)
        # rumps treats the second MenuItem argument as the click callback.
        # A submenu has to be added after the item exists.
        self._mode_item = rumps.MenuItem("Mode")
        self._mode_item.update(
            [self._mode_dictate, self._mode_write, self._mode_command]
        )
        self._copy_item = rumps.MenuItem(
            "Copy Last Transcript", callback=self._copy_last
        )
        self._insert_item = rumps.MenuItem(
            "Insert Last Transcript", callback=self._insert_last
        )
        self._file_item = rumps.MenuItem(
            "Transcribe audio file…", callback=self._open_file_transcribe
        )
        self._setup_item = rumps.MenuItem("Open Setup…", callback=self._open_setup)
        self._settings_item = rumps.MenuItem("Settings…", callback=self._open_settings)
        self._feedback_item = rumps.MenuItem(
            "Send Feedback", callback=self.open_feedback
        )
        self._dismiss_item = rumps.MenuItem(
            "Dismiss Error", callback=self._dismiss_error
        )
        self._quit_item = rumps.MenuItem("Quit", callback=self._quit)
        self.menu = [
            self._status_item,
            self._instruction_item,
            self._mode_item,
            None,
            self._copy_item,
            self._insert_item,
            self._file_item,
            None,
            self._setup_item,
            self._settings_item,
            self._feedback_item,
            self._dismiss_item,
            None,
            self._quit_item,
        ]
        callbacks = {"setup": self.show_setup, "dismiss": coordinator.dismiss_error}
        self.hud = RecordingHUD.alloc().initWithCallbacks_(callbacks)
        self.setup_window = SetupWindow.alloc().initWithCoordinator_(coordinator)
        self.settings_window = SettingsWindow.alloc().initWithCoordinator_(coordinator)
        self.file_window = FileTranscribeWindow.alloc().initWithCoordinator_(
            coordinator
        )
        self._did_auto_show_setup = False
        self._refresh_timer = rumps.Timer(self._refresh_setup, 1.0)

    def update(self, snapshot: AppSnapshot) -> None:
        self._snapshot = snapshot
        self._status_item.title = snapshot.title
        self._instruction_item.title = snapshot.detail
        self._copy_item.set_callback(
            self._copy_last if snapshot.has_last_transcript else None
        )
        self._insert_item.set_callback(
            self._insert_last if snapshot.has_last_transcript else None
        )
        self._dismiss_item.hidden = snapshot.state is not AppState.ERROR
        busy = snapshot.state in {
            AppState.RECORDING,
            AppState.TRANSCRIBING,
            AppState.INSERTING,
            AppState.SHUTTING_DOWN,
            AppState.BOOTING,
        }
        self._file_item.set_callback(None if busy else self._open_file_transcribe)
        self._mode_dictate.state = snapshot.dictation_mode is DictationMode.DICTATE
        self._mode_write.state = snapshot.dictation_mode is DictationMode.WRITE
        self._mode_command.state = snapshot.dictation_mode is DictationMode.COMMAND
        self.setup_window.update(snapshot)
        self.settings_window.update(snapshot)
        self.file_window.update(snapshot)
        self.hud.update(snapshot)
        if snapshot.state is AppState.SETUP_REQUIRED and not self._did_auto_show_setup:
            self._did_auto_show_setup = True
            self.show_setup()

    def show_setup(self) -> None:
        self.setup_window.show()

    def _refresh_setup(self, _timer) -> None:
        self._coordinator.refresh_setup()

    def _copy_last(self, _sender) -> None:
        self._coordinator.copy_last_transcript()

    def _insert_last(self, _sender) -> None:
        self._coordinator.insert_last_transcript()

    def _open_setup(self, _sender) -> None:
        self.show_setup()

    def show_settings(self) -> None:
        self.settings_window.show()

    def _open_settings(self, _sender) -> None:
        self.show_settings()

    def _set_mode_dictate(self, _sender) -> None:
        self._coordinator.set_dictation_mode(DictationMode.DICTATE.value)

    def _set_mode_write(self, _sender) -> None:
        self._coordinator.set_dictation_mode(DictationMode.WRITE.value)

    def _set_mode_command(self, _sender) -> None:
        self._coordinator.set_dictation_mode(DictationMode.COMMAND.value)

    def _open_file_transcribe(self, _sender) -> None:
        self.file_window.show()

    def _dismiss_error(self, _sender) -> None:
        self._coordinator.dismiss_error()

    def _quit(self, _sender) -> None:
        self._refresh_timer.stop()
        self._coordinator.shutdown()
        rumps.quit_application()

    def open_feedback(self, _sender=None) -> None:
        default_url = "https://github.com/Sdefendre/freevoicetranscribe/issues/new"
        settings = getattr(self._coordinator, "settings_store", None)
        url = None
        if settings is not None:
            try:
                url = settings.load().get("feedback_url")
            except Exception:
                url = None
        target = default_url
        if isinstance(url, str):
            parsed = urlparse(url.strip())
            if parsed.scheme in {"http", "https"} and parsed.netloc:
                target = url.strip()
        try:
            ns_url = AppKit.NSURL.URLWithString_(target)
            if ns_url is not None:
                AppKit.NSWorkspace.sharedWorkspace().openURL_(ns_url)
        except Exception:
            pass

    def run(self, **options) -> None:
        self._refresh_timer.start()
        super().run(**options)
