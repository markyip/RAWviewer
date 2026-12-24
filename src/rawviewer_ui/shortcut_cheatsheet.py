"""Full-window keyboard cheat sheet.

A tooltip can only be read one line at a time and vanishes when you move to
try what it said. Someone learning the app needs to see the whole vocabulary
at once, grouped by what they are trying to DO -- cull, look, develop -- not
as one alphabetical list of keys.

So: grouped columns, keys drawn as keycaps, dismissed by Esc, click, or the
same key that opened it. Content is context-aware, because the same key means
different things with the editor open, and showing a photographer the
Dodge/Burn keys while they are culling is noise.

EMBER marks only the section for the mode you are actually in -- the theme
reserves it for "what is currently active", and a cheat sheet full of accent
colour would say nothing.
"""

from __future__ import annotations

import re

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor, QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import theme
from i18n import translate_message as _msg

# (group title, [(keys, description), ...])
# Keys are split on "/" into separate caps; " + " keeps them joined.
_BROWSE = [
    (
        "Move around",
        [
            ("← / →", "Previous / next photo"),
            ("Space", "Fit to window ↔ 100%"),
            ("Pinch / Ctrl + Scroll", "Zoom in or out"),
            ("Esc", "Gallery: clear selection · Single: back to gallery"),
        ],
    ),
    (
        "Rate and cull",
        [
            ("0 – 5", "Star rating (0 clears it)"),
            ("6 – 9 / Shift + 6", "Color label (Red / Yellow / Green / Blue / Purple; repeat clears)"),
            ("K", "Edit XMP keywords"),
            ("↑", "Single view: one star more"),
            ("↓", "Single view: move to Discard, or one star fewer (choose in Settings)"),
            ("Shift + ↓", "Move the photo or the selection to Discard"),
            ("Delete", "Delete photo(s)"),
            ("C", "Compare selected photos side by side"),
        ],
    ),
    (
        "Look closer",
        [
            ("H", "Histogram (double-click for RAW sensor histogram)"),
            ("Shift+H", "Vectorscope / histogram (right-click the card for 2× zoom)"),
            ("J", "Clipping: blown highlights, crushed shadows"),
            ("V", "Focus peaking (sharp edges)"),
            ("[ / ] / \\", "Quick ±1 EV exposure check (\\ resets)"),
            ("G", "Composition guide (cycles)"),
            ("Shift+G", "Golden spiral: turn to the next corner"),
            ("F", "Focus point"),
            ("M", "Location map"),
            ("P", "RAW recovery preview — Reconstruct + polish, not HS sliders (fit only, this session)"),
        ],
    ),
    (
        "In the gallery",
        [
            ("Ctrl / ⌘ + F", "Focus floating Search & Smart Facets drawer"),
            ("Shift + P", "Named People & face clustering"),
            ("Shift + M", "Album Location Map"),
            ("Ctrl / ⌘ + Shift + I", "Verified memory-card ingest (SHA-256)"),
            ("Ctrl / ⌘ + click", "Add or remove one photo from the selection"),
            ("Shift + click", "Select everything between two photos"),
            ("Ctrl / ⌘ + C", "Copy the selected photo's edit settings (add Shift to choose which)"),
            ("Ctrl / ⌘ + V", "Paste them onto every selected photo (Ctrl / ⌘ + Z takes it back)"),
            ("↑ / ↓", "Scroll"),
            ("E", "Open the Adjust panel"),
        ],
    ),
]

_EDITOR = [
    (
        "The panel",
        [
            ("E / Esc", "Close the Adjust panel (Esc first puts an armed brush away)"),
            ("← / →", "Nudge the focused slider"),
            ("Double-click a slider", "Reset it (its name works too)"),
            ("Drag in the histogram", "Adjust that tone range: Blacks, Shadows, Exposure, Highlights, Whites"),
            ("Ctrl / ⌘ + C / V", "Copy / paste edit settings (Shift + C chooses which)"),
            ("Space", "Fit to window ↔ 100% · hold and drag to pan while cropping or painting"),
            ("Point at a look", "Preview it on the photo; click to apply"),
            ("X", "While cropping: turn the crop on its side (3:2 ↔ 2:3)"),
        ],
    ),
    (
        "Retouch",
        [
            ("D / B", "Dodge / Burn brush (hold)"),
            ("X", "Erase strokes — rub out your own painting (hold on Local, tap on Masks)"),
            ("H", "Heal (hold)"),
            ("P", "Masks: paint into mask — tap to arm, tap again to put away (hold Alt / Option to flip Paint ↔ Erase)"),
            ("M", "Dodge / Burn mask overlay"),
            ("Two-finger scroll", "Brush size while a brush is armed (sideways: Flow; Ctrl + scroll still zooms)"),
        ],
    ),
    (
        "Masks",
        [
            ("O", "Show / hide the mask overlay (right-click Overlay for its colour)"),
            ("Drag a gradient's handles", "Pin moves · centre line / just outside a radial rotates · outer lines feather · Shift snaps 15°"),
            ("I", "Invert the selected mask"),
            ("Click the eye", "Hide a mask's overlay (the edit still applies)"),
            ("Click the value", "Reset that slider to 0"),
            ("Delete", "Delete the selected mask"),
            ("Drag a mask onto another", "Combine them into one mask"),
            ("Ctrl / ⌘ + Z", "Undo"),
            ("Ctrl / ⌘ + Shift + Z", "Redo"),
        ],
    ),
    (
        "Check your work",
        [
            ("J", "Clipping warnings"),
            ("G", "Composition guide"),
            ("Shift+G", "Golden spiral: turn it"),
            ("F", "Focus point"),
        ],
    ),
]

_COMPARE = [
    (
        "Compare",
        [
            ("← / →", "Previous / next candidate"),
            ("↑", "Promote the candidate to selected"),
            ("↓", "Reject the candidate"),
            ("Shift + ↓", "Reject the selected one instead"),
            ("Space", "Synchronised zoom"),
            ("C / Esc", "Leave Compare"),
        ],
    ),
    (
        "While comparing",
        [
            ("F", "Focus overlays on both panes"),
            ("J", "Clipping on both panes"),
            ("G", "Composition guide on both panes"),
            ("Delete", "Delete the candidate (Shift: the selected one)"),
        ],
    ),
]


def _keycap(text: str) -> QLabel:
    """One key, drawn as a key."""
    cap = QLabel(text)
    cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
    cap.setFont(QFont(cap.font().family(), 11, QFont.Weight.DemiBold))
    cap.setStyleSheet(
        f"""
        QLabel {{
            background-color: {theme.RAISED_HI};
            border: 1px solid {theme.LINE};
            border-bottom: 2px solid {theme.LINE};
            border-radius: 4px;
            color: {theme.INK};
            padding: 2px 7px;
        }}
        """
    )
    return cap


def _key_row(keys: str) -> QWidget:
    """A key expression: caps for keys, plain text for the joiners."""
    wrap = QWidget()
    row = QHBoxLayout(wrap)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    row.addStretch(1)  # right-aligned against the description
    # " / " and " + " are joiners between caps; anything else is one cap.
    parts: list[str] = []
    token = ""
    for chunk in keys.replace(" + ", "\x00+\x00").replace(" / ", "\x00/\x00").split("\x00"):
        parts.append(chunk)
    for part in parts:
        if part in ("+", "/"):
            joiner = QLabel(part)
            joiner.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 12px;")
            row.addWidget(joiner)
        elif part.strip():
            row.addWidget(_keycap(_key_name(part.strip())))
    return wrap


def _groups_columns(groups, *, columns: int = 2, wrap_descriptions: bool = False) -> QHBoxLayout:
    """Shortcut groups as columns, filled top to bottom so related keys stay together."""
    row = QHBoxLayout()
    row.setSpacing(34)
    per_column = max(1, (len(groups) + columns - 1) // columns)
    for start in range(0, len(groups), per_column):
        col = QVBoxLayout()
        col.setSpacing(12)
        for group_title, entries in groups[start : start + per_column]:
            label = QLabel(_msg(group_title.upper()))
            label.setStyleSheet(
                f"color: {theme.INK_MUTED}; font-size: 10px; font-weight: 700; "
                "letter-spacing: 1.4px;"
            )
            col.addWidget(label)

            grid = QGridLayout()
            grid.setHorizontalSpacing(12)
            grid.setVerticalSpacing(5)
            grid.setColumnStretch(1, 1)
            for row_i, (keys, description) in enumerate(entries):
                grid.addWidget(
                    _key_row(keys), row_i, 0,
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                )
                desc = QLabel(_msg(description))
                desc.setStyleSheet(f"color: {theme.INK}; font-size: 12px; padding-top: 3px;")
                desc.setWordWrap(wrap_descriptions)
                grid.addWidget(desc, row_i, 1)
            col.addLayout(grid)
        col.addStretch(1)
        row.addLayout(col, 1)
    return row


# (title, groups) in the order Settings lists them.
SHORTCUT_SECTIONS = (
    ("Browsing and culling", _BROWSE),
    ("Editing", _EDITOR),
    ("Comparing", _COMPARE),
)

# Group titles that only make sense inside the context-aware ? overlay.
_SETTINGS_GROUP_TITLES = {"The panel": "Adjust panel"}

_MAC_MODS = {"Shift": "⇧", "Ctrl": "⌃", "Control": "⌃", "Alt": "⌥",
             "Option": "⌥", "Cmd": "⌘", "⌘": "⌘"}
_PC_MODS = {"Shift": "Shift+", "Ctrl": "Ctrl+", "Control": "Ctrl+", "Alt": "Alt+",
            "Option": "Alt+", "Cmd": "Ctrl+", "⌘": "Ctrl+"}


def _key_name(key: str) -> str:
    """Words in a key expression are translated; key names are not."""
    if key in ("click", "Pinch", "Scroll") or " " in key:
        return _msg(key)
    return key


def _plain_keys_html(keys: str, *, mac: bool) -> str:
    """A key expression as menu-style text: muted modifiers, bold key.

    "Ctrl / ⌘ + Shift + I" -> "⇧⌘I" on macOS, "Ctrl+Shift+I" elsewhere --
    the platform's own key, not both.
    """
    from html import escape

    text = keys.replace("Ctrl / ⌘", "⌘" if mac else "Ctrl")
    mods_map = _MAC_MODS if mac else _PC_MODS
    out = []
    for alt in text.split(" / "):
        parts = [p.strip() for p in alt.split(" + ")]
        # "Shift+G" written without spaces.
        if len(parts) == 1 and "+" in parts[0] and len(parts[0]) > 1:
            parts = [p.strip() for p in parts[0].split("+")]
        mods, key = parts[:-1], parts[-1]
        if not all(m in mods_map for m in mods):
            # Not a key chord ("Pinch", "Ctrl + Scroll" phrases stay words).
            mods, key = [], " + ".join(parts)
        if mac:
            # Apple's order: ⌃ ⌥ ⇧ ⌘.
            order = "⌃⌥⇧⌘"
            syms = sorted((mods_map[m] for m in mods), key=order.index)
        else:
            syms = [mods_map[m] for m in mods]
        mod_html = (
            f'<span style="color:{theme.INK_MUTED};">{escape("".join(syms))}</span>'
            if syms else ""
        )
        out.append(f"{mod_html}<b>{escape(_key_name(key))}</b>")
    sep = f'<span style="color:{theme.INK_FAINT};"> / </span>'
    return sep.join(out)


def build_shortcuts_reference(parent=None, *, columns: int = 3) -> QWidget:
    """Every shortcut, all modes, for the Settings dialog's Shortcuts tab.

    Laid out like a menu-shortcut cheat sheet: bold group titles, keys as
    plain text right-aligned against their description, modifier symbols
    muted, columns split by thin rules. The same tables the ? overlay
    shows, so the two cannot drift apart.
    """
    import sys as _sys

    mac = _sys.platform == "darwin"
    groups = []
    for _section, sect_groups in SHORTCUT_SECTIONS:
        for title, entries in sect_groups:
            groups.append((_SETTINGS_GROUP_TITLES.get(title, title), entries))
    if mac:
        groups.append(
            ("Symbols", [("⌘", "command"), ("⌥", "option"), ("⌃", "control"), ("⇧", "shift")])
        )

    # Fill columns in order, balanced by row count (+1 per title).
    weights = [len(e) + 2 for _t, e in groups]
    target = sum(weights) / max(1, columns)
    cols: list[list] = [[]]
    acc = 0.0
    for g, wgt in zip(groups, weights):
        if cols[-1] and acc + wgt / 2 > target and len(cols) < columns:
            cols.append([])
            acc = 0.0
        cols[-1].append(g)
        acc += wgt

    scroll = QScrollArea(parent)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    # The text colours assume the dark surface; a default (light) viewport
    # behind them made every description unreadable.
    scroll.setStyleSheet(
        f"QScrollArea, QScrollArea > QWidget > QWidget#shortcuts_body "
        f"{{ background-color: {theme.SURFACE}; border: none; }}"
    )
    body = QWidget()
    body.setObjectName("shortcuts_body")
    outer = QVBoxLayout(body)
    outer.setContentsMargins(14, 14, 14, 14)
    outer.setSpacing(0)
    row = QHBoxLayout()
    row.setSpacing(0)
    for ci, col_groups in enumerate(cols):
        if ci:
            rule = QFrame()
            rule.setFrameShape(QFrame.Shape.VLine)
            rule.setFixedWidth(1)
            rule.setStyleSheet(f"background-color: {theme.LINE}; border: none;")
            row.addSpacing(12)
            row.addWidget(rule)
            row.addSpacing(12)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        r = 0
        for gi, (title, entries) in enumerate(col_groups):
            if gi:
                grid.setRowMinimumHeight(r, 10)
                r += 1
            head = QLabel(_msg(title))
            head.setStyleSheet(f"color: {theme.INK}; font-size: 13px; font-weight: 700;")
            grid.addWidget(head, r, 1)
            r += 1
            for keys, description in entries:
                if re.search(r"[A-Za-z] [a-z]", keys):
                    # A gesture, not a key ("Drag a gradient's handles"):
                    # in the narrow key column it would squeeze every
                    # description beside it, so it leads its own line.
                    key_lbl = QLabel(_msg(keys))
                    key_lbl.setWordWrap(True)
                    key_lbl.setStyleSheet(
                        f"color: {theme.INK}; font-size: 12px; font-weight: 700;"
                    )
                    d = QLabel(_msg(description))
                    d.setWordWrap(True)
                    d.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
                    grid.addWidget(key_lbl, r, 1, Qt.AlignmentFlag.AlignTop)
                    r += 1
                    grid.addWidget(d, r, 1, Qt.AlignmentFlag.AlignTop)
                    r += 1
                    continue
                k = QLabel(_plain_keys_html(keys, mac=mac))
                k.setTextFormat(Qt.TextFormat.RichText)
                k.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
                k.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
                d = QLabel(_msg(description))
                d.setWordWrap(True)
                d.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
                grid.addWidget(k, r, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
                grid.addWidget(d, r, 1, Qt.AlignmentFlag.AlignTop)
                r += 1
        grid.setRowStretch(r, 1)
        holder = QWidget()
        holder.setLayout(grid)
        row.addWidget(holder, 1)
    outer.addLayout(row)
    foot = QLabel(_msg("Press ? for the shortcuts of what you are doing right now."))
    foot.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 11px; padding-top: 12px;")
    outer.addWidget(foot)
    outer.addStretch(1)
    scroll.setWidget(body)
    return scroll


class ShortcutCheatSheet(QWidget):
    """Frameless overlay listing every shortcut for the current context."""

    def __init__(self, parent=None, *, mode: str = "browse"):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setModal = None  # not modal: it is a reference, not a question

        groups = {"editor": _EDITOR, "compare": _COMPARE}.get(mode, _BROWSE)
        title = {
            "editor": "Editing",
            "compare": "Comparing",
        }.get(mode, "Browsing and culling")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setObjectName("cheatsheet_card")
        card.setStyleSheet(
            f"""
            QFrame#cheatsheet_card {{
                background-color: {theme.SURFACE};
                border: 1px solid {theme.LINE};
                border-radius: 10px;
            }}
            """
        )
        outer.addWidget(card)

        card_col = QVBoxLayout(card)
        card_col.setContentsMargins(26, 20, 26, 18)
        card_col.setSpacing(14)

        head = QHBoxLayout()
        heading = QLabel(_msg("Keyboard shortcuts"))
        heading.setStyleSheet(
            f"color: {theme.INK}; font-size: 16px; font-weight: 700; "
            "letter-spacing: 0.3px;"
        )
        head.addWidget(heading)
        # EMBER only here: the mode you are actually in.
        context = QLabel(_msg(title))
        context.setStyleSheet(
            f"color: {theme.EMBER}; font-size: 12px; font-weight: 700; "
            "letter-spacing: 1.2px;"
        )
        head.addSpacing(10)
        head.addWidget(context)
        head.addStretch(1)
        close = QPushButton("✕")
        close.setFixedSize(24, 24)
        close.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        close.setStyleSheet(
            f"""
            QPushButton {{
                background: transparent; border: none; border-radius: 4px;
                color: {theme.INK_MUTED}; font-size: 14px;
            }}
            QPushButton:hover {{ background: {theme.RAISED_HI}; color: {theme.INK}; }}
            """
        )
        close.clicked.connect(self.close)
        head.addWidget(close)
        card_col.addLayout(head)

        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        rule.setFixedHeight(1)
        rule.setStyleSheet(f"background-color: {theme.LINE}; border: none;")
        card_col.addWidget(rule)

        card_col.addLayout(_groups_columns(groups))

        footer = QLabel(_msg("Esc to close"))
        footer.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 11px;")
        card_col.addWidget(footer, alignment=Qt.AlignmentFlag.AlignRight)

        for seq in ("Esc", "?"):
            QShortcut(QKeySequence(seq), self, activated=self.close)

    def mousePressEvent(self, event):  # noqa: N802 (Qt naming)
        # Click anywhere to dismiss: this is a reference card, not a form.
        self.close()

    def show_centred_on(self, host) -> None:
        """Show centred over ``host`` (the main window), clamped to it."""
        self.adjustSize()
        try:
            geo = host.geometry()
            size = self.sizeHint()
            self.move(
                geo.x() + max(0, (geo.width() - size.width()) // 2),
                geo.y() + max(0, (geo.height() - size.height()) // 3),
            )
        except Exception:
            pass
        self.show()
        self.raise_()
        self.activateWindow()
