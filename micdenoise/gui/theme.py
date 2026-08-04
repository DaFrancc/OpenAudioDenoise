"""A single dark palette for the whole app.

The custom-painted widgets (power button, meters) need to know their background
colour to draw against it. Rather than sample the system theme -- which changes
under us and differs across Windows versions -- the app pins one palette and
draws against that. It is a small utility window, not a document editor, so a
fixed look is a reasonable trade for predictable rendering.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette

BG = QColor("#16181d")
BG_RAISED = QColor("#1e2128")
BG_SUNKEN = QColor("#101216")
BORDER = QColor("#2c313b")
TEXT = QColor("#e6e9ef")
TEXT_DIM = QColor("#98a0b0")
TEXT_FAINT = QColor("#6b7382")

ACCENT = QColor("#4ea1ff")
OK = QColor("#3ddc84")
OK_DIM = QColor("#1f7a4a")
WARN = QColor("#ffc247")
ERROR = QColor("#ff5f56")

#: Meter gradient stops, by fraction of full scale.
METER_LOW = QColor("#3ddc84")
METER_MID = QColor("#ffc247")
METER_HIGH = QColor("#ff5f56")

#: Level meters bottom out here. Quiet speech sits around -40 dBFS, so -60
#: leaves visible headroom below it without wasting half the bar on silence.
METER_FLOOR_DB = -60.0


def apply(app) -> None:
    """Install the palette and stylesheet on a QApplication."""
    app.setStyle("Fusion")

    pal = QPalette()
    pal.setColor(QPalette.Window, BG)
    pal.setColor(QPalette.WindowText, TEXT)
    pal.setColor(QPalette.Base, BG_SUNKEN)
    pal.setColor(QPalette.AlternateBase, BG_RAISED)
    pal.setColor(QPalette.Text, TEXT)
    pal.setColor(QPalette.Button, BG_RAISED)
    pal.setColor(QPalette.ButtonText, TEXT)
    pal.setColor(QPalette.Highlight, ACCENT)
    pal.setColor(QPalette.HighlightedText, QColor("#0b0d10"))
    pal.setColor(QPalette.ToolTipBase, BG_RAISED)
    pal.setColor(QPalette.ToolTipText, TEXT)
    pal.setColor(QPalette.PlaceholderText, TEXT_FAINT)
    pal.setColor(QPalette.Disabled, QPalette.Text, TEXT_FAINT)
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, TEXT_FAINT)
    pal.setColor(QPalette.Disabled, QPalette.WindowText, TEXT_FAINT)
    app.setPalette(pal)

    app.setStyleSheet(f"""
        QWidget {{ font-size: 13px; }}
        QTabWidget::pane {{
            border: 1px solid {BORDER.name()};
            border-radius: 6px;
            top: -1px;
        }}
        QTabBar::tab {{
            background: transparent;
            color: {TEXT_DIM.name()};
            padding: 8px 18px;
            border: 1px solid transparent;
            border-top-left-radius: 6px;
            border-top-right-radius: 6px;
        }}
        QTabBar::tab:selected {{
            color: {TEXT.name()};
            background: {BG_RAISED.name()};
            border: 1px solid {BORDER.name()};
            border-bottom-color: {BG_RAISED.name()};
        }}
        QTabBar::tab:hover:!selected {{ color: {TEXT.name()}; }}
        QGroupBox {{
            border: 1px solid {BORDER.name()};
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 10px;
            color: {TEXT_DIM.name()};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }}
        QPushButton {{
            background: {BG_RAISED.name()};
            border: 1px solid {BORDER.name()};
            border-radius: 5px;
            padding: 7px 14px;
            color: {TEXT.name()};
        }}
        QPushButton:hover:enabled {{ border-color: {ACCENT.name()}; }}
        QPushButton:pressed {{ background: {BG_SUNKEN.name()}; }}
        QPushButton:disabled {{ color: {TEXT_FAINT.name()}; }}
        QPushButton#primary {{
            background: {ACCENT.name()};
            color: #0b0d10;
            border: none;
            font-weight: 600;
        }}
        QPushButton#primary:disabled {{
            background: {BORDER.name()};
            color: {TEXT_FAINT.name()};
        }}
        QComboBox, QLineEdit, QSpinBox {{
            background: {BG_SUNKEN.name()};
            border: 1px solid {BORDER.name()};
            border-radius: 5px;
            padding: 5px 8px;
            selection-background-color: {ACCENT.name()};
        }}
        QComboBox:hover, QLineEdit:hover, QSpinBox:hover {{
            border-color: {ACCENT.name()};
        }}
        QComboBox QAbstractItemView {{
            background: {BG_RAISED.name()};
            border: 1px solid {BORDER.name()};
            selection-background-color: {ACCENT.name()};
            selection-color: #0b0d10;
        }}
        QPlainTextEdit {{
            background: {BG_SUNKEN.name()};
            border: 1px solid {BORDER.name()};
            border-radius: 5px;
            font-family: Consolas, "Cascadia Mono", monospace;
            font-size: 11px;
            color: {TEXT_DIM.name()};
        }}
        QProgressBar {{
            background: {BG_SUNKEN.name()};
            border: 1px solid {BORDER.name()};
            border-radius: 5px;
            height: 8px;
            text-align: center;
        }}
        QProgressBar::chunk {{ background: {ACCENT.name()}; border-radius: 4px; }}
        QSlider::groove:horizontal {{
            height: 4px;
            background: {BORDER.name()};
            border-radius: 2px;
        }}
        QSlider::handle:horizontal {{
            background: {TEXT.name()};
            width: 16px;
            height: 16px;
            margin: -7px 0;
            border-radius: 8px;
        }}
        QSlider::handle:horizontal:hover {{ background: {ACCENT.name()}; }}
        QSlider::sub-page:horizontal {{
            background: {ACCENT.name()};
            border-radius: 2px;
        }}
    """)
