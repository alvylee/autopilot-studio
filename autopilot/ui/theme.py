"""Modern crisp light (white) QSS theme for AutoPilot Studio."""

LIGHT_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #F8FAFC;
    color: #0F172A;
    font-family: "Microsoft YaHei UI", "Segoe UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 13px;
}

QToolBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #CBD5E1;
    spacing: 6px;
    padding: 5px 8px;
}

QFrame#panel, QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
}

QGroupBox {
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #1D4ED8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    background-color: #FFFFFF;
}

QLabel#sectionTitle {
    font-size: 13px;
    font-weight: 700;
    color: #1E293B;
    padding: 4px 2px;
}

QPushButton {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #F1F5F9;
    border-color: #94A3B8;
}

QPushButton:pressed {
    background-color: #E2E8F0;
}

QPushButton:disabled {
    background-color: #F1F5F9;
    color: #94A3B8;
    border-color: #E2E8F0;
}

QPushButton:checked {
    background-color: #2563EB;
    border-color: #1D4ED8;
    color: #FFFFFF;
}

QPushButton#primaryBtn {
    background-color: #2563EB;
    border-color: #1D4ED8;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #1D4ED8;
}

QPushButton#successBtn {
    background-color: #059669;
    border-color: #047857;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#successBtn:hover {
    background-color: #047857;
}

QPushButton#dangerBtn {
    background-color: #DC2626;
    border-color: #B91C1C;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#dangerBtn:hover {
    background-color: #B91C1C;
}

QPushButton#warnBtn {
    background-color: #D97706;
    border-color: #B45309;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#warnBtn:hover {
    background-color: #B45309;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 4px 7px;
    selection-background-color: #2563EB;
    selection-color: #FFFFFF;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {
    border-color: #2563EB;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    selection-background-color: #DBEAFE;
    selection-color: #1D4ED8;
}

QTreeWidget, QListWidget {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    alternate-background-color: #F8FAFC;
    outline: none;
}

QTreeWidget::item, QListWidget::item {
    padding: 5px 6px;
    border-radius: 4px;
}

QTreeWidget::item:selected, QListWidget::item:selected {
    background-color: #DBEAFE;
    color: #1E3A8A;
}

QTreeWidget::item:hover, QListWidget::item:hover {
    background-color: #F1F5F9;
}

QHeaderView::section {
    background-color: #F1F5F9;
    color: #334155;
    padding: 5px 8px;
    border: none;
    border-bottom: 1px solid #CBD5E1;
    font-weight: 600;
}

QSplitter::handle {
    background-color: #E2E8F0;
}

QSplitter::handle:hover {
    background-color: #3B82F6;
}

QScrollArea {
    background-color: transparent;
}

QScrollBar:vertical {
    background: #F1F5F9;
    width: 9px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #CBD5E1;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #94A3B8;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QStatusBar {
    background-color: #FFFFFF;
    border-top: 1px solid #CBD5E1;
    color: #334155;
}

QCheckBox {
    spacing: 6px;
    color: #0F172A;
}

QTabWidget::pane {
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    background-color: #FFFFFF;
    top: -1px;
}

QTabBar::tab {
    background-color: #F1F5F9;
    color: #475569;
    border: 1px solid #CBD5E1;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 14px;
    margin-right: 3px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #2563EB;
    color: #FFFFFF;
    border-color: #1D4ED8;
}

QTabBar::tab:hover:!selected {
    background-color: #E2E8F0;
    color: #0F172A;
}
"""

APP_STYLESHEET = LIGHT_STYLESHEET
# Backwards-compatible alias for callers/tests importing DARK_STYLESHEET
DARK_STYLESHEET = LIGHT_STYLESHEET
