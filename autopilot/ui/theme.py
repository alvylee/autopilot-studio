"""Modern dark QSS theme for AutoPilot Studio."""

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #13161E;
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "Segoe UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 13px;
}

QToolBar {
    background-color: #1A1F2B;
    border-bottom: 1px solid #2A3142;
    spacing: 6px;
    padding: 5px 8px;
}

QFrame#panel, QGroupBox {
    background-color: #191E2A;
    border: 1px solid #283044;
    border-radius: 8px;
}

QGroupBox {
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #93C5FD;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}

QLabel#sectionTitle {
    font-size: 13px;
    font-weight: 700;
    color: #CBD5E1;
    padding: 4px 2px;
}

QPushButton {
    background-color: #252D3F;
    color: #E2E8F0;
    border: 1px solid #364158;
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #303B52;
    border-color: #4F6082;
}

QPushButton:pressed {
    background-color: #1E2534;
}

QPushButton:disabled {
    background-color: #1C212D;
    color: #64748B;
    border-color: #252C3D;
}

QPushButton:checked {
    background-color: #2563EB;
    border-color: #60A5FA;
    color: #FFFFFF;
}

QPushButton#primaryBtn {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #1D4ED8;
}

QPushButton#successBtn {
    background-color: #059669;
    border-color: #10B981;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#successBtn:hover {
    background-color: #047857;
}

QPushButton#dangerBtn {
    background-color: #DC2626;
    border-color: #EF4444;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#dangerBtn:hover {
    background-color: #B91C1C;
}

QPushButton#warnBtn {
    background-color: #D97706;
    border-color: #F59E0B;
    color: #FFFFFF;
    font-weight: 600;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    background-color: #11141B;
    color: #F1F5F9;
    border: 1px solid #2E374C;
    border-radius: 5px;
    padding: 4px 7px;
    selection-background-color: #2563EB;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {
    border-color: #3B82F6;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QTreeWidget, QListWidget {
    background-color: #11141B;
    border: 1px solid #283044;
    border-radius: 6px;
    alternate-background-color: #151923;
    outline: none;
}

QTreeWidget::item, QListWidget::item {
    padding: 5px 6px;
    border-radius: 4px;
}

QTreeWidget::item:selected, QListWidget::item:selected {
    background-color: #1E3A5F;
    color: #FFFFFF;
}

QTreeWidget::item:hover, QListWidget::item:hover {
    background-color: #1D2433;
}

QHeaderView::section {
    background-color: #1A1F2B;
    color: #94A3B8;
    padding: 5px 8px;
    border: none;
    border-bottom: 1px solid #2A3142;
    font-weight: 600;
}

QSplitter::handle {
    background-color: #1E2433;
}

QSplitter::handle:hover {
    background-color: #3B82F6;
}

QScrollBar:vertical {
    background: #13161E;
    width: 9px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #334155;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #475569;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QStatusBar {
    background-color: #161A24;
    border-top: 1px solid #283044;
    color: #94A3B8;
}

QCheckBox {
    spacing: 6px;
}

QTabWidget::pane {
    border: 1px solid #283044;
    border-radius: 6px;
    background-color: #191E2A;
    top: -1px;
}

QTabBar::tab {
    background-color: #151923;
    color: #94A3B8;
    border: 1px solid #283044;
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
    border-color: #3B82F6;
}

QTabBar::tab:hover:!selected {
    background-color: #1F2636;
    color: #E2E8F0;
}
"""
