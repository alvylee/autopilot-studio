# AutoPilot Studio

**PC 桌面与安卓模拟器混合自动化工作台**（Windows + Python + PySide6）

专为手游挂机、图形界面操作与日常重复任务设计，融合 **OpenCV 找图**、**多点找色**、**离线 OCR 文字识别** 与 **ADB 控件树定位** 四大引擎，并提供所见即所得的可视化流程编排界面。

---

## 核心特性

1. **多端设备驱动**
   - **安卓模拟器自动扫描**：一键探测并连接常见本地模拟器端口（MuMu 12/6、雷电 LDPlayer、夜神 Nox、逍遥 MEmu、蓝叠 BlueStacks），兼容 `adb` 与可选 `uiautomator2` 加速。
   - **PC 桌面/窗口驱动**：支持截取并操作 Windows 主屏幕或指定应用窗口（基于 `mss` + `pyautogui` + `pywin32`）。
   - **内置手游演示模拟器**：无需提前配置安卓模拟器，打开软件即可直接体验找图、多点找色、OCR、ADB 控件树与完整流程运行。

2. **混合识别引擎**
   - **OpenCV 模板匹配（找图）**：支持相似度阈值、ROI 搜索区域限定、灰度匹配、多尺度缩放适配，且原生兼容 Windows 中文路径。
   - **向量化多点找色**：基于 NumPy 实现毫秒级基准色 + 相对偏移点组匹配，适合红点检测、血条/状态判定。
   - **离线中英文 OCR**：基于 `rapidocr-onnxruntime`，无需联网、无需 GPU，支持包含/精确/正则匹配。
   - **ADB 控件树定位**：支持按 `text`、`resource-id`、`content-desc`、`class` 精准定位 Android 控件。

3. **可视化桌面工作台**
   - **交互式实时画面**：支持直接点击操作设备、拖拽框选截图保存为模板、点击取坐标、划定 ROI、多点取色器、ADB 控件树可视化叠加框选。
   - **嵌套流程编排**：支持 14 种步骤，含 `循环块 (Loop)` 与 `条件判断 (If / Then / Else)`，支持随机防检测点击偏移、单步执行、实时匹配预览高亮、暂停/继续/立即停止。
   - **CLI 静默运行模式**：编排好的 `.json` 流程可直接通过命令行定时运行。

---

## 快速开始（Windows）

### 1. 安装依赖

要求 Python 3.10+：

```powershell
cd autopilot_studio
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 启动图形界面

```powershell
python main.py
```

工作台内置**两种自动化模式**（左侧标签页自由切换）：
- **界面状态机模式（手游 / SLG 挂机推荐）**：
  - 支持按模块一键启停 **`新手教程` / `建筑升级` / `野外采集` / `异常/弹窗`**，以及遇到验证弹窗时自动触发 **「暂停并提醒人工接管」**。
  - 默认加载 `workflows/demo_slg_full.scene.json` 并连接 **内置 SLG 全流程模拟器**，点击 **▶ 启动挂机** 即可体验「过新手教程 → 主城建筑升级 + 联盟帮助 → 世界地图搜索采集」完整演示。
  - 内置面向真实 **MuMu 模拟器（1280×720）** 的通用 SLG 模板 `workflows/slg_mumu_starter.scene.json`：打开方案后，OCR 规则可直接生效，带黄色 **`待截图`** 标签的图标规则只需在画面上框选对应按钮截图即可启用。
- **顺序流程模式**：适合固定步骤脚本，内置 `workflows/demo_daily_quest.json` 演示流程。

### 3. 连接真实安卓模拟器（以 MuMu 12 为例）

1. 在 MuMu 模拟器设置中将分辨率设为 **1280×720（推荐）**，并开启 **ADB 调试**（MuMu 12 默认端口 `16384`，多开递增 +32；也支持雷电 `5555`、夜神 `62001`、逍遥 `21503`、蓝叠）。
2. 在 AutoPilot Studio 顶部点击 **扫描模拟器** → 下拉选择发现的 MuMu 实例 → 点击 **连接设备**。
3. 点击 **打开方案** → 选择 `workflows/slg_mumu_starter.scene.json` → 逐个选中标有 `待截图` 的规则，点击右侧 **屏幕框选截图** 裁切游戏内图标，最后点 **▶ 启动挂机**。

### 4. 命令行静默运行

```powershell
# 运行 SLG 全流程演示（教程 -> 升级 -> 采集）
python main.py --cli --device mock_slg_full --workflow workflows/demo_slg_full.scene.json

# 自动连接首个在线 MuMu 模拟器运行自定义状态机方案
python main.py --cli --device auto --workflow workflows/slg_mumu_starter.scene.json
```

### 5. 打包为 Windows 独立 `.exe`

双击运行 `scripts/build_windows.bat`，打包产物将输出到 `dist/AutoPilotStudio/AutoPilotStudio.exe`。

---

## 目录结构

```text
autopilot_studio/
├── main.py                      # GUI 与 CLI 双模式入口
├── requirements.txt             # Python 依赖列表
├── scripts/build_windows.bat    # Windows 一键 PyInstaller 打包脚本
├── assets/templates/            # 框选保存的模板截图目录
├── workflows/                   # JSON 自动化流程目录（含内置演示流程）
├── autopilot/
│   ├── models.py                # 通用数据结构 (Rect, MatchResult, ColorPoint, UIElement)
│   ├── drivers/                 # 设备驱动 (ADBDriver, PCWindowDriver, MockDriver)
│   ├── vision/                  # 识别引擎 (matcher, color, ocr, ui_tree)
│   ├── workflow/                # 流程模型与执行引擎 (schema, runner)
│   └── ui/                      # PySide6 桌面界面 (main_window, screen_canvas, step_editor)
└── tests/                       # 单元测试与 GUI 渲染冒烟测试
```
