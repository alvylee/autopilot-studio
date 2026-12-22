# Changelog

All notable changes to **AutoPilot Studio** are documented in this file.
Versioning uses `0.x.y` while under active real-device tuning, and every update bumps the version number.

## [0.5.0] - 2026-12-22
### Added
- **工人小屋空闲检查**（`builder_hut_idle_check_fix`）：`task_upgrade_building()` 前先读执政官档案中的「工人小屋 / 建筑工人小屋 / Builder's Hut」确认是否有空闲工人；全部建造中则跳过本轮，未知坐标或 OCR 不确定时保守放行。
- **清除已记录建筑坐标按钮**（`clear_building_coords_button`）：`GovernorProfile.clear_buildings()`、`ProfileStore.clear_buildings()`、`RoKTaskBot.clear_recorded_buildings()` 与 UI 按钮（带二次确认，保留执政官 ID/名字），同步清空磁盘档案、面板坐标与运行时缓存。
- **野外采集双模式：按资源种类 / 就近采集**（`nearby_gather_mode_feature`）：新增 `gather_mode`（`by_type` / `nearby`）和 `task_gather_nearby()`，通过白色矿级角标检测附近矿点（忽略深黑色野蛮人角标），按距主城中心最近优先采集并容错「无法采集/等级不足」提示；UI 新增模式下拉框并联动禁用矿种/矿级选项。
- **版本号体系与更新日志**：版本号从原 `1.0.0` 调整为 `0.x.y` 序列（当前 `0.5.0`），并创建本 `CHANGELOG.md` 持续记录每次变更。

### Fixed
- **根治城内采集连环误点选中环**（`city_collect_deselect_ring_fix`）：新增 `POS_CITY_DESELECT_SPOTS`、`_has_open_building_ring()` 与 `_deselect_building()`；在 `task_city_collect()`（以及造兵和首次建档扫描）做到「点前无环、点后清环」，避免 `_dismiss_popups_safely()` 把已展开的六边形按钮环误判为 `HOME`。

## [0.4.0] - 2026-12-22 (`1f7eaa6`)
### Added
- 人工拟真点击抖动（截断二维正态分布）及 `_tap_ref()` 默认 `6px` 抖动 + `±12%` 随机等待波动。
- 主城多视角规范镜头（`center` / `south` / `north` / `east`）、`cv2.phaseCorrelate` 漂移补偿、`DeviceDriver.zoom()` 可选接口与 `building_anchors` 相对坐标结构。
- 兵营空闲 `Zzz` 动画双帧检测（造兵优先点击 + 终检提醒）。
- 本轮结束前有上限终检复查 `_run_end_of_cycle_recheck()`。

## [0.3.0] - 2026-12-22 (`e0c0e9a`)
### Fixed
- 自动造兵与执政官档案双向同步坐标、失败 3 次才移除，22 点盲扫最多执行一次。
- 断线重连弹窗改为点击下方青蓝色「确定」按钮（兜底 `(637, 482)`），不再误点正文文字。
- 城内采集默认只要求 `food` / `wood` / `stone`，首次定位扫描后不再重复盲扫。
- 多执政官建筑坐标与运行时缓存彻底隔离（新增 `tech_academy_pos` 与 `upgrade_building_positions` 按角色存储）。

## [0.2.0] - 2026-12-22 (`e77a290` / `4960612`)
### Added
- 执政官档案识别（`workflows/rok_profiles.json`）与首次建档 22 点自动扫描建筑。
- 城内采集功能（启动执行一次，之后每 30 分钟一次）。

### Fixed
- 市政厅外观/子页面左上角 `<` 返回键脱离卡死（排除主城红色头像防误触）。
- 资源搜索面板 `-` / `+` 蓝色小正方形改为 HSV 成对检测，并修正兜底偏移为实测 `dx=140, dy=70, spacing=280`。

## [0.1.0] - 2026-12-22 (`af36dc9` and earlier)
### Added
- 新手教程长流程与顾问对话框识别、自动造兵、联盟求助握手气泡模板、学院科技方案 A、建筑升级混合模式、右侧行军队列栏识别与矿级/行军时间限制。
