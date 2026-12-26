# Music Engine v2.2 — 身份、时长与 DC 修正报告

日期：2026-12-26
范围：`tracks.py`（新增）、`music_critic.py`、`mixing.py`、`refine.py`、`ensemble.py`、`compose.py`、`tempo.py`、测试、文档与演示。
原则：保留全部旧测试与历史演示（`music-engine-upgrade/` 原目录、`evaluator-v21/` 均不覆盖），新结果写入 `music-engine-upgrade/v2.2/`；完成 v2.2 后再进入 P2 Composition Critic。

> 评分为**启发式技术指标**，不是真人审美判断。Engine v2.2 保留 evaluator 语义版本 `2.1`（旧测试继续断言 `evaluator_version == '2.1'`），新增 `engine_version == '2.2'` 标识本轮修正。

---

## 1. 问题 1：主奏身份必须用唯一 track_id / 轨道索引

### 复现的根因

| 位置 | 旧行为 | 风险 |
|---|---|---|
| `_metric_melody` 的 `lead_dominant` | `dom_track in [names[i] for i in lead_idx]` | 两个 `violin` 轨道时，响亮的反旋律也被当作主奏，`lead_dominant` 误报 True |
| `suggest_actions` 的竞争旋律定位 | `names.index(s['dominant_track'])` | 同名多轨时永远取到第一轨，可能压错轨道 |
| `mixing.auto_sidechain` | `source`/`targets` 按乐器名解析；`names[i]` 作 key | 两个 cello 时无法只压其中一轨；同名 lead/counter 侧链源混淆 |
| `refine.lead_conflicts` | 只用 `tracks=[instrument, instrument]` 与消息 | 齐奏/对位/竞争报告无法区分同名轨道 |
| `detect_masking` / 报告 | `lead_tracks`/culprit 只给名称；`eq_plans` 以名称做 key | 同名轨道报告键冲突、归因不可追溯 |
| `_bar_signatures` | 以乐器名作签名 | 同名双声部被折叠，重复率分析失真 |
| 现代 compose / refine 输出 | 无稳定 track_id | 外部无法按 id 引用轨道 |

### 修复

- 新增 `scripts/tracks.py`：
  - `track_ids(score)`：显式 `track_id`/`id` 优先；重复或缺失时按 1 基位置确定性派生（`track-1`…，重复 id 变为 `v1-1`）。
  - `ensure_track_ids(score)`：现代 compose/refine/critic 输出写入唯一 `track_id`（旧谱不写入，保持旧行为）。
  - `resolve_refs(score, refs, allow_names=False)`：**优先 track_id / 1 基索引**；乐器名仅在 `allow_names=True` 且名称唯一时作为遗留兼容，内部决策一律不启用名称回退。
  - `labels(score)`：`instrument[track_id]` 展示标签；`track_report` 导出身份表。
- `music_critic.py`
  - `_metric_melody`：`lead_dominant` 用**轨道索引**判断（`dom_idx in lead_idx` 或主奏电平不低于最突出轨 1 dB），输出 `lead_track_ids`、`lead_indices`、`dominant_track_id`、`dominant_index`；`lead_tracks` 与 `dominant_track` 仅作展示名保留。
  - 分段落平衡动作：竞争旋律/主奏/反旋律/伴奏全部用 0 基轨道索引 + `track_id`；不再 `names.index`。
  - 侧链动作：输出 `source_ids` / `target_ids`（track_id），不再用乐器名；`dynamic_eq` 用 `track_ids`。
  - `_metric_orchestration` 偏差项加入 `track_id` / `track_index`；`_bar_signatures` 以 track_id 作身份；`evaluate` 诊断带 `track_ids`；问题与报告用 `instrument[track_id]`。
  - `_prepare`：所有现代输入先 `ensure_track_ids`；anti-gaming 的“音符/角色未改写”逐轨按索引比较。
- `mixing.py`
  - `detect_masking(..., tids=...)`：返回 `lead_track_ids`/`lead_indices`；band culprit 与 conflict 带 `track_id`/`track_index`。
  - `auto_sidechain`：显式配置新增 `source_ids`/`target_ids`（track_id 或 1 基索引）与 `source_indices`/`target_indices`；遗留 `source`/`targets`（名称）仅作兼容回退；自动/角色感知 job 内部全部是索引，报告带 `source_ids`/`target_ids`/`target_indices`、每段 `source_ids`。
  - `process`：`per_track` 增加 `track_id`/`track_index`；报告增加 `track_ids`；同名乐器时 `eq_plans` 使用唯一键（唯一名称保持旧键以兼容旧测试）；动态 EQ 支持 `track_ids`。
  - `_role_segments` 的时长上限受 `duration_s` 约束（不再为裁剪尾段生成多余侧链区间）。
- `refine.py`
  - `lead_conflicts`：entry 增加 `track_ids`、`track_index`、`labels`；消息与 `audit` 警告用 `instrument[track_id]` 与轨道号；齐奏/对位/竞争对同名轨道可区分。
  - `role_automation` / `role_sections` 增加 `track_id`；`audit`、`role_sections` 使用唯一标签；现代输出 `ensure_track_ids`。
- `ensemble.py`：现代渲染报告增加 `track_ids`、每轨 `track_index`/`track_id`。
- `compose.py`：现代 concert 每轨写入 `track_id: track-1…`（非 concert 旧路径不变）。

### 覆盖场景与验证

- 新增 `test_v22_identity_duration_dc.py`：
  - 两个 `violin` 轨道（自定义 id `vln-A`/`vln-B`）三段主副交换：A 段 lead=`vln-A`(index 1)，B 段 lead=`vln-B`(index 2)，C 段齐奏；`lead_dominant`、`dominant_track_id`、`lead_indices` 正确。
  - 同名“主奏安静、竞争者响亮”：`lead_dominant=False`，`dominant_track_id=vln-B`，`dominant_index=2`；竞争动作定位到 `track=1 / vln-B`，不再误压第一轨。
  - 齐奏（同音、双方 main_lead、`lead_intent='unison'`）：`lead_conflicts.allowed` 记录 `track_ids=['vln-A','vln-B']`、轨道号 `[1,2]`、标签；`audit` 无警告。
  - 对位（不同音、声明 counterpoint）允许；未声明则报 competition 且消息含 `vln-A` / `vln-B`；主副交换（不同时 main_lead）不报冲突。
  - 侧链：两个 `cello`（`c1`,`c2`）仅 `target_ids=['c2']` 时 c2 衰减、c1 不动；角色感知侧链报告 `source_ids`/`target_ids`。
  - 双钢琴同名轨道渲染：stems 唯一（`music.1-piano.wav`/`music.2-piano.wav`），报告 `track_ids=['p1','p2','b1']`，评价主奏为 `p1`。
- 新增原创演示 `v2.2/duplicate-voices/`：**两条 violin + 两条 cello** 的 24 s 三段落作品：
  - 轨道身份：`vln-1, vln-2, vc-1, vc-2, fl-1, cb-1, tp-1`；`audit=[]`；齐奏 `vln-1+vln-2` 6.4 拍被识别为 declared unison；
  - 段落主奏：dark `['vln-1']`、hopeful `['vln-2']`、epic `['vln-1','vln-2']`（index 1 / 2 / 1+2）；
  - 角色感知侧链：dark key=`vln-1`、hopeful key=`vln-2`、epic key=`vln-1+vln-2`（`sections[].source_ids`），目标 `['vc-1','fl-1']`；
  - refine 角色自动化按 `track_id`：`vln-1` main_lead→counter→main_lead、`vln-2` counter→main_lead→main_lead；`role_sections[1-violin]` 与 `[2-violin]` 分段电平区分（如 vln-2 counter 段 −33.35 dB、main 段 −25.7 dB）；
  - 该曲基线 75.38，refine **82.35**，2 轮 critic 78.62（critic 从原始基线起步，+3.24；refine 更高，说明动态角色自动化对该编制有效）。

---

## 2. 问题 2：三方时长验证（目标 / 速度图 / 实际 WAV）

### 修复

- `tempo.duration_report(score, actual_s=None, tm=None, end_beat=None, tolerance_s=0.02)`：
  - `target_s` = `score['duration_s']`（用户目标，可缺省）；
  - `tempo_s` = `TempoMap.duration(end_beat)`（速度图计算时长）；
  - `actual_s` = 实际 WAV 时长；
  - 输出 `deviations_ms`：`target_minus_actual_ms`、`target_minus_tempo_ms`、`tempo_minus_actual_ms`、`actual_minus_expected_ms`；`checks`：`target_matches_actual` / `target_matches_tempo` / `tempo_matches_actual`；`ok` 与 `issues`。
- `ensemble.render_modern`：`mix-report.json` 新增 `duration` 三值报告；目标超出速度图覆盖范围时错误信息同时给出 target / tempo-map / available 三值。
- `music_critic.evaluate`：`diagnostics.duration` 记录三值；`_metric_technical` 不再用「WAV 对比 WAV」的无效检查，改为：
  - 目标存在且与实际不符 → `duration mismatch` 问题并扣 25 分（严重）；
  - 目标与速度图不同但实际跟随目标（有意裁剪）→ 报告偏差但不扣分；
  - 无目标时与实际不符 → 扣 10 分。
  - `technical.duration_ok`、`duration` 字段同步输出；`_issue_message` 与报告展示三值表。
- `refine`：现代 `review.json` 新增 `duration` 三值报告；`readings` 检测到目标/实际不符时抛出含三值的错误；旧谱 review 字段保持原样。
- `critic`：每轮 `rounds[].duration`、`critic.json` `diagnostics.duration`、`anti_gaming.duration_ok`；报告新增「时长验证」表。
- 演示：`v2.2/duration-regression/` 保存两个 52/48 回归案例。

### 回归测试：目标 52 s / 实际 48 s

`test_v22_identity_duration_dc.DurationTests`：

| 用例 | target | tempo-map | actual WAV | 目标−实际 | 目标−速度图 | 速度图−实际 | 结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| 目标 52，速度图 48，WAV 48 | 52 | 48 | 48 | **+4000 ms** | +4000 ms | 0 ms | `ok=False`；technical 报 duration mismatch 并扣分 |
| 目标 52，速度图 52，WAV 48（截断） | 52 | 52 | 48 | **+4000 ms** | 0 ms | +4000 ms | `ok=False`；technical 报 duration mismatch 并扣分 |
| 正常渲染（演示曲） | 48 | 48.000 | 48.000 | 0 ms | 0.06 ms | −0.06 ms | `ok=True`；三值全部通过 |
| 渲染目标 52 但速度图只覆盖 48 | 52 | 48 | — | — | — | — | `render()` 抛错并列出 target 52 / tempo 48 / available 48.2 |
| `refine.readings` 遇到 52/48 | 52 | 48 | 48 | +4000 ms | +4000 ms | 0 ms | 抛错含 `target 52.0s / tempo-map 48.0s / WAV 48.0s` |

演示数据（`v2.2/duration-regression/`）：目标 52 / 速度图 48 / WAV 48 → `target-minus-actual=4000.0 ms`、`ok=false`；目标 52 / 速度图 52.00 / WAV 48 → `target-minus-actual=4000.0 ms`、`tempo-minus-actual=3999.97 ms`、`ok=false`；正常基线三值 48 / 47.9999 / 48.000，全通过。

---

## 3. 问题 3：DC offset 使用各声道均值绝对值的最大值

### 修复

- 新增 `_dc_channels(mix)`：
  - `dc_left = mean(L)`、`dc_right = mean(R)`；
  - `dc = max(|dc_left|, |dc_right|)`（旧实现为 `max(mean(L), mean(R))`，有符号 max）；
  - 输出 `dc`、`dc_left`、`dc_right`、`dc_channels={left,right,max_abs_mean}`；`issues` 写明左右声道实际偏移。
- 旧实现的漏检示例：`L=+0.0015, R=−0.004` → 旧 `max` 为 +0.0015（低于 0.002 阈值）→ 漏报；新实现 `max(|L|,|R|)=0.004` → 检出。右声道单独 −0.01 旧实现 `max(0,−0.01)=0` → 漏报；新实现检出。
- 测试（`DCOffsetTests`）：
  - 纯函数：`(+0.0015, −0.004) → dc=0.004, L=+0.0015, R=−0.004`；`(−0.01, −0.01) → dc=0.01`。
  - 渲染评估：正偏移 `(+0.010,+0.010)`、负偏移 `(−0.010,−0.010)`、仅左 `(+0.010,0)`、仅右 `(0,−0.010)`、左右反向 `(+0.0015,−0.004)`、阈值下 `(+0.001,−0.001)`；验证 `dc_left/dc_right/dc=max(abs)`、`dc_channels`、`DC offset` 问题仅在超阈值时出现。
- 演示：`v2.2/dc-regression/` 六种情况结果与测试一致；旧演示曲 `old_pipeline` 检出真实 DC（约 0.0037），`same_notes_legacy` 约 0.0032（旧引擎无高切），新引擎 2e-6。

---

## 4. 回归与兼容性

- 测试：**skill 91 / repo 86**（无采样各 3 skipped；`DSH_TEST_LIBRARIES=1` 全过；数字见 §6 实测）。新增 `test_v22_identity_duration_dc.py`（13 项）；此前 78/73 项全部保留并通过。
- 旧路径兼容：`dawn` md5 `c59ea442…`、旧 concert refine md5 `6e98ccfc…` 与 review JSON 均保持不变（旧谱不写 track_id、旧 review 字段不变）。
- 历史演示：`music-engine-upgrade/` 原目录与 `evaluator-v21/` 未被覆盖；v2.2 结果在 `music-engine-upgrade/v2.2/`。
- 旧演示曲在 v2.2 下重评与 v2.1 一致：旧流程 65.37、同一批新音符旧引擎 63.00、旧成品 81.77（仍标 stale 1258 ms）、新基线 75.36、新 refine 78.72、新 critic 83.23（基线 75.36，+7.87；anti-gaming 通过；时长 48/48/48 通过；DC 2e-6）。
- 旧引擎作品 DC 与时长：aurora/GBU 等旧作品仍逐字节复现；v2.2 不改变旧渲染路径。

---

## 5. 文件与命令

- 新增：`scripts/tracks.py`、`scripts/tests/test_v22_identity_duration_dc.py`。
- 修改：`scripts/tempo.py`（`duration_report`、`sync_sections` 已在 v2.1）、`scripts/mixing.py`、`scripts/music_critic.py`、`scripts/refine.py`、`scripts/ensemble.py`、`scripts/compose.py`。
- 演示：`default-workspace/music-engine-upgrade/v2.2/`
  - `comparison-v22.json`（v2.2 全部对比、双声部演示、时长回归、DC 回归）
  - `2-new-baseline/`、`3-new-refine/`、`4-new-critic/`（当前引擎重渲染）
  - `duplicate-voices/`（原创双 violin + 双 cello：score、baseline、refine、critic、evaluation、sidechain/role 数据）
  - `duration-regression/`、`dc-regression/`
  - `old-variants` 重评结果（旧音频在旧目录，未复制）
- 复现：`python3 scripts/music_critic.py <score.json> <new-dir> --rounds 4`；`python3 -m unittest discover -s scripts/tests`。
- 后续：P2 Composition Critic 已完成（受控音符级修改），见 `P2_COMPOSITION_CRITIC_REPORT.md`；P2 新增 12 项测试后全套为 skill **103** / repo **98**（v2.2 交付时为 91/86）。

---

## 6. 测试实测（v2.2）

| 测试集 | 实测结果 |
|---|---|
| skill 全套（无采样） | **Ran 91 tests — OK (skipped=3)** |
| skill 全套（`DSH_TEST_LIBRARIES=1`） | **Ran 91 tests — OK** |
| 仓库全套（无采样） | **Ran 86 tests — OK (skipped=3)** |
| 仓库全套（`DSH_TEST_LIBRARIES=1`） | **Ran 86 tests — OK** |

旧测试 78（skill）/ 73（repo）全部保留通过；新增 `test_v22_identity_duration_dc.py` 13 项。旧路径兼容：`dawn` md5 `c59ea44280dd1a361660c2b178f3937c`、旧 concert refine md5 `6e98ccfc0e2f8261ec55c8f383769bc9` 且 review JSON 完全相等（实测通过）。

---

## 7. 局限

1. 分数仍是启发式技术指标；v2.2 只修正身份、时长验证与 DC，不改变评分权重与审美局限。
2. 身份层面：显式 `track_id` 必须唯一；若用户手写重复 `track_id`，`track_ids` 会确定性消歧（`id-3` 形式）但外部引用应避免重复。
3. 遗留名称回退仅用于旧侧链配置（`source`/`targets` 名称且唯一）；新 critic/自动侧链全部输出 id/index。旧谱若无 `track_id`，canonical id 为 `track-N`。
4. 时长：`duration_s` 大于速度图自然时长时仍拒绝渲染（避免静默补静音）；三值报告会明确给出 target/tempo/available。若用户希望「补静音到目标」，需要显式新增选项（当前未做）。
5. `duration_report` 中 `tempo_s` 以最后一个事件结束拍计算（与 `render_modern` 一致）；`role_map` 超出事件末尾的拍不产生声音，不延长 tempo 时长。
6. DC 阈值仍为 0.002（绝对均值）；极短素材的 WAV 量化噪声不会触发，测试使用 4 s 素材。
