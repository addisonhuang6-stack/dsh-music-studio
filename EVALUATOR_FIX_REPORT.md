> **后续更新（Engine v2.2，2026-12-26）**：本报告记录的 v2.1 评价器修正（自然度/动态解耦、按 role_map 主奏、段落同步、防刷分）保持有效；随后独立验证又发现并修复了身份（track_id/索引）、三方时长与分声道 DC 问题，见 [`V22_REPORT.md`](V22_REPORT.md)。旧 86.59 重评 81.77、新 critic 83.23 的结论在 v2.2 下不变。

# 评价器 v2.1 修正报告 — 回应独立验证中的三个问题

日期：2026-12-26
范围：`music_critic.py`（评价器）、`mixing.py`（角色感知侧链）、`tempo.py`（段落同步）、测试与文档；并重新生成演示数据与前后对比。
原则：先修评价器与验证，不扩充作曲功能；不覆盖旧演示产物（旧结果保留在 `music-engine-upgrade/` 原目录，新结果在 `music-engine-upgrade/evaluator-v21/`）。

> 评分为**启发式技术指标**，不是真人审美判断。本轮没有做真人听感评价；修正后的分数普遍低于旧版，说明旧版 86.59 确实高估。新结果仍需试听检验。

---

## 1. 三个问题的复现与根因

| # | 独立验证发现 | 复现结果（修正前代码） | 根因 |
|---|---|---|---|
| 1 | 同一音频仅改评价器读取的配置，自然度 98.4 → 45.5 | 复现：旧 `_metric_naturalness` 中 36% 权重来自 `performance` 模型覆盖率、26% 来自 `acoustics` 配置评分；同一音频去掉配置标记后自然度暴跌 | 把「功能是否配置」和「音频是否自然」混在同一指标里（conflate） |
| 2 | 主旋律清晰度按整曲固定角色，未应用动态 `role_map` | 复现旧成品：按整曲 lead（violin+flute）计算 dark +5.76 / hopeful +7.67 / epic +5.74；按各段实际主奏计算 dark **−3.34** / hopeful **+3.64** / epic **+5.74**，与你的复算完全一致 | `_metric_melody` 只用静态 `role` 列表；counter-melody 主奏段被误算进 lead |
| 3 | 变速后段落 `start_s` 未同步 | 复现旧成品：总谱记录 19.4437 / 34.9291 s，最终 tempo map 计算 20.7021 / 35.6840 s（最大偏差 **1258.42 ms**）；旧 critic 的 `sections` 还没有 `start_beat`，无法重算 | `_prepare` 删除了 `start_beat`，`_renormalize_tempo`/`strengthen_tempo` 只改 BPM 不重算段落；评价用过期 `start_s` 切分响度/结构 |

另外发现一个相关引擎问题并顺带修复：**侧链源使用了静态 lead 基角色**——在 dark 段主奏是小提琴时，flute（当时是 counter）也会作为侧链 key；且 `sidechain_env` 对静音 key 会给出约 75% 的虚假压缩。现已改为**按段落实际主奏**（`follow_roles`）并在静音 key 时完全不压缩。

---

## 2. 修复内容（P0）

### P0-1 自然度拆分：实际音频自然度（计分） + 演奏功能覆盖率（诊断、权重 0）

- `naturalness`（权重 10%）现在**只读渲染音频**：频谱平衡（centroid、high/low/mud/harsh 占比）、立体声（相关度、左右平衡）、包络（微动态 std、crest、首尾淡入淡出）——不再读取 `performance`/`acoustics`/`mix`/`expression` 等任何配置/声明。
- 新增 `diagnostics.feature_coverage`（**不计入总分**）：演奏模型覆盖（vibrato/portamento/breath/dynamics/humanize/strum/bowing/pitch_bend）、expression 自动化、动态角色（role_map/counter/lead_intent）、速度塑形、声场配置、混音链、谱面工艺（音域/力度/奏法）。
- 同一音频、去掉全部配置声明后：自然度、动态、总分**完全相等**；覆盖率明显下降（见 §4 防刷分校验）。

### P0-2 主旋律清晰度按段落实际主奏计算

- `_metric_melody` 现在按 `sections` 与 `role_map` 边界切段，每段取该段实际的 `main_lead`/`lead` 作为主奏，counter-melody 在该段计入伴奏；复用同一遮蔽检测器在 lead 自身频带计算 clarity/masking。
- 输出 `sections`：每段主奏、clarity、masking、lead-vs-mix、`lead_dominant`（声学上最突出的旋律声部是否为声明主奏）与 `dominant_track`；整体按段落时长加权。
- 若某段声明主奏并非声学上最突出（旧成品 dark 段：主奏 violin，但 flute 更突出），会生成高优先级问题并给出竞争力分析；critic 可据此做**分段落 expression 平衡**（只改该段主奏/反旋律/伴奏，不全局压伴奏）。
- 与你的复算一致：旧成品 dark −3.34 / hopeful +3.64 / epic +5.74；masking dark 0.578 / hopeful 0.429 / epic 0.275。

### P0-3 每轮变速后重新计算段落时间

- `tempo.py` 新增 `sync_sections(score)`：由 `start_beat` 经 `TempoMap.time_for_start` 重算所有 `start_s`。
- `_prepare` 保留 `start_beat`；旧版缺少 `start_beat` 的成品会从 `role_map` 边界推断段落起始拍（数量匹配时），并标记 `timeline.stale`。
- `_renormalize_tempo`、`strengthen_tempo`、`add_tempo_shape`、`apply_actions`、每轮渲染前与最终 `score.json` 写出前都会同步 sections。
- `evaluate` 的段落边界**始终由速度图实时计算**；`diagnostics.timeline` 记录记录值 vs 计算值、最大误差与 `stale`；过期总谱同样能正确评价（但会报告问题）。旧成品被检出 1258.42 ms 过期；新 critic 输出 `stale=False`（误差 0.04 ms）。

---

## 3. 修复内容（P1）

### P1-1 防止自动优化器通过「评分偏好的参数」拿分

1. **配置/声明解耦**：自然度、动态只读音频；`feature_coverage` 权重 0；去掉 critic 中「启用 performance/acoustics 配置即可加分」的动作（只保留真正改变音频的参数动作）。
2. **音符/角色不可改写**：critic 只改增益、分段落 expression、tempo map、EQ/动态 EQ/侧链/母带/宽度/限幅；`critic.json` 与报告新增 `anti_gaming` 校验：
   - **config invariance**：把最佳成品去掉 `performance/acoustics/mix/room/humanize/expression` 声明后，对**同一音频**重算；总分必须一致（差值 ≤0.02），覆盖率应明显下降；
   - **notes/roles unchanged**：音符/事件、role/role_map/lead_intent 必须与输入一致；
   - 增益边界 0.02–1.0。
3. **主旋律声学校验**：声明主奏若在声学上不是最突出旋律声部，会被标记 `lead_dominant=False` 并计入问题，不能靠「把响亮声部改名为 lead」轻易抬高分数（该段 clarity 仍按声明主奏 vs 其他计算；若主奏本身不突出，分数自然低）。
4. 修正了 `strengthen_expression`/`strengthen_tempo` 在 `strength<1` 时反而**削弱**参数的旧 bug（现在按 `1+(factor-1)*scale`）。

结果（演示曲新 critic）：
- 报告总分 **83.23** = 影子总分 **83.23**（差 0.00）；覆盖率 94.5 → 42.5；音符/角色未改：通过。
- 验证曲 `happy→epic`：67.70 → 71.96，anti-gaming 同样通过；4 首验证曲全部 config-invariance 通过。

### P1-2 多风格、多长度验证

新增验证曲（原创，真实采样 auto，`evaluator-v21/validation/`）：

| 曲目 | 长度/BPM/风格 | v2.1 总分 | 覆盖率 | 段落数 | 自然度(原/去配置) | config 不变性 | stale |
|---|---|---:|---:|---:|---|---|---|
| v1-calm-10s | 10 s / 72 / calm | 76.56 | 67.2 | 1 | 71.4 / 71.4 | ✓ | 否 |
| v2-happy-epic-24s | 24 s / 96 / happy→epic | 67.70 | 92.9 | 2 | 91.7 / 91.7 | ✓ | 否 |
| v3-sad-hopeful-36s | 36 s / 78 / sad→hopeful | 73.24 | 91.7 | 2 | 96.4 / 96.4 | ✓ | 否 |
| v4-dark-dance-30s | 30 s / 104 / dark→dance | 78.98 | 89.3 | 2 | 100.0 / 100.0 | ✓ | 否 |

- v2 追加 2 轮 critic：**67.70 → 71.96（+4.26）**，anti-gaming 通过。
- 自动化测试 `test_evaluator_v21.py` 也覆盖 3 种风格/长度组合（8/18/26 s），全部通过。

---

## 4. 修正前后评分与对比（同一原创 48 s 测试曲）

### 4.1 旧评价器 vs v2.1 评价器

| 版本 | 旧评价器 | v2.1 | 变化 | 说明 |
|---|---:|---:|---:|---|
| 旧流程（旧 compose + 旧 refine） | 60.00 | 65.37 | +5.37 | 自然度改为音频后旧引擎不再被配置覆盖率拖到 45；动态/清晰度仍低 |
| 同一批新音符 → 旧引擎/旧 refine | 55.99 | 63.00 | +7.01 | 同上；清晰度 −5.75 dB（三声部均被 flute 压过） |
| 新引擎基线（当前引擎重渲染） | 80.94 | 75.36 | −5.58 | 按段主奏诚实评价（dark −3.68 dB）、动态/自然度去配置化 |
| 新引擎 + 新 refine | 81.54 | 78.72 | −2.82 | dark −1.56 dB，hopeful 3.36，epic 3.24 |
| **旧评价器产出的 critic 成品** | **86.59** | **81.77** | **−4.82** | 旧分高估；dark 实测 −3.34 dB、主奏不突出；sections 过期 1258 ms |
| **新引擎 + critic v2.1（4 轮）** | — | **83.23** | — | 基线 75.36 → +7.87；阴影总分 83.23；dark +3.77 dB |

**结论**：旧报 86.59 对旧成品的真实技术表现高估约 4.8 分；修正后旧成品 81.77，新 critic 成品 83.23（在诚实评价下反而比旧成品高 1.46 分，且 dark 主旋律从 −3.34 提升到 +3.77 dB）。新基线/refine 的分数下降是评价更严格、更贴近实际主奏的结果，不是引擎退化。

### 4.2 修复后主旋律按段评价（新旧成品对照）

| 段落 | 旧成品（v2.1 重评） | 新 critic v2.1 | 新基线 → critic 提升 |
|---|---|---|---|
| dark（主奏 violin） | −3.34 dB，主奏不突出（最突出 flute），masking 0.578 | **+3.77 dB**，主奏最突出，masking 0.330 | −3.68 → +3.77（+7.45 dB） |
| hopeful（主奏 flute） | +3.64 dB，masking 0.429 | +3.51 dB，masking 0.438 | 2.81 → 3.51 |
| epic（主奏 violin+flute） | +5.74 dB，masking 0.275 | +5.26 dB，masking 0.298 | 3.57 → 5.26 |
| 整体（时长加权） | clarity 1.17 dB / masking 0.454 | clarity **4.07 dB** / masking **0.356** | 0.40 → 4.07 |

### 4.3 新 critic v2.1 四轮明细

| 轮次 | 总分 | 保留 | coverage | 主旋律分段（dark / hopeful / epic） | 关键动作 |
|---|---:|---|---:|---|---|
| 1 | 75.36 | ✓ | 93.3 | −3.68（flute 最突出）/ 2.81 / 3.57 | 基线 |
| 2 | 80.48 | ✓ | 94.5 | −1.66（violin 最突出）/ 3.53 / 4.05 | 分段落 expression：dark 主奏 +1.25 dB、counter −0.65、伴奏 −0.40；角色增益微调；lead presence 1.2；masking cut 2.8；角色感知侧链；动态 EQ；母带 280 Hz；expression ×1.22；tempo 对比 ×1.10 |
| 3 | 81.51 | ✓ | 94.5 | +1.38 / 3.69 / 4.87 | dark 仍弱：主奏 +1.25、counter −0.65、伴奏 −0.40；增益/侧链/动态 EQ 继续；expression/tempo 再加强 |
| 4 | 83.23 | ✓ | 94.5 | **+3.77 / 3.51 / 5.26** | dark 已转正：只做轻量主奏 +0.62、counter −0.45（不再压伴奏）；增益收敛；lead presence 1.6；masking cut 3.4；expression/tempo 再加强 |

各轮分项：主旋律 56.2 → 62.3 → 69.8 → **75.0**；频率 65.3 → 72.0 → 74.0 → **78.6**；动态 79.7 → 91.8 → 89.9 → **90.3**；自然度 95.4 → 100 → 98.5 → **100**；配器 69.1 → 73.9 → 71.5 → 71.6（分段落平衡与主旋律保护有真实权衡）；和声 88.2、结构 78.6、技术 100。

### 4.4 段落时间与速度图同步（新 critic 最终版）

- 最终 tempo map：68.9 → 75.3 → 93.7 → 135.6（0.18 s 延长音）→ 112.1 BPM；总时长 48.000 s。
- 段落起点由 tempo map 计算：0.0000 / **20.4699** / **35.5468 s**；与总谱 `start_s` 一致（`sections_synced=True`；最大误差 0.04 ms；`timeline.stale=False`）。
- 点击轨复测：21 个起音误差平均 **2.58 ms**、最大 **2.73 ms**；`duration=48.0000 s`。
- 旧成品：记录 0 / 19.4437 / 34.9291 s，速度图实际 0 / 20.7021 / 35.6840 s，过期 **1258.42 ms**（`stale=True`），已在新版中自动报告并可由 `tempo.sync_sections` 修复。

### 4.5 自然度与配置解耦验证（控制变量）

- 同一音频，保留 vs 去掉 `performance/acoustics/mix/room/humanize/expression` 声明（`test_evaluator_v21` 与 4 首验证曲）：
  - `naturalness` 分数完全相同（如 v2 91.7 → 91.7；v3 96.4 → 96.4；v4 100.0 → 100.0）；`dynamics` 完全相同；**总分相同**。
  - `feature_coverage` 明显变化（新 critic 94.5 → 42.5；验证曲同理）。
- 旧版控制的 52.9 分自然度摆动不再存在；旧成品自然度在 v2.1 下为 99.8（音频本身确实干净），但其配置覆盖率 94.5 只作为诊断展示，不再充当质量分。

### 4.6 角色感知侧链（顺带修复）

- `mixing.auto_sidechain` 在存在 `role_map` 时使用 `follow_roles=True`：按段落实际主奏（dark=violin、hopeful=flute、epic=violin+flute）生成侧链 key；critic 的显式侧链也改为 `source='auto', follow_roles=True`。
- `sidechain_env` 对静音 key 直接返回零压缩（旧版静音 key 会触发约 75% 深度压缩）。
- 单元验证：4 s 段主奏静音（counter 响亮）时伴奏衰减 0.00 dB；下一段主奏响亮时伴奏衰减约 1.05 dB；`report.sidechain[0].sections` 记录各段 key（violin → flute）。

---

## 5. 测试结果

环境：macOS，Python 3.12，NumPy；FluidSynth + VPO/VSCO/GeneralUser GS 本机可用。

| 测试集 | 结果 |
|---|---|
| skill 全套（无采样） | **78 tests OK**（3 skipped） |
| skill 全套（`DSH_TEST_LIBRARIES=1`） | **78 tests OK**（无 skip） |
| 仓库全套（无采样） | **73 tests OK**（3 skipped，见 §7 同步后实测） |
| 仓库全套（`DSH_TEST_LIBRARIES=1`） | **73 tests OK**（无 skip） |

新增/更新的测试：
- `test_evaluator_v21.py`（10 项）：按段落 role_map 选主奏；过期段落标记且按速度图评价；旧式无 `start_beat` 段落推断；配置解耦（自然度/动态/总分不变、覆盖率下降）；expression 声明不计分；变速后 sections 同步与时长；anti-gaming（配置不变性、音符/角色不改写、报告字段）；分段落增益局部性；3 种风格/长度一致性。
- `test_mixing.py` 新增角色感知侧链测试（静音主奏不压、活跃主奏才压；显式 follow_roles）。
- 原有 `test_critic.py`、`test_modern_pipeline.py`、`test_tempo.py`、`test_acoustics.py`、`test_performance_modern.py`、`test_compose.py`、`test_performance.py`、`test_sampler.py`、`test_studio.py` 全部保持通过。
- 旧作品/旧谱兼容性未受影响（本轮未改渲染旧路径；`dawn` 与既有作品 md5 校验仍由 `test_modern_pipeline` 覆盖）。

---

## 6. 局限与诚实说明

1. **新分数更低**：v2.1 对旧成品给出 81.77（旧报 86.59），新 critic 83.23。我们接受这一下降：旧分确实高估，尤其是 dark 段主奏清晰度被 counter-melody 掩盖、动态与结构用了过期段落。
2. **动态/自然度与配置解耦的代价**：旧引擎自然度从 45.5 升到 90.0（音频本身干净）；新引擎相对优势更多体现在动态（79.7 vs 42.6）、主旋律、频率冲突、覆盖率（93 vs 16）与工程指标上——这比「配置齐全就自然」更诚实。
3. **配器 vs 主旋律权衡**：新 critic 最佳解配器 71.6（低于旧成品 74.0），因为它在 dark 段压低伴奏、抬高主奏；换来主旋律 +14.2 分（20% 权重）。这是可听的取舍，不是纯分数优化。
4. **主旋律评价仍是启发式**：clarity 基于 lead 频带遮蔽与主奏/伴奏能量比；不同乐种（如无主奏的织体音乐）可能不适用；`lead_dominant` 只是声学突出度提示，不等于艺术判断。
5. **`feature_coverage` 不是质量分**：它只回答「用了多少现代功能」；权重 0，不参与总分。报告与 CLI 都明确标注。
6. **P2 未做**：本轮按「先修复再扩充」建议，没有开发能直接改写原创音符的作曲审查器；仅保留为下一阶段路线（见 §8）。当前 critic 仍只改演奏/混音/平衡/expression/tempo 参数与动态角色对应的分段平衡，不改音符与角色声明。
7. **旧演示目录未覆盖**：`music-engine-upgrade/0-…4-…` 保留旧评价器产物作为历史对照；新结果在 `music-engine-upgrade/evaluator-v21/`。
8. **单段落曲动态**：单段落时用 4 个等长窗口测对比度（v1 calm 分数因此从 70.56 修正为 76.56）；极短曲（<6 s）仍可能缺少对比度信息。

---

## 7. 文件与同步

- 修改：`scripts/music_critic.py`（评价器 v2.1、分段落主奏、配置解耦、段落同步、防刷分、分段落 balance、报告）、`scripts/mixing.py`（角色感知侧链、静音 key 修复、`auto_dynamic_eq` 接线）、`scripts/tempo.py`（`sync_sections`）。
- 新增测试：`scripts/tests/test_evaluator_v21.py`；更新 `test_mixing.py`。
- 报告：本文件 `EVALUATOR_FIX_REPORT.md`；旧 `UPGRADE_REPORT.md` 顶部已加修正说明；`README.md`、`SKILL.md` 已同步 v2.1 说明与测试数。
- 演示数据：`default-workspace/music-engine-upgrade/evaluator-v21/`
  - `comparison-v21.json`：全部 v2.1 对比数据、critic 轮次、anti-gaming、tempo 复测、4 首验证曲；
  - `2-new-baseline/`、`3-new-refine/`、`4-new-critic/`（当前引擎重渲染，含音乐、分轨、mix-report、evaluation）；
  - `old-variants/*-evaluation.json`：旧流程/旧引擎/旧成品在 v2.1 下的重评（音频在旧演示目录，未复制）；
  - `tempo-verification/`：最终速度图点击复测；
  - `validation/`：4 首多风格/长度验证曲（含 v2 的 2 轮 critic 输出）。
- 复现：`scripts/music_critic.py <score.json> <new-dir> --rounds 4`；旧谱也可直接运行（会先升级副本并在 `anti_gaming`/`diagnostics` 中报告配置与时间线）。

---

## 8. 下一步（P2 路线，未在本轮实施）

「能直接修改原创音符的作曲审查器」建议单独立项，设计要点：
1. **音符级问题检测**：动机/主题重复与变化不足、声部进行（平行五八度、隐伏、声部交叉）、和弦外音与不协和音程、反旋律/和声节奏冲突、句法与终止式、音域与可演奏性。
2. **可控改写算子**：动机倒影/移位/扩展、经过音与辅助音填充、反旋律对位生成、和弦重配、节奏细分/简化、重复段变奏；每次只动一小节/一个声部，保留可回滚 diff。
3. **音乐学约束 + A/B**：硬约束（调性/音域/和声功能/对位规则）+ 软打分（v2.1 音频/结构指标 + 规则代价），逐小节接受/回滚；限制改动比例与最大轮数。
4. **人机边界**：默认只在用户确认后改写音符；原文/原谱另存；报告每处音符改动与理由；不做「审美」宣称。

本轮未进入该阶段，先把评价器、防刷分、段落同步与多风格验证补齐。
