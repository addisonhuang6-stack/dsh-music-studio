> **Engine v2.3 / P2.1 更新（2026-12-26）**：本报告是 P2.0 的历史演示记录（`music-engine-upgrade/p2-composition-critic/` 保留未覆盖）。随后独立复测发现并修复了三个护栏问题——累计音频下降未回滚、音频评价异常仍接受修改、零编辑预算仍修改音符——并新增用户锁定（旋律/和弦/段落/乐器）与 `music_director.py`（Engine v2.3 多候选协同）。新行为、回归测试、真实采样验证与选择机制见 [`V23_REPORT.md`](V23_REPORT.md)；P2.1 下历史演示的护栏更严格，旧文件保留。

# P2 Composition Critic — 受控音符级修改报告

日期：2026-12-26
模块：`scripts/composition_critic.py`（新）+ `scripts/tests/test_composition_critic.py`（新）
前置：Engine v2.2（`bbfa27e`）已完成并验证；P2 在其后开发，不改动 v2.2 的身份/时长/DC 语义。
定位：`music_critic.py` 只能在**不改音符**的前提下调整演奏与混音参数；P2 Composition Critic 则直接审查**原创总谱**，并在严格护栏下做**受控的音符级修改**，重点解决旋律、和声、主题发展与音乐叙事。

> 所有分数均为**启发式乐理/作曲统计指标**（音程、和弦、声部进行、主题轮廓、段落能量等），不是真人审美判断，也不代表作品的艺术价值；必须结合试听。原谱与历史版本永不覆盖，所有修改写入新目录并附 before/after 与理由。

---

## 1. 它解决什么问题（与 audio critic 的分工）

| | `music_critic.py`（Engine v2.2） | `composition_critic.py`（P2） |
|---|---|---|
| 输入 | 总谱 + 已渲染音频 | 原创总谱（音符号） |
| 能改 | 增益、分段落 expression、tempo map 动态、EQ/动态 EQ/侧链/母带/宽度/限幅等参数 | **仅音符事件**：音高、时值、力度、少量增删音（经过/辅助音、终止低音/和弦音、高潮重音/八度加厚） |
| 不能改 | 音符、角色/role_map | 乐器/轨道/角色/role_map/lead_intent、速度图、段落、时长、混音、expression、track_id |
| 指标 | 音频 8 项技术指标（主旋律清晰度、和声、配器、动态、自然度、频率冲突、结构、技术） | 作曲 5 项：旋律 25%、和声 25%、主题发展 20%、音乐叙事 20%、谱面工艺 10% |
| 迭代 | 最多 4 轮；用音频指标 A/B | 最多 6 轮（默认 3–4）；用**作曲指标**贪心 A/B；音频仅作护栏与参考 |
| 风险控制 | 防刷分影子评估、音符/角色不变校验 | 只改音符校验、编辑预算、每小节上限、音域/重叠/时长覆盖/audit 校验、原谱只读、note diff、`--plan-only` |

**为什么需要 P2**：v2.2 的音频指标很擅长发现「主奏被埋、低频糊、动态平」等演奏/混音问题，但无法修正「旋律大跳太多、强拍和弦外音不解决、终止式弱、后续段落没有主题召回、完全重复、段落能量曲线平」等**作曲层面**的问题。P2 把这些转成可解释的统计，并用受控算子逐项修正。

---

## 2. 分析模型（透明、可复现）

`analyze_composition(score)` 输出总分、5 个子分、原始指标、调性/和弦/段落/主奏、问题清单。所有判断按 v2.2 的 **track_id / 1 基轨道索引**识别主奏与轨道，不使用乐器名。

### 2.1 旋律（25%）

- 测度：级进比例（1–2 半音）、大跳比例（>7 半音）、超宽跳（>12）、同音重复、音域与越界、强拍和弦音比例、强拍/长时值和弦外音（NCT）解决率、乐句/终止落音合规则。
- 子分：`0.22 stepwise + 0.16 leaps + 0.10 repeats + 0.10 range + 0.16 strong_chord + 0.14 nct + 0.12 cadence`。
- NCT：强拍（每小节 1/3 拍）或时值 ≥0.75 拍、且不属于当前估算和弦的音；若前后级进连接和弦音（经过/辅助音）则视为合理；否则要求下一音级进解决到和弦音。

### 2.2 和声（25%）

- 调性：Krumhansl–Schmuckler 大/小调相关（按音符时值×力度加权）。
- 和弦：按小节由低音轨根音 + 调内三和弦估算（`i/ii°/III/iv/v/VI/VII` 或 `I/ii/iii/IV/V/vi/vii°`），无低音时用音级直方图匹配；输出每小节和弦名、级数、低音。
- 测度：伴奏和弦音吻合度（按时值）、不协和采样（0.25 拍网格上跨轨小 2 度/三全音加权占比）、平行五/八度（独立单音声部间的连续纯五/纯八同向进行；排除齐奏/八度叠加、拨弦/键盘琶音、打击乐、低音加倍；含复音程）、和声进行变化、终止式（末小节主和弦 + 终段 V/IV→I 或 i、非终段主/属结束）。
- 子分：`0.26 chord_fit + 0.24 dissonance + 0.18 parallels + 0.16 progression + 0.16 cadence`。

### 2.3 主题发展（20%）

- 主主题：首段主奏前 2 小节（8 拍）的音符轮廓 + 节奏。
- 召回相似度：后续段落主奏前 2 小节与主主题的音程轮廓（同向且差 ≤2 半音记匹配）0.72 + 节奏分布相似 0.28；取各段均值。
- 重复控制：主奏 2 小节乐句的完全重复比例；全曲小节签名（含所有轨道、track_id）完全重复比例；过高则罚（保留适度重复）。
- 段落对比：各段力度/密度/音区/活跃轨数/和声根音数特征的相邻段距离。
- 子分：`0.45 recall + 0.25 repetition + 0.30 contrast`。

### 2.4 音乐叙事（20%）

- 段落能量 `E = 0.25·平均力度 + 0.25·事件密度 + 0.15·平均音区 + 0.15·活跃轨占比 + 0.10·起音密度 + 0.10·速度`（单段时按小节窗计算）。
- 能量对比、高潮位置（≥3 段时落在最后/倒数第二段得满分）、结尾能量/峰值、结尾收束（末小节主和弦、主奏落主和弦音、低音主音、末音延续/覆盖）、力度层次（各轨 p90−p10 力度差）。
- 子分：`0.30 contrast + 0.25 climax + 0.20 ending + 0.15 resolution + 0.10 velocity spread`。

### 2.5 谱面工艺（10%）

音域（越界数）、同音重叠、时长/主奏/低音覆盖、audit 警告；当前总谱若非 0 越界/0 重叠/覆盖完整，本项 =100。

---

## 3. 受控音符算子（9 个）

每个算子只改音符事件，并在 `edits[]` 记录 `op / track_id / 1 基轨道索引 / instrument / beat / before / after / reason`。

| 算子 | 作用 | 目标问题 | 控制 |
|---|---|---|---|
| `strengthen_cadence` | 终段末小节低音+伴奏落到主和弦（低音必须主音根音）；终段倒数小节低音改为属（V）作进入；非终段末小节改为属半终止 | 终止式和声弱 | 先终段，再倒数小节（仅低音），再非终段；每小节事件上限；只改和声/低音轨；避开同轨正在发声的音 |
| `phrase_cadence` | 各段末主奏落音改到本地和弦/主和弦音；终段末音延长到全曲结束 | 乐句收束不在地和弦/主音 | 每段最多一个落音；终段优先 |
| `fix_parallels` | 对独立声部的平行五/八度，移动非主奏/非低音优先的那一声部到和弦音（避开与对位声部成 0/7/12 半音及交叉） | 平行五/八度 | 每轨每小节 ≤2；跳过和弦事件；跳过齐奏/叠加/琶音/打击乐 |
| `fix_non_chord_tones` | 强拍/长时值和弦外音移到最近和弦音（若已被级进解决/经过辅助音则跳过） | 强拍和弦音低、NCT 不解决 | 每轨每小节 ≤2；先检查是否已解决/经过；移动 ≤4 半音 |
| `fix_large_leaps` | 把 >7 半音的旋律跳进收窄到 2–7 半音、保持方向、优先和弦音 | 旋律大跳 | 每轨每小节 ≤2；保持上行/下行方向 |
| `recall_motif` | 对召回最弱的后续段落，将其主奏前 2 小节改为首段动机轮廓（移调到本地和弦根音，保持原节奏） | 主题召回弱 | 每轮仅选最弱一段；起始音选原乐句音区附近、整句在音域内；多主奏轨同改以保持齐奏 |
| `vary_repetition` | 找到完全重复的 2 小节主奏乐句，仅变化**后一次**的末音为和弦音（保留动机轮廓） | 完全重复乐句 | 每轮最多 1 句；第一次出现不动 |
| `add_passing_tones` | 将 ≥1.2 拍的长音拆分为「原音 + 级进经过/辅助音」 | 级进少、节奏/旋律单调 | 每轨每小节 ≤1；级进 1–2 半音且在调/和弦内；保持原结束点 |
| `shape_energy` | 终段力度提升（≤1.24×，封顶 1.0）、安静非终段略降（0.86×）、终段强拍/末小节加打击乐重音、终段已接近峰值时加 3 个主奏八度加厚 | 高潮不在终段、能量对比弱、结尾轻 | 仅在需要时启用；非终段降力度仅当终段已接近峰值；新增重音/八度音受每轮预算；不改音高走向 |

**未做（明确边界）**：不改调性/拍号/速度图/段落结构/编制；不生成新声部轨；不做自由即兴式重写；不做自动转调、配器替换或和弦重配（reharmonization 仅限终止式/低声部目标和弦音）；不声称审美最优。

---

## 4. 控制与安全（“受控”如何落实）

1. **原谱只读**：输入总谱只读；输出必须是新目录（已存在则报错）；`input-score.json` 为原始快照，`score.json` 为修改后总谱。
2. **只改音符**：校验器逐项比较每个 track 的非事件字段与所有 score 级字段（乐器、轨道数、track_id、role、role_map、lead_intent、gain/pan/expression、tempo_map/holds、sections、duration_s、mix/acoustics/performance 等），任何非音符改动直接拒绝。
3. **事件合法性**：起止 ≥0、时值 >0、音高 0–127 且在乐器建议音域内、力度 0–1、每轨按 start 排序、同音不重叠。
4. **时长覆盖不被缩短**：修改后事件末尾 ≥ 原事件末尾 −0.05 拍（避免静音尾巴变化）；渲染时长仍按 v2.2 三方时长验证。
5. **audit 不新增警告**：`refine.audit` 警告数不得增加。
6. **编辑预算**：默认 ≤ 原始事件数的 20%（`--max-edit-fraction` 可调）；预算按 `edits[]` 日志计数，diff 改动事件数另受 3× 上界约束；每算子/每小节有额外上限。
7. **贪心 A/B**：每轮按算子顺序在候选副本上试改；只有当**作曲总分提高 ≥0.05** 且通过全部护栏时才接受；否则丢弃；因此得分单调不降。
8. **音频护栏**：若渲染，每轮用 `music_critic` v2.2 评估同一音频；若音频总分比上一版下降 >3.0，则**整轮回滚**；音频只作护栏与报告参考，不参与音符级接受。
9. **Diff 与日志**：`edits[]` 记录语义 before/after；`notes-diff.json` 记录逐轨事件差集（removed/added/changed 计数）；报告列出修改表（最多 60 行，完整见 JSON）。
10. **`--plan-only`**：仅分析并输出计划（`plan.json`、报告、分析），不写 `score.json`、不渲染、不改音符。
11. **确定性**：相同输入与参数产生相同总分与编辑数（测试覆盖）。

---

## 5. 演示结果

演示目录：`default-workspace/music-engine-upgrade/p2-composition-critic/`（历史 `v2.2/`、`evaluator-v21/` 等均未覆盖）。

### 5.1 原始 48 秒演示曲（`demo-48s/`，输入 `demo-modern-score.json`）

- 原曲：9 轨、3 段（dark → hopeful → epic）、414 个音符事件、48 s；`engine=auto` 采样渲染。
- 运行：`--rounds 4 --max-edit-fraction 0.25`，音频护栏开启。

| 指标 | 修改前 | 修改后 | 变化 |
|---|---:|---:|---:|
| **作曲总分** | **70.22** | **86.02** | **+15.80** |
| 旋律（25%） | 63.3 | 80.4 | +17.1 |
| 和声（25%） | 69.9 | 95.9 | +26.0 |
| 主题发展（20%） | 54.4 | 80.3 | +25.9 |
| 音乐叙事（20%） | 80.2 | 79.4 | −0.8 |
| 谱面工艺（10%） | 100.0 | 100.0 | 0 |

关键原始指标：

| 指标 | 前 | 后 |
|---|---:|---:|
| 级进比例 | 29% | 37% |
| 大跳（>7 半音）比例 | 5.6% | 4.0% |
| 强拍和弦音比例 | 70% | 90% |
| 强拍/长时值和弦外音解决率 | 21% | 100% |
| 乐句终止落音合规 | False | True |
| 伴奏和弦音吻合度 | 100% | 96% |
| 平行五/八度（处） | 64 / 4 | 0 / 0 |
| 和声终止评分 | 50 | 100 |
| 主题召回相似度 | 0.31 | 0.76 |
| 完全重复小节比例 | 4.8% | 0% |
| 段落能量对比 | 0.126 | 0.117 |
| 结尾收束评分 | 100 | 100 |

逐轮（得分单调）：

| 轮 | 作曲总分 | 本轮修改 | 接受算子 | 音频总分（参考） |
|---:|---:|---:|---|---:|
| 1 | 78.52 | 45 | strengthen_cadence, fix_parallels, fix_non_chord_tones, fix_large_leaps, recall_motif | 75.84 |
| 2 | 84.61 | 29 | fix_parallels, fix_non_chord_tones, recall_motif, add_passing_tones | 76.26 |
| 3 | 86.02 | 20 | fix_non_chord_tones, shape_energy | 77.06 |

- 共 **94 处**修改（预算 104），改动事件 149（含拆分/新增导致的 removed+added）；**0 越界、0 重叠、0 audit 警告**；全部结构字段不变。
- 修改分布：`fix_non_chord_tones 30`、`recall_motif 18`、`fix_parallels 12`、`shape_energy 10`、`add_passing_tones 9`、`strengthen_cadence 8`、`fix_large_leaps 7`。
- 示例：
  - `fix_large_leaps` violin track-1 beat 4：`72→60`（−12）改为 `72→65`（−7），F 和弦内；
  - `fix_non_chord_tones` violin track-1 beat 2：F→E（Am 和弦音）；
  - `fix_parallels` contrabass track-7 beat 8：P8 与 violin 平行，低音改到和弦音 41→45；
  - `strengthen_cadence` contrabass beat 24：dark 段末改 E 属半终止；和声/低音轨同步改 E–G#–B；
  - `recall_motif` violin beat 56：epic 段首句改为动机轮廓（本地根音 F）。
- **音频参考**：`music_critic` v2.2 总分 **75.36 → 77.06**（+1.70），护栏通过；音频分不参与接受判定。
- 修改后仍存在：级进比例 37%（偏低）、段落能量对比 0.117、段落材料对比 34；报告如实列出，不强行刷到满分。

### 5.2 双小提琴/双大提琴 24 秒作品（`duplicate-voices/`，输入 `v2.2/duplicate-voices/score.json`）

- 7 轨、3 段、143 事件；两条 `violin`（`vln-1`/`vln-2`）轮流主奏并在终段齐奏，两条 `cello`（`vc-1` 和声、`vc-2` 低音）。
- 运行：`--rounds 4 --max-edit-fraction 0.35`。

| 指标 | 修改前 | 修改后 | 变化 |
|---|---:|---:|---:|
| **作曲总分** | **70.62** | **80.44** | **+9.82** |
| 旋律 | 80.4 | 86.2 | +5.8 |
| 和声 | 59.6 | 68.9 | +9.3 |
| 主题发展 | 67.5 | 80.1 | +12.6 |
| 音乐叙事 | 60.6 | 78.2 | +17.6 |
| 谱面工艺 | 100.0 | 100.0 | 0 |

关键原始指标（前 → 后）：乐句终止合规 `False→True`；和声终止 `25→100`；结尾收束 `25→100`；主题召回 `0.53→0.81`；力度层次 `0.073→0.132`；段落能量对比 `0.095→0.117`；强拍和弦音 `62%→54%`（下降）、平行五/八度 `1/12→1/14`（上升，见局限）。

- 44 处修改（预算 50），改动事件 60；0 越界/0 重叠/0 audit 警告；**track_id 全程保留**（`vln-1, vln-2, vc-1, vc-2, fl-1, cb-1, tp-1`）。
- 逐轮：79.22 → 79.42 → 80.30 → 80.44；后三轮均由 `shape_energy` 推进（终段八度加厚/重音）。
- 身份相关示例：`strengthen_cadence` 修改 `vc-2`（cello 低音）与 `vc-1`（cello 和声）分别处理同名乐器；`recall_motif` 改 `vln-1` 的 epic 段首句；`phrase_cadence` 把 `vln-1` 末音 D→C。
- **音频参考**：75.38 → 74.00（−1.38，护栏通过但变差）；报告明确标注：音符级修改不保证音频分提高；若需音色/混音更佳，可再运行 `music_critic` 或从 refine 后版本出发。
- 修改后仍存在：平行五/八度 1/14（`shape_energy` 的八度加厚引入了新的平行八度）、强拍和弦音 54%、NCT 解决率 50%、能量对比 0.117。

### 5.3 Plan-only（`plan-only-48s/`）

对原始 48 s 总谱仅分析：`70.22` 分；计划算子：`strengthen_cadence, phrase_cadence, fix_parallels, fix_non_chord_tones, fix_large_leaps, recall_motif, add_passing_tones, shape_energy`；输出 `plan.json`、`composition-analysis.json`、报告；无 `score.json`、无音频、原谱未改。

---

## 6. 测试

新增 `scripts/tests/test_composition_critic.py`（12 项）：

| 测试 | 覆盖 |
|---|---|
| `test_key_chords_sections_and_metric_shape` | 调性/和弦/段落/主奏分析、子分范围、coverage/craft |
| `test_duplicate_instruments_use_track_id_for_lead_identity` | 两条同名 violin 的主副交换：主奏身份按 track_id/index；算子按 id 改；轨道身份保留 |
| `test_cadence_operators_strengthen_section_and_final_cadences` | 终段主和弦/主音低音/主奏落音；非终段属半终止；resolution=100；得分提高 |
| `test_parallel_fifths_detected_and_fixed` | 连续平行五度检出、按非主奏声部修正、平行数下降、首音不动、和声分提高 |
| `test_non_chord_tone_and_large_leap_operators` | 强拍长 NCT → 和弦音；12 半音大跳 → ≤7、保持方向 |
| `test_recall_motif_in_register_and_vary_exact_repetition` | 召回相似度提高、音区不塌陷、首段不动；重复乐句仅变后一次、重复率下降 |
| `test_add_passing_tones_and_shape_energy` | 长音拆分加级进音、事件数 +1、总时值保持；终段能量/力度上升、重音加入 |
| `test_guardrails_reject_structural_note_and_budget_violations` | 乐器/角色/速度/段落改动、越界、重叠、覆盖缩短、超预算均被拒 |
| `test_critique_loop_outputs_source_untouched_budget_and_diff` | 原文件字节不变；新目录输出完整；仅音符变；预算上限；贪心单调；diff 一致；禁止覆盖输出目录；小预算生效 |
| `test_plan_only_dry_run_and_determinism` | plan-only 不写 score/音频；分析正确；确定性 |
| `test_critique_with_audio_render_guard_and_three_way_duration` | 音频渲染、audio-evaluation、mix-report；音频护栏；v2.2 三方时长（target/tempo/WAV=8.0）；track_id 保留；报告含音频参考 |
| `test_cli_smoke` | CLI `--no-render --rounds 1` 正常产出 |

全套测试（P2 完成后）：

| 测试集 | 结果 |
|---|---|
| skill 全套（无采样） | **Ran 103 tests — OK (skipped=3)** |
| skill 全套（`DSH_TEST_LIBRARIES=1`） | **Ran 103 tests — OK** |
| 仓库全套（无采样） | **Ran 98 tests — OK (skipped=3)** |
| 仓库全套（`DSH_TEST_LIBRARIES=1`） | **Ran 98 tests — OK** |

此前 v2.2 的 91/86 项测试全部保留并通过；P2 新增 12 项（skill 103 = 91+12；repo 98 = 86+12）。

---

## 7. 文件、命令与复现

新增：
- `scripts/composition_critic.py`（分析 + 9 算子 + 护栏 + 贪心循环 + 报告 + CLI）
- `scripts/tests/test_composition_critic.py`
- `P2_COMPOSITION_CRITIC_REPORT.md`

修改：
- `README.md` / `SKILL.md`（仓库与 skill）、`V22_REPORT.md`（补 P2 衔接）、`UPGRADE_REPORT.md` 等文档与测试计数。

演示：`default-workspace/music-engine-upgrade/p2-composition-critic/`
- `demo-48s/`：`input-score.json`、`score.json`、`music.wav` + stems、`mix-report.json`、`audio-evaluation.json`、`notes-diff.json`、`composition-analysis.json`、`rounds/round-1..3.json`、`composition-critic-report.md`、`summary.json`
- `duplicate-voices/`：同上（4 轮）
- `plan-only-48s/`：`plan.json`、`composition-analysis.json`、`composition-critic-report.md`

CLI：
```sh
# 受控修改（默认渲染 + 音频护栏；输出到新目录；原谱只读）
python3 scripts/composition_critic.py input-score.json out-dir --rounds 4 --max-edit-fraction 0.25

# 仅审阅/计划（不改音符、不渲染）
python3 scripts/composition_critic.py input-score.json plan-dir --plan-only

# 只做音符级（跳过音频渲染/护栏，更快）
python3 scripts/composition_critic.py input-score.json out-dir --no-render --rounds 3
```

Python API：`composition_critic.critique_composition(score, out, rounds=3, max_edit_fraction=0.2, render_audio=True, dry_run=False, engine=None, verbose=False)`、`analyze_composition(score)`。

---

## 8. 局限与诚实声明

1. **启发式而非审美**：所有指标都是可解释的统计；「分数提高」不等于「更好听/更有艺术性」。本报告不声称达到人类作曲水平。
2. **音频分可能下降**：音符级目标（如解决和弦外音、终止式、主题召回）与音频 8 项指标并不完全一致；duplicate-voices 演示音频 75.38→74.00（护栏阈值 −3.0 内）。若以音色/混音为先，可把 P2 与 `music_critic` 串联，或从 refine 后版本出发。
3. **和声/调性估计简单**：调性用 Krumhansl 相关，关系大/小调可能歧义（如 C 大调 vs A 小调）；和弦按低音根音 + 调内三和弦估算；不识别七和弦、离调、转调、挂留/延留音、副属和弦。
4. **节奏/拍号**：小节按 4 拍（4/4）划分；不支持 3/4、6/8、自由节奏；不修改节奏型（除长音拆分/八度加厚/重音）。
5. **平行五/八度检测是启发式**：只看独立单音声部；排除齐奏/叠加、琶音/键盘/拨弦、打击乐、低音加倍；含复音程；不跟踪声部交叉与隐伏五/八度；`shape_energy` 的八度加厚可能引入新平行（duplicate-voices 中 12→14），需下一轮修复或人工审阅。
6. **贪心局部最优**：算子顺序与每轮预算会影响结果；不同顺序可能得到更高/更低分数（本报告如实记录本次参数）；多轮最多 6 轮（默认 3–4）。
7. **主题「相似」是音程/节奏轮廓**：不识别和声化变奏、倒影/逆行等高级发展；`recall_motif` 按移调轮廓改写首句；`vary_repetition` 只变末音，变化幅度有限。
8. **调性/风格固定**：不转调、不改拍号、不换编制、不生成新轨；`strengthen_cadence` 以当前估算主调的主/属为终止目标，若作品本意是开放/非主调终止，会与其美学意图冲突——可用 `--plan-only` 先审阅。
9. **音频护栏阈值 3.0 为工程选择**：不是听感保证；音频评价本身也是启发式。
10. **后续 P3 方向**：更丰富的和声/节奏算子（七和弦、经过和弦、切分/弱起）、风格条件化的叙事目标、P2→audio critic 串联、人工 A/B 听测与 MIDI 导出。

---

## 9. 结论

P2 Composition Critic 已实现并验证「**对原创总谱做受控的音符级修改**」：它把旋律、和声、主题发展与音乐叙事问题转成透明指标，用 9 个可审计算子做小步贪心修改，以编辑预算、结构/音域/重叠/时长/audit 校验、原谱只读、note diff 与音频护栏保证可控；在原始 48 s 演示曲上作曲总分 70.22→86.02（+15.80，94 处修改，音频参考 75.36→77.06），在双小提琴/双大提琴作品上 70.62→80.44（+9.82，44 处修改，身份/track_id 全程保持）。局限（音频分未必升高、和声/拍号简化、贪心局部最优、非审美判断）已如实列出。下一步可将其与 audio critic 串联或引入人工听测。
