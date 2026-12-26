# Engine v2.3 — 护栏修复 + Music Director 报告

日期：2026-12-26
发布：**Engine v2.3**（Director 1.0 / P2 Composition Critic p2.1 / music_critic Engine v2.2 / evaluator 2.1+）
模块：`composition_critic.py`（护栏修复 + 锁定）、`music_director.py`（新增）、测试、真实采样验证、文档。
原则：保留全部历史版本与旧测试；旧演示（v2.0/v2.1/v2.2/`p2-composition-critic/`）不覆盖；新结果写入 `music-engine-upgrade/v2.3/`。

> 所有分数仍是**启发式指标**（作曲统计、音频技术指标、需求符合度、意图保留度），不是真人审美判断。Engine v2.3 合并两个评价器是为了在多目标之间做**可解释的选择与硬约束**，不是宣称自动达到人类作曲/混音水平。

---

## 1. 本轮三个护栏问题的修复（P2.1）

### 1.1 P0：累计音频下降可能突破护栏

**旧行为**：每轮只与上一轮比较（`audio_round < prev - 3`）；最终虽然记录 `audio_guard_ok=False`，**仍写出修改后的 `score.json`/音频**。因此 80 → 78 → 76 两轮都被接受，累计下降 4 分，74 处修改被交付。

**修复**（`composition_critic.py`）：
- 新增 `_check_audio_guard(audio_total, baseline_total, prev_total, max_round_drop, max_total_drop)`：同时检查
  - **单轮下降**：`prev_total − audio_total ≤ max_round_audio_drop`（默认 3.0，可调 `--max-audio-drop-per-round`）；
  - **累计下降**：`baseline_total − audio_total ≤ max_total_audio_drop`（默认 3.0，可调 `--max-audio-drop-total`）。
- 任何一轮违反 → **整轮回滚**（恢复轮前 score/analysis/edits），记录 `rejected_rounds` 与 `rejected` 原因，停止后续轮次（不跳过该轮继续用后续轮“洗白”）。
- 维护 `verified` 快照：只有通过全部护栏的轮次才更新；最终交付只能来自 `verified`（或原始版本）。`audio_guard_ok=True` 仅当交付版本的音频确实被评估且通过。
- `audio-evaluation.json` 记录 `guard`：每轮 trace、拒绝轮、累计/单轮上限、交付轮次、回退原因；报告新增「交付与音频护栏」章节。
- 若最终回滚到原始版本：`delivery.status = "original-fallback"`，`edits=0`，`score.json` 为原始谱，`diff=0`。

**实测（真实 48 s 总谱 + 模拟音频评价 80 → 78 → 76；`v2.3/guard-simulations/cumulative-80-78-76/`）**：

| 轮 | 作曲分 | 音频 | 行为 |
|---|---:|---:|---|
| 原始 | 70.22 | 80 | 基线（verified round 0） |
| 1 | 78.52 | 78 | 单轮 −2 ≤3、累计 −2 ≤3 → **接受**，45 处修改（verified round 1） |
| 2 | 84.61 | 76 | 单轮 −2 ≤3，但**累计 −4 > 3** → **拒绝**，回滚到第 1 轮；记录 `cumulative audio drop 4.00 > 3.00 (vs original)` |

结果：交付第 1 轮（45 处修改，音频 78，累计下降 2.0），`audio_guard_ok=true`，`delivered_round=1`；**不再交付第 2 轮 74 处修改/累计下降 4 分的版本**。单轮下降 4 分（80→76）的模拟（`per-round-80-76/`）→ 第 1 轮即拒绝，回滚原始版本、0 处修改、音频 80。测试：`test_cumulative_audio_drop_rolls_back_to_last_verified_round`、`test_per_round_audio_drop_rejects_single_large_drop`。

### 1.2 P0：音频评价异常时仍接受修改

**旧行为**：`try: audio_round = _audio_eval(...) except: audio_round = None`；异常被吞掉后仍把该轮修改视为接受，最终检查失败也照样输出修改谱。

**修复**：
- 每轮音频评价异常 → 立即 **拒绝本轮、回滚到轮前、停止**，记录 `exceptions=[{round, error}]`、`rejected_rounds` 与 `rejected="audio evaluation failed: ..."`；交付**最后一个通过验证的版本**（可能为原始或此前已通过轮次）。
- 基线音频评价异常 → 无法建立护栏，**不接受任何音符修改**、交付原始版本；`audio_guard_ok=false`、`ok=false`、`audio_guard.baseline_error` 记录异常，报告明确标出「基线音频评价失败」。
- 若基线通过、某轮异常、此前有已通过轮次 → 交付此前 verified 轮次（`delivery.status="revised"`，`delivered_round=k`），`fallback_reason` 写明“kept last audio-verified round k; rejected round …”。
- `audio_guard.evaluation_failed` / `fallback` 显式标记，便于程序与人工识别。

**实测（真实 48 s 总谱 + 模拟异常）**：

| 场景 | 结果 |
|---|---|
| 基线 80；第 1 轮评价抛 `RuntimeError('simulated evaluator outage')` | **0 处修改**；交付原始谱；音频 80→80；`delivery.status=original-fallback`；`exceptions=[{round:1, error:"RuntimeError: simulated evaluator outage"}]`；失败轮记为 rejected；`ok=true`（交付版本已通过基线验证） |
| 基线 80；第 1 轮 78 通过；第 2 轮抛 `ValueError('simulated crash round 2')` | 交付第 1 轮（通过验证的 45 处修改，音频 78）；第 2 轮被拒且修改不回滚到输出；`fallback_reason` 记录 “kept last audio-verified round 1; rejected round 2: ...”；`exceptions` 记录异常 |
| 基线评价直接抛 `RuntimeError('baseline evaluator down')` | **0 处修改**；`ok=false`、`audio_guard_ok=false`；`baseline_error` 记录；不声称交付可用版本（仅保留原始谱与候选记录） |

测试：`test_audio_eval_exception_rejects_round_and_keeps_verified_version`（覆盖以上三种场景）。

### 1.3 P1：零编辑预算仍然会修改音符

**旧行为**：`max_edits = max(1, round(max_edit_fraction * events))`，即使用户设 0 也强制允许 1 次修改。

**修复**：
- `max_edit_fraction` 必须为 `[0, 1]` 数值，否则 `ValueError`（不做静默截断/强制）；
- `max_edits = floor(max_edit_fraction * orig_event_count)`（加 1e-9 防浮点误差）；**0 → 0**，不再有隐含最小值；
- 预算为 0 时算子循环立即停止；输出原始谱、`edits=0`、`notes-diff` 零改动；`delivery.status="original"`。
- 同样修复了极小预算（如 34 事件 × 0.01 → 0 修改）。

**实测**：
- 三份真实总谱：48 s 交响（414 事件）、24 s 双小提琴/大提琴（143 事件）、24 s 室内乐（141 事件），`--max-edit-fraction 0` → 三份全部 **0 处修改、事件逐项完全相同**、`max_edits=0`、交付原始；结果在 `v2.3/guard-simulations/zero-*` 与 `validation-summary.json`。
- 单测：`test_zero_edit_budget_never_edits`、`test_zero_budget_cli_multiple_scores`（3 份不同总谱走 CLI，`--no-render --max-edit-fraction 0`）；`-0.01/1.01/2.0` 抛 `ValueError`；0.01 在 34 事件上仍为 0 修改；开启音频护栏时零预算也 0 修改。

### 1.4 新增：用户锁定（为 Director 与独立使用）

`composition_critic.py` 新增锁定参数/CLI：
- `--lock-melody TRACK...`：锁定指定旋律轨（track_id 或 1 基索引）→ 算子跳过 + 校验该轨事件完全不变；
- `--lock-chords`：锁定每小节和弦进行（根音 + 三和弦音级）→ 跳过终止式/和声编辑；校验每小节和弦根音与三和弦不变；
- `--lock-sections NAME...`：锁定指定段落（名称或 1 基索引）→ 段内音符不编辑、段落结构不变；对 Audio Critic 还要求速度图不变（否则优化候选判为不合格）；
- `--lock-instruments [NAME...]`：锁定编制（无参数=锁定当前编制；给列表=要求精确匹配）。

锁定在 P2 算子层跳过并在 `_validate_candidate` 中强制；Director 在原始候选、P2 候选、Audio Critic 候选上再次用 `lock_violations` 验证（含锁定段落的 tempo map / 段落结构），任何违规 → 候选不合格。未知轨道/段落引用直接 `ValueError`，不会静默失效。锁定旋律/和弦时 brief 模式只从规范原始版本派生候选。测试：`test_locks_are_enforced_by_operators_and_validation`、`test_director_locks_and_ineligible_candidates_never_delivered`；真实锁定验证见 §4.2 Piece D。

---

## 2. Engine v2.3 Music Director（`music_director.py`）

### 2.1 目标与流程

```
用户需求（brief 或原谱）
        ↓
多候选原创总谱（brief：不同 seed；原谱：同一原谱 + 不同 P2 编辑预算）
        ↓
Composition Critic（p2.1：音符级审查；受控、可回滚、可锁定）
        ↓
演奏/采样渲染（真实采样库 auto / 指定 engine）
        ↓
Music Critic（Engine v2.2：混音、动态、清晰度优化；不改音符/角色）
        ↓
四维评价 + 硬性约束 + 最佳版本选择
        ↓
best/（合格候选中的最高综合分）；original/ 永久保留；全部不合格 → 不交付
```

每个候选保存：`original-score.json`（其来源原始版本）、`score.json`（最终）、`composition/`（P2 全部产物）、`audio/`（WAV/分轨/mix-report；优化候选含 `critic.json`/`critic-report.md`）、`notes-diff.json`、`audio-evaluation.json`、`evaluation.json`。

### 2.2 多候选生成

| 输入模式 | 原始版本 | 候选 |
|---|---|---|
| `--brief`（+ `--candidates N`） | 每个 seed 生成一份原创总谱，**均为永久原始候选**；seed=0 为规范原始版本（复制到 `original/`） | 每个原始版本 → P2 音符审查（`reviewed-<tag>-bXX`）→ Audio Critic 优化（`optimized-<tag>-bXX`） |
| `--score`（已原创总谱） | 输入总谱为唯一原始版本（`original-input`），永不覆盖 | 每个 `--candidate-budgets`（默认 0.15、0.25）→ reviewed + optimized；原谱永久候选始终参与选择 |

- 多 seed：同一 brief/情绪/编制/时长下生成不同旋律与和声的原创总谱，避免只在一个原始构图上优化；所有原始版本都保留（`candidates/original-*/original-score.json`；规范版本 `original/`）。
- 候选若 P2 0 编辑或失败：不生成 reviewed/optimized，记录在 `skipped`；原始候选仍在。
- 运行参数：`--p2-rounds`（默认 3）、`--audio-rounds`（默认 2，最多 4）、`--candidate-budgets`、`--max-edit-fraction`（brief 默认 0.2）。

### 2.3 综合评价（权重按用户建议）

| 维度 | 权重 | 定义 |
|---|---:|---|
| 作曲质量 | **40%** | `composition_critic.analyze_composition(候选总谱).total`（旋律 25/和声 25/主题 20/叙事 20/工艺 10） |
| 音频质量 | **35%** | `music_critic.evaluate(候选实际渲染).total`（8 项音频技术指标） |
| 用户需求符合度 | **15%** | 时长（20%）、编制（25%）、情绪/能量弧（25%，顺序一致性+目标能量接近度 + 段落名匹配）、速度（15%，按情绪目标 BPM）、调式（10%，小调/大调情绪）、brief 关键词（5%） |
| 原始创作意图保留 | **10%** | 相对候选来源原始总谱：主奏首句轮廓 35%、和声计划 20%、编制/角色 20%、速度图/段落结构 15%、音符保留率 10%；原始候选 = 100 |

`composite = 0.40·composition + 0.35·audio + 0.15·compliance + 0.10·intent`（保留 2 位小数）。

**设计说明**：
- 多 seed 的 brief 模式下，每个候选的「意图保留」相对其**自身来源原始版本**计算（每个原始版本均为永久候选）；跨 seed 的优劣由作曲/音频/需求符合度决定。
- 优化候选（Audio Critic）不改音符，但可能调整速度图/expression；速度图变化会降低「速度/段落结构」意图分（从而降低总意图分），这是有意的权衡：修改原始速度走向也是一种创作意图改动。
- 权重固定为建议值（40/35/15/10），写入 `director.json` 与报告；不通过改权重来隐藏单维退化。

### 2.4 硬性约束（独立于综合分）

候选必须全部满足才 `eligible=true`；**不合格候选绝不进入默认交付**：

1. **P2 护栏**：`structure_ok`、`events_ok`、`P2 ok=true`（仅音符改动、音域/重叠/时长/audit、编辑预算）。
2. **锁定**：所有用户锁定项不变（含锁定段落时 tempo map 与段落结构不变）。
3. **音频评价**：必须有完整音频评价（渲染/评价失败 → 不合格）；三方时长通过（目标/速度图/WAV）；优化候选的 Audio Critic anti-gaming `notes_unchanged`/`roles_unchanged`/`duration_ok` 必须为真。
4. **音频不得严重回退**：`candidate_audio ≥ source_original_audio − max_audio_drop_total`（默认 3.0；`--max-audio-drop-total`）。
5. **作曲不得回退**：`candidate_comp ≥ source_original_comp − max_comp_drop`（默认 0.5；`--max-composition-drop`）。
6. **需求符合度不得严重回退**：`candidate_compliance ≥ source_original_compliance − max_compliance_drop`（默认 10.0；`--max-compliance-drop`）。
7. **意图下限**：非原始候选 `intent ≥ min_intent`（默认 40；`--min-intent`）。
8. **全部不合格**：不生成 `best/`；`delivery=null`、`ok=false`；原始总谱仍保留在 `original/` 与 `candidates/`；CLI 退出码 2（`--plan` 不适用；P2 的 `--plan-only` 仍可单独审阅）。

选择：`best = argmax(composite)`（仅合格候选；同分优先更高作曲→更高音频→更高意图→原始候选→永久候选）。`best/` 仅由合格候选复制；`selected.json` 记录选择依据；`original/` 始终为规范原始版本副本。

### 2.5 产物

`candidates/<id>/`（每候选）、`original/`（规范原始，永久保留）、`best/`（仅当有合格候选）、`director.json`（完整候选记录/权重/约束/选择/交付）、`director-report.md`（中文报告：结果、权重与约束、候选总表、选择说明、逐候选要点、局限、复现）。历史目录不覆盖，每次新目录。

---

## 3. 测试

新增 14 项（P2 护栏 6 + Director 8），全部在 `scripts/tests/test_composition_critic.py`：

| 测试 | 覆盖 |
|---|---|
| `test_zero_edit_budget_never_edits` | 0 预算 0 修改、0.01 严格 floor、非法比例 ValueError、音频开启时仍 0 修改 |
| `test_zero_budget_cli_multiple_scores` | 3 份不同总谱经 CLI `--max-edit-fraction 0`：0 修改、事件完全一致、diff 0 |
| `test_cumulative_audio_drop_rolls_back_to_last_verified_round` | 80→78→76：第 2 轮因累计 −4 被拒；交付第 1 轮 45 处修改/音频 78；`audio_guard_ok=true`；非 74 处 |
| `test_per_round_audio_drop_rejects_single_large_drop` | 80→76 单轮 −4 被拒 → 原始回退 0 修改、音频 80 |
| `test_audio_eval_exception_rejects_round_and_keeps_verified_version` | 第 1 轮异常→原始 0 修改；第 2 轮异常→交付第 1 轮；基线异常→`ok=false`、`audio_guard_ok=false`、0 修改 |
| `test_locks_are_enforced_by_operators_and_validation` | 旋律轨/段落/和弦/乐器锁定：严格锁定下锁定内容不变；直接校验拒绝违规候选；未知引用报错；仅锁旋律时非旋律轨仍可改 |
| `test_composite_weights_selection_and_ineligible_exclusion` | 40/35/15/10 公式；不合格候选（即使综合分更高）不入选；全不合格→None；同分原始优先 |
| `test_assess_hard_constraints_audio_composition_compliance_intent` | 音频回退 >3 不合格、=3 允许；作曲回退、意图下限、锁定违规均不合格 |
| `test_brief_compliance_and_intent_preservation_helpers` | 需求符合度：能量弧方向、编制、时长、段落名；意图保留：原谱 100、编辑/速度/编制变化下降；多 seed 锁兼容性 |
| `test_director_score_mode_selection_originals_and_artifacts` | 原谱模式：输入不变；原谱永久候选；多预算候选；硬约束；选择=合格最高综合分；best/ 与候选一致；报告内容 |
| `test_director_brief_mode_generates_multiple_originals_and_selects` | 双 seed 多原创候选；每个原始版本永久保留；reviewed+optimized 候选；选择与 best；需求/报告 |
| `test_director_locks_and_ineligible_candidates_never_delivered` | 严格锁定→仅原始候选交付；`min_intent=101`→修订候选不合格、原谱交付；best=原谱事件 |
| `test_director_fail_closed_when_original_audio_evaluation_fails` | 渲染/评价失败→全部不合格、无 best/、ok=false、原谱仍保留、报告声明无可交付候选 |
| `test_director_cli_smoke` | `music_director.py` CLI（score 模式、预算 0.2、2 轮/1 轮）产出齐全、退出码 0 |

全套测试（v2.3 完成后）：

| 测试集 | 结果 |
|---|---|
| skill 全套（无采样） | **Ran 117 tests — OK (skipped=3)** |
| skill 全套（`DSH_TEST_LIBRARIES=1`） | **Ran 117 tests — OK** |
| 仓库全套（无采样） | **Ran 112 tests — OK (skipped=3)** |
| 仓库全套（`DSH_TEST_LIBRARIES=1`） | **Ran 112 tests — OK** |

历史测试全部保留：v2.2 的 91 项（skill）/86 项（repo）与 P2 初版 12 项继续通过；P2 旧测试仅将预算断言从 `round` 改为 `floor`（对应 P1 修复）；P2 测试文件现 26 项（12 原有 + 6 护栏 + 8 Director），总数 skill 91+26=117、repo 86+26=112。

---

## 4. 真实采样验证

全部使用真实采样库（`engine=auto`：VPO/VSCO/GeneralUser；室内乐/交响编制实际渲染）。验证根目录：`music-engine-upgrade/v2.3/`。

### 4.1 护栏模拟（真实总谱 + 模拟评价器，用于复现用户场景）

| 场景 | 结果文件 | 结果 |
|---|---|---|
| 零预算 ×3 真实总谱 | `guard-simulations/zero-*`、`validation-summary.json` | 414/143/141 事件全部 0 修改、事件逐项一致、交付原始 |
| 累计 80→78→76 | `guard-simulations/cumulative-summary.json`、`cumulative-80-78-76/` | 第 1 轮 45 修改/音频 78 接受；第 2 轮累计 −4 拒绝；交付第 1 轮（非 74 修改）；`audio_guard_ok=true` |
| 单轮 80→76 | `per-round-summary.json` | 第 1 轮拒绝；交付原始、0 修改、音频 80 |
| 第 1 轮评价异常 | `exception-summary.json` | 0 修改、交付原始、音频 80；异常已记录并回退 |
| 基线评价异常 | `baseline-failure-summary.json` | 0 修改、`ok=false`、`audio_guard_ok=false`；异常已记录 |
| 真实 P2 音频护栏（真实渲染） | P2 测试 `test_critique_with_audio...`、P2 历史演示 | 音频正常评估；48 s 演示 75.36→77.06；双声部 75.38→74.00（均通过单轮/累计 3.0 限制） |

> 累计/异常场景用模拟评价器复现用户给定数值（80/78/76、抛异常）；真实音频评估路径由单测与真实采样演示覆盖。

### 4.2 多首原创音乐真实采样验证（Director）

| 作品 | 长度/风格/编制 | 模式 | 候选 | 合格 | 交付（综合分） | 交付 作曲/音频/符合度/意图 | 规范原始综合分 |
|---|---|---|---|---:|---|---|---|
| A. dark → hopeful → epic | 48 s；交响；violin flute oboe horn viola cello contrabass harp timpani（既有原创曲） | 原谱 + 预算 0.15/0.25 | 5（1 orig + 2 reviewed + 2 optimized） | 5/5 | `reviewed-input-b25` **81.68** | 86.02 / 77.06 / 93.87 / 62.21 | `original-input` 78.55（70.22 / 75.36 / 93.94 / 100） |
| B. calm → happy | 24 s；室内乐；piano flute violin cello harp（2 seeds，新生成） | brief | 6（2 orig + 2 reviewed + 2 optimized） | 6/6 | `reviewed-seed1966-b20` **78.80** | 80.02 / 74.02 / 83.47 / 83.63 | `original-seed1966` 72.96（62.17 / 73.06 / 83.46 / 100）；另一原始 `original-seed1967` 73.49 |
| C. dark → epic | 36 s；交响；violin viola cello contrabass horn trumpet timpani harp（2 seeds，新生成） | brief | 6（2 orig + 2 reviewed + 2 optimized） | 6/6 | `reviewed-seed1967-b20` **81.97** | 82.75 / 77.99 / 87.43 / 84.58 | `original-seed1967` 78.36（71.61 / 76.01 / 87.41 / 100）；另一原始 `original-seed1966` 79.53 |
| D. calm → happy（锁定） | 24 s；室内乐；piano flute violin cello harp；锁定 `track-1` 旋律 + 和弦 + `calm` 段落 + 编制 | brief（锁定） | 3（1 orig + reviewed + optimized） | 2/3 | `reviewed-seed1966-b20` **74.64** | 66.31 / 73.24 / 83.46 / 99.65 | `original-seed1966` 72.96（62.17 / 73.06 / 83.46 / 100） |

**关键观察（如实报告）**：
- A：两个 optimized 候选音频最高（79.86 / 79.95，Audio Critic 从 P2 候选音频 76.85 / 77.06 提升 +3.01 / +2.89），但 Audio Critic 调整了速度图/演奏参数，意图分降到 55.39 / 47.21；综合分（80.98 / 81.27）略低于对应 reviewed（81.35 / 81.68），因此 Director 选择 `reviewed-input-b25`。这体现了「音符级改写 + 保留原速」与「混音/速度优化」之间的权衡；所有优化候选仍保存在 `candidates/` 供选择，也可用 P2/音频 Critic 分开使用。
- B：两个 seed 的原始版本 72.96 / 73.49；Director 选择 seed1966 的 reviewed 候选（78.80）；optimized 音频更高（75.56，较 reviewed 74.02 提升 +1.54）但意图降至 68.63，综合 77.81。
- C：optimized 候选音频从 77.08/77.99 提到 81.34/81.36（+4.26/+3.37），但意图降至 75.33/69.58；综合 81.39/81.62 与 reviewed 81.42/81.97 接近，最终选 `reviewed-seed1967-b20`（81.97）。
- D：锁定的 `calm` 段落使速度图不可改；Audio Critic 候选（音频 75.63）因 `locked sections: tempo map changed` 被判**不合格**且未交付；Director 交付 reviewed 候选（74.64；该候选与原始均通过锁校验），原始 72.96 仍保留；锁定内容（`track-1` 旋律、和弦、`calm` 段落、编制）逐项校验未变（`lock_violations=[]`）。
- 所有候选（包括不合格）保留在 `candidates/`；`original/` 为规范原始；`best/` 仅含合格最高综合分。各作品 `director.json`、`director-report.md`、候选 `evaluation.json`、音频与 P2 报告齐全。

---

## 5. 文件、CLI 与复现

新增/修改：
- `scripts/composition_critic.py`（P2.1：累计/单轮音频护栏、评价异常回滚、严格预算、锁定、`evaluation_failed`/`fallback` 标记；`COMPOSITION_VERSION='p2.1'`）
- `scripts/music_director.py`（Engine v2.3：多候选、双 Critic 协同、四维评价、硬约束、锁定、选择、报告；`DIRECTOR_VERSION='1.0'`, `RELEASE='2.3'`）
- `scripts/tests/test_composition_critic.py`（+14 项 → 26 项）
- 文档：`V23_REPORT.md`（本文件）、README/SKILL（仓库与 skill）、P2 报告补丁说明、UPGRADE 横幅
- 验证：`default-workspace/music-engine-upgrade/v2.3/`（guard-simulations、validation、validation-summary.json）

```sh
# 0) 零预算（严格不修改音符）
python3 scripts/composition_critic.py score.json out --max-edit-fraction 0 --no-render

# 1) P2 护栏可调阈值 / 锁定
python3 scripts/composition_critic.py score.json out --rounds 4 --max-edit-fraction 0.25 \
  --max-audio-drop-per-round 3 --max-audio-drop-total 3 \
  --lock-melody track-1 --lock-chords --lock-sections epic --lock-instruments

# 2) Director：已有原谱 → 多预算候选 → P2 → 音频 Critic → 综合选择
python3 scripts/music_director.py input-score.json out-dir --engine auto \
  --candidate-budgets 0.15 0.25 --p2-rounds 3 --audio-rounds 2

# 3) Director：brief → 多 seed 原创总谱 → 候选 → 选择
python3 scripts/music_director.py --brief "dark to hopeful to epic" out-dir --seconds 48 \
  --instruments violin flute oboe horn viola cello contrabass harp timpani \
  --candidates 2 --p2-rounds 3 --audio-rounds 2 --engine auto

# 4) Director：锁定
python3 scripts/music_director.py --brief "calm to happy" out-dir --seconds 24 \
  --instruments piano flute violin cello harp --candidates 2 --engine auto \
  --lock-melody track-1 --lock-chords --lock-sections calm --lock-instruments \
  --p2-rounds 3 --audio-rounds 2
```

Python API：`music_director.run_director(...)`、`composition_critic.critique_composition(...)`；版本/权重/约束见 `director.json`。

---

## 6. 局限与诚实说明

1. **启发式指标**：四维分数（作曲/音频/符合度/意图）都是可解释统计，不是真人审美；综合分只用于工程选择，不能证明更好听。请结合试听。
2. **权重是工程选择**：40/35/15/10 按建议固定；改变权重会改变选择。硬性约束独立生效，防止综合分掩盖单维严重退化，但阈值（3.0/0.5/10/40）也是工程选择。
3. **意图与音频的张力**：Audio Critic 改速度/expression 会降低意图分；本验证中 A/C 的 optimized 候选音频更高但综合分略低于 reviewed，Director 选择了更保留原速的 reviewed 候选；若用户更重视音频，可直接采用 optimized 候选或另行审阅。
4. **多 seed 的「原创」定义**：brief 模式下不同 seed 生成的原始总谱均被视为原始候选（各自意图=100）；跨 seed 比较由作曲/音频/符合度决定；规范原始版本为 seed0 并保留在 `original/`。若需要只保留单一创作种子，可设 `--candidates 1`。
5. **符合度/意图简化**：情绪→能量/速度/调式映射是启发式；不识别歌词、文化风格、配器色彩语义；意图用主奏首句轮廓/和声计划/编制/速度段落/音符保留近似，不是完整创作意图理解。
6. **锁定语义**：`--lock-melody` 锁定轨道音符（不是“只允许某旋律音高”）；`--lock-chords` 锁定每小节估算和弦根音+三和弦（不锁定转位/排列）；`--lock-sections` 锁定段内事件并冻结速度图/段落结构；`--lock-instruments` 锁定编制。锁定在 P2 算子层与校验层双保险；Audio Critic 若改速度图而锁定段落 → 优化候选不合格（如 Piece D）。锁定旋律/和弦时 brief 模式只从规范原始派生候选。
7. **P2 固有局限**（见 P2 报告）：4/4 小节假设、简单调性/和弦估计、平行检测启发式、贪心局部最优、可能引入新平行/音频波动；v2.3 的硬约束与音频护栏降低但不能消除这些风险。
8. **护栏模拟**：累计/异常用模拟评价器精确复现用户数值场景；真实渲染路径由 P2 真实音频测试与多首采样验证覆盖。真实评价器异常（如文件系统/依赖错误）会按 fail-closed 处理；基线失败时直接 `ok=false`，不交付修订版。
9. **性能**：真实采样下 Director 单个 24–48 s 作品 2–6 个候选约 30–190 s（本验证 4 首 + 护栏模拟合计约 173 s）；更多候选/轮次线性增加。
10. **下一步建议**：可配置权重/阈值、人工 A/B 听测、更丰富的和声/节奏算子、将输出导出 MIDI/工程文件、把「原始版本优先」策略做成可选参数等。

---

## 7. 结论

Engine v2.3 完成了用户要求的三项护栏修复（累计/单轮音频下降、评价异常回滚、严格零预算）并新增锁定；`music_director.py` 把 Composition Critic 与 Music Critic 正式串联，实现多候选原创总谱生成、音符级审查、真实采样渲染、混音优化、四维综合评价与合格最佳版本选择，原始总谱永久保留、不合格候选绝不成为默认交付。真实采样验证覆盖 48 s 交响、24 s 室内乐、36 s 交响三种长度/风格/编制与锁定场景，全部结果与局限已如实记录。
