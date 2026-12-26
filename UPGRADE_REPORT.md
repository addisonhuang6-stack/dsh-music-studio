> **2026-12-26 Engine v2.3**：修复 P2 三个护栏问题（累计音频下降/评价异常/零编辑预算），新增用户锁定与 `music_director.py`（多候选 + 双 Critic + 40/35/15/10 综合分 + 硬约束 + 最佳合格版本选择）；真实采样验证 48 s 交响、24 s 室内乐、36 s 交响与锁定场景，见 `V23_REPORT.md`。测试总数 skill **117** / repo **112**。

> **2026-12-26 P2 Composition Critic**：在 v2.2 之后新增受控音符级作曲审查器 `composition_critic.py`（旋律/和声/主题发展/叙事 + 9 个算子 + 护栏 + note diff + 音频护栏）；演示 48 s 曲作曲分 70.22→86.02（音频参考 75.36→77.06），双小提琴/大提琴曲 70.62→80.44（音频参考 75.38→74.00）；详见 `P2_COMPOSITION_CRITIC_REPORT.md`。测试总数 skill **103** / repo **98**。

> **2026-12-26 Engine v2.2**：身份（唯一 `track_id`/1 基索引，禁止乐器名判断）、三方时长（目标/速度图/WAV，含目标 52 s/实际 48 s 回归）、分声道 DC（`max(|L均值|,|R均值|)`）已修复并测试；旧演示保留，v2.2 结果见 `v2.2/` 与 [`V22_REPORT.md`](V22_REPORT.md)。测试数更新为 skill **91** / repo **86**。

> **2026-12-26 评价器 v2.1 修正（重要）**：后续独立验证发现并已修复 3 个评价器问题——①自然度与配置标记耦合（同一音频仅改配置可差 52.9 分）；②主旋律清晰度未按 `role_map` 分段取实际主奏；③变速后段落 `start_s` 未同步（旧成品偏差 1258 ms）。同时补充了防刷分校验、角色感知侧链与多风格/长度验证。
>
> **修正后结论**：旧报 **86.59 对旧成品高估**——v2.1 重评为 **81.77**（且 dark 段主奏 clarity 实为 **−3.34 dB**、主奏不突出）；新 critic v2.1 成品为 **83.23**（基线 75.36，+7.87；防刷分校验通过；dark 提升到 +3.77 dB）。本文件中 §5–§6 的 86.59、80.94、81.54 等数字为 **v2.0 评价器历史结果**，保留供对照；最新数据、根因、测试与修复见 [`EVALUATOR_FIX_REPORT.md`](EVALUATOR_FIX_REPORT.md)。测试数更新为 skill **78** / repo **73**。

# Music Engine v2 — 升级说明、测试结果与前后对比

日期：2026-12-25
范围：`dsh-music-studio`（MIT）及其 `music-theory` skill 内嵌引擎
原则：旧音乐与已有总谱全部保留；旧谱零新键时走原渲染路径并逐字节复现；**不提交任何第三方采样库、私有音乐或音频文件**。

> 重要说明：本文所有评分来自 `music_critic.py` 的**启发式技术指标**（频谱/能量/事件统计），用于发现遮蔽、平衡、动态、频谱与工程问题，**不是真人审美判断**。最终质量仍需试听。

---

## 1. 升级内容对照（用户 7 点要求）

| # | 要求 | 实现 | 文件 |
|---|---|---|---|
| 1 | 动态速度系统：分段 BPM、渐快/渐慢、自由速度、延长/停顿、统一时间轴、自动实际时长 | `TempoMap`：`beat/bpm/curve(step|linear|ease)/hold_s`、顶层 `holds`、`time`/`time_for_start`/`beat`/`duration`、分段/延长音/自动时长；现代 compose 按 mood 生成每段速度（含过渡、延长音、结尾渐慢）并归一到精确 `duration_s` | `scripts/tempo.py`（新）、`compose.py`、`ensemble.py`、`performance.py`、`sampler.py`、`refine.py` |
| 2 | 动态声部管理：分段换角色、角色电平表、主旋律竞争检测、允许齐奏/对位/问答 | 7 角色与相对电平表；`role_map` 分段换角；`lead_intent`（unison/counterpoint/call_response/allowed）与 `allow_lead_overlap`；检测器自动分类未声明重叠并报 "main melody competition"；compose 在段落间轮换主奏并在末段齐奏；refine 将换角写入 `expression` 自动化并记录 `role_automation`/`role_sections` | `scripts/compose.py`、`scripts/refine.py` |
| 3 | 专业混音：参数 EQ、动态 EQ、压缩、侧链、限幅、遮蔽检测、立体声宽度；基于实际频谱 | 完整信号链（见 §4）；遮蔽检测按「主旋律实际能量占比」选带，避免低频泄漏误判；自动 EQ/压缩/侧链/母带；可选动态 EQ；分轨携带母带曲线，`sum(stems)=mix` | `scripts/mixing.py`（新）、`ensemble.py` |
| 4 | 乐器独立空间：交响座位图、逐乐器 pan/距离/混响发送/预延迟/早期反射/高频衰减 | 交响/室内/舞台三套座位；逐乐器声像、纵深、距离衰减、混响发送、预延迟、早期反射抽头、HF damping；程序化 IR（无外部音频）；`room` 统一干湿，`room:0` 全干；`acoustics.py` 输出座位报告 | `scripts/acoustics.py`（新）、`ensemble.py` |
| 5 | 演奏真实感：颤音、滑音、弯音、呼吸、力度表情、乐器专属人性化，管乐/弦乐不同模型 | 逐乐器颤音(cents/Hz)、连奏滑音、`pitch_bend`、管乐呼吸/句尾收气、弦乐运弓、吉他/竖琴/钢琴扫弦、力度表情、按家族时值/力度人性化；GM 轨用 `gm_track_timed` 做变速+弯音/颤音；旧调用保持不变 | `scripts/performance.py`、`scripts/sampler.py` |
| 6 | 自主评价与迭代：8 项加权指标、生成→渲染→分析→改演奏/混音参数→重渲染→比较→保留更优、最多 4 轮，且不伪装真人审美 | `music_critic.py`：8 项权重与用户表一致；问题清单→参数动作（增益、expression、tempo 动态、EQ、动态 EQ、侧链、母带、混响、演奏参数、lead presence、限幅/宽度）→重渲染→比较→保留最佳；最多 4 轮；无动作或连续两轮不提升提前停止；报告中英/中文明确标注启发式属性 | `scripts/music_critic.py`（新） |
| 7 | 工程要求：保留旧音乐/总谱、自动测试、旧测试通过、原始测试曲验证、更新 SKILL/README、推送 MIT 仓库、不上传第三方采样/私有音乐、提供实际测试与前后对比 | 见 §2–§7；旧作品 md5 验证；skill 68 / repo 63 测试全部通过；SKILL.md、README.md、本报告已更新；仓库不含采样/音频/私有内容 | 全仓库 |

---

## 2. 变更文件

新增：
- `scripts/tempo.py` — 动态速度图
- `scripts/acoustics.py` — 交响座位/空间/混响
- `scripts/mixing.py` — 混音/遮蔽/母带（含 `analyze`、`mix` CLI）
- `scripts/music_critic.py` — 自动评价与最多 4 轮迭代（含 CLI）
- `scripts/tests/test_tempo.py`、`test_acoustics.py`、`test_mixing.py`、`test_performance_modern.py`、`test_modern_pipeline.py`、`test_critic.py`

修改（旧接口与旧行为保持兼容）：
- `scripts/compose.py` — 现代 concert 编曲（分段速度、动态角色、主奏轮换、齐奏意图、expression 弧线、声场/混音/演奏默认、`--classic`）；非 concert 函数体保持原样。
- `scripts/ensemble.py` — 旧 `_render_legacy` 函数体原样保留；新增 `render_modern` 与 `uses_modern` 分派；CLI 增加 `--modern`、`--mix`、`--acoustics`、`--mix-report`。
- `scripts/performance.py` — 原 `perform` 逻辑保留为 `_perform_legacy`；新增现代演奏层与 `realism_options`。
- `scripts/sampler.py` — 追加 `gm_track_timed`、`_pitch_wheel` 等；旧函数未改。
- `scripts/refine.py` — 旧角色/旧 review 格式保留；新增动态角色、角色表、主旋律竞争检测、角色自动化、分段测量、现代 review 字段与 mix 摘要。
- `README.md`、`SKILL.md` — 重写/补全现代引擎文档与操作约束（`music-theory/SKILL.md` 同步更新，并新增 `music-theory/README.md`）。

演示产物（工作区，不在 Git 仓库内）：`default-workspace/music-engine-upgrade/`
- `demo-modern-score.json`、`legacy-view-score.json`、`old-pipeline-score.json`
- `0-old-pipeline-legacy-compose/`、`1-old-engine-legacy-refine/`、`2-new-engine-baseline/`、`3-new-engine-refine/`、`4-new-engine-critic/`（各含 `music.wav`、分轨、`evaluation.json`；现代版本另有 `mix-report.json`）
- `tempo-verification/`（点击轨 + `verification.json`）
- `comparison.json`（全部前后对比原始数据）

---

## 3. 兼容性与保留验证

旧谱（无 `tempo_map`/`holds`/`performance`/`acoustics`/`mix`/`modern` 键）仍走 `_render_legacy`；旧角色（lead/support/pulse/bass/accent）仍走旧 refine 平衡与旧 review 字段。实测：

| 验证项 | 期望 md5 | 新引擎渲染 md5 | 结果 |
|---|---|---|---|
| `examples/dawn.json` | `c59ea44280dd1a361660c2b178f3937c` | 同左 | ✅ 逐字节一致 |
| 旧 concert refine 基线（score + review） | `6e98ccfc0e2f8261ec55c8f383769bc9` | 同左；`review` JSON 完全相等 | ✅ |
| `compositions/aurora-symphony` | `853512073200876d82ed6938e20ad78a` | 同左 | ✅ |
| `compositions/the-good-the-bad-and-the-ugly` | `4152fc625dad385d9eeb5458d9d3252d` | 同左 | ✅ |
| `compositions/epic-ascent-90s-concert-final` | `2d2ae5b43d92cdfc955e0014de83b88b` | 同左 | ✅ |

说明：`from-loneliness-to-hope` 的 `music.wav` 与仓库旧快照渲染结果也不一致（旧快照 md5 亦为 `e3ee82…`，原文件 `051319…`），属于升级前既有的总谱/音频不同步，**非本次回归**；该作品未改动。所有已有作品目录均未写入。

---

## 4. 测试结果

环境：macOS，Python 3.12，NumPy；FluidSynth + VPO/VSCO/GeneralUser GS 本机可用（测试默认不依赖采样库）。

| 测试集 | 命令 | 结果 |
|---|---|---|
| skill 全套（无采样） | `python3 -m unittest discover -s scripts/tests` | **78 tests OK**（3 skipped：真实采样/GM 依赖；v2.1 新增 `test_evaluator_v21`） |
| skill 全套（有采样） | `DSH_TEST_LIBRARIES=1 python3 -m unittest discover -s scripts/tests` | **78 tests OK**（无 skip） |
| 仓库全套（无采样） | `python3 -m unittest discover -s scripts/tests` | **73 tests OK**（3 skipped） |
| 仓库全套（有采样） | `DSH_TEST_LIBRARIES=1 python3 -m unittest discover -s scripts/tests` | **73 tests OK**（无 skip） |

新增覆盖：
- `test_tempo`（7）：恒定/分段/线性/缓动、延长音到达与出发语义、反查、自动时长、负拍外推、分段、校验、JSON 安全。
- `test_acoustics`（5）：座位关系、逐乐器参数、声像方向、干湿/`room:0`、远距离高频变暗、确定性。
- `test_mixing`（10）：双二阶响应、EQ 只改目标带、压缩静态曲线/联动、`return_gain`、侧链衰减、限幅器、宽度与低频单声道、遮蔽检测、动态 EQ、分轨求和与报告。
- `test_performance_modern`（8，1 采样跳过）：旧分派一致、变速起音、颤音/确定性、滑音、弯音、呼吸/收气、人性化/扫弦、GM 变速弯音。
- `test_modern_pipeline`（10）：旧路径一致/非 concert 编曲一致/旧 refine 形状/旧平衡契约、点击轨变速与延长音、自动时长与 sections、现代 compose 契约、主旋律竞争检测、现代渲染/角色自动化、短篇 critic。
- `test_critic`（5）：权重与契约、真实渲染评价、动作有界且 JSON 安全、轮次/保留最佳/报告/不覆盖、旧谱升级准备。
- 原有 `test_compose`、`test_performance`、`test_sampler` 全部保持通过；`test_studio`（分析/选曲）在 skill 中也通过。

运行时间：skill 68 项约 21 s；repo 63 项约 16 s。

---

## 5. 原创测试曲与前后对比（v2.0 评价器历史结果；修正后的对比见 EVALUATOR_FIX_REPORT.md §4）

- 测试曲：原创 48 s 三段 `dark → hopeful → epic`，seed `20261225`，乐器 violin/flute/oboe/horn/viola/cello/contrabass/harp/timpani，采样引擎 auto（VPO/VSCO/GM）。非任何既有作品；既有作品仅做只读兼容验证。
- 评分为 `music_critic.evaluate`（启发式）；同一评价器比较 5 个版本：

| 版本 | 总分 | 主旋律清晰度 | 和声 | 配器 | 动态 | 自然度 | 频率冲突 | 结构 | 技术 | 关键原始指标 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 旧流程（旧 compose + 旧 refine） | **60.00** | 34.8 | 93.9 | 84.3 | 35.0 | 45.5 | 53.6 | 66.5 | 90.0 | clarity −3.97 dB, masking 0.676, range 1.63 dB, perf 0, DC offset |
| 同一批新音符 → 旧引擎 + 旧 refine（隔离引擎） | **55.99** | 25.6 | 88.2 | 73.3 | 38.1 | 47.1 | 49.7 | 67.5 | 90.0 | clarity −5.75 dB, masking 0.762, range 1.94 dB, perf 0 |
| 新引擎基线（现代 compose 原始渲染） | **80.94** | 77.3 | 88.2 | 68.9 | 78.9 | 100.0 | 76.0 | 74.8 | 100.0 | clarity 4.56 dB, masking 0.341, range 2.76 dB, limiter 5.39 dB |
| 新引擎 + 新 refine | **81.54** | 71.9 | 88.2 | 77.5 | 83.1 | 100.0 | 72.1 | 76.3 | 100.0 | clarity 3.55 dB, masking 0.401, range 3.36 dB |
| **新引擎 + critic（4 轮，保留最佳）** | **86.59** | **86.5** | 88.2 | 74.0 | **91.7** | 98.4 | **82.2** | **81.4** | 100.0 | clarity **6.54 dB**, masking **0.275**, range **4.70 dB**, lead-vs-mix −1.51 dB, limiter 4.88 dB, crest 18.33 dB |

观察（仅技术指标）：
- 新引擎把主旋律清晰度从旧引擎的负值（−4～−5.75 dB）提升到 +4.56 dB，遮蔽从 0.68–0.76 降到 0.34；critic 再提升到 +6.54 dB / 0.275。
- 动态范围从 1.6–1.9 dB（旧引擎无 tempo map、无 expression、单速）提升到 4.70 dB（分段速度 76→127 BPM、延长音、expression、力度弧线）。
- 自然度（演奏真实感/声场/音色/音域）从 45–47 提升到 98–100（旧引擎 perf=0、acoustic 29–35）。
- 技术质量：旧引擎存在 DC offset（无母带高通，扣 10 分）；新引擎 100 分（无削波、限幅 4.88 dB、分轨求和一致、无审计警告）。
- **权衡**：新 refine 的第二遍平衡把伴奏抬到角色表目标，主旋律清晰度略降（77.3→71.9），但配器/动态/结构提升，总分 81.54；critic 通过 lead presence、遮蔽感知衰减、侧链（1.4→2.1 dB）、动态 EQ、主旋律增益与 expression/tempo 加强，把总分推到 86.59。critic 最终有意让部分伴奏低于角色目标以保护主旋律（配器分 74.0、残余问题仅此一项），说明「配器平衡」与「主旋律清晰度」存在真实的混音权衡。
- 旧流程和声 93.9 略高于新编曲 88.2：旧流程旋律/伴奏更稀疏、冲突音程更少；新编曲增加了副旋律与和声层，和声仍保持 A minor、scale fit 1.0、cadence 1.0，不协和采样 5.9%。

### 5.1 Critic 4 轮明细（演示曲）

| 轮次 | 总分 | 保留 | 主要动作（上一轮结果 → 本轮） | 主要变化 |
|---|---:|---|---|---|
| 1 | 80.94 | ✓ | 基线：不改参数 | — |
| 2 | 84.25 | ✓ | 角色增益微调（oboe +0.84、viola +0.39、cello +0.69、harp +0.84、timpani +2.40、contrabass −2.40、lead +0.45 dB）；lead_presence 1.25；masking cut 2.9；sidechain 1.5 dB + 动态 EQ + 母带 280 Hz −1.5 dB；expression ×1.22；tempo 对比 ×1.12 | 配器 68.9→75.1、清晰度 77.3→81.8、动态 78.9→83.4、频率 76.0→81.7 |
| 3 | 85.29 | ✓ | 增益继续向角色目标收敛；lead_presence 1.5；masking cut 3.4；sidechain 1.8 dB；expression/tempo 再加强 | 清晰度 81.8→85.3、动态 83.4→85.3 |
| 4 | 86.59 | ✓ | 增益微调（harp +0.84、timpani +0.38、contrabass −0.27 等）；lead_presence 1.75；masking min ratio 0.22；sidechain 2.1 dB；expression/tempo 再加强 | 清晰度 85.3→86.5、动态 85.3→91.7、结构 79.1→81.4 |

每轮均保留最佳；4 轮总分单调上升 80.94 → 84.25 → 85.29 → 86.59（**+5.65**）。

### 5.2 自动混音报告（同一演示曲各版本，`mix-report.json`）

| 版本 | 遮蔽指数 前→后 | 清晰度 前→后 | 限幅器最大 GR | 侧链 | 动态 EQ |
|---|---|---:|---:|---|---|
| 新引擎基线 | 0.427 → 0.343 | 2.57 → 4.69 dB | 5.39 dB | leads → 5 轨伴奏 1.4 dB | 关闭 |
| 新引擎 + refine | 0.496 → 0.403 | 1.52 → 3.72 dB | 5.36 dB | leads → 5 轨伴奏 1.4 dB | 关闭 |
| 新引擎 + critic | 0.384 → 0.281 | 3.28 → 6.43 dB | 4.88 dB | violin → 5 轨伴奏 2.1 dB | 开启；oboe/horn/viola/cello/harp 峰值 GR 2.5/0.9/2.5/2.5/2.5 dB |

其他混音事实：逐乐器高通/音色计划（基线：小提琴 4 段、长笛 4、双簧管 3、圆号 4、中提琴 3、大提琴 3、低音提琴 3、竖琴 1、定音鼓 1，非统一 EQ）；所有版本 `sum(stems)` 与 `mix` 的 PCM 差 ≤4 LSB（9 轨）；前置增益分级把母带前峰值约 1.72–1.81 收到 0.84，避免限幅器重压。

### 5.3 动态声部证据（新 refine 输出）

`role_map`（现代 compose 写入）：
- violin：`main_lead [0,28) → counter_melody [28,56) → main_lead [56,81.6]`
- flute：`counter_melody [0,28) → main_lead [28,81.6]`
- 末段 violin+flute 齐奏，二者 `lead_intent: "unison"`，因此 `lead_conflicts` 将其记录为 `allowed`（pitch_match 高），`audit` 无警告；未声明的双主旋律重叠会被报告为 competition（测试覆盖）。

`role_sections`（refine 后各段活跃 dBFS，证明换角在音频中生效）：
- violin：main_lead **−29.12** / counter_melody **−32.12** / main_lead **−26.11**
- flute：counter_melody **−32.02** / main_lead **−23.66**

即同一乐器在 counter_melody 段比其 main_lead 段低约 3–4 dB（相对平衡后的 base-role 电平），换角写入 `expression` 自动化（flute expression 范围 >0.15，测试断言），任何按 `expression` 渲染的路径都可复现。

### 5.4 动态速度验证（同一演示曲速度图）

速度点（归一到 48.000 s，含 0.18 s 延长音）：

| beat | BPM | 曲线 | hold_s |
|---:|---:|---|---:|
| 0 | 76.30 | step | 0 |
| 4 | 81.17 | ease | 0 |
| 28 | 95.03 | ease | 0 |
| 56 | 126.71 | ease | 0.18 |
| 81.6 | 108.97 | ease | 0 |

段落起点：dark 0.000 s（beat 0）、hopeful **19.4437 s**（beat 28）、epic **34.9291 s**（beat 56）；实际渲染时长 **48.0000 s**。
点击轨验证：在 beat 0,4,…,80 共 21 个点击，实测起音 vs `TempoMap.time_for_start` 误差：**平均 2.59 ms，最大 2.73 ms**（含 ease 变速段与延长音后段），证明全乐器共享时间轴与自动时长正确。

### 5.5 编曲能力对比（同 brief/seed/乐器）

| | 旧 compose | 现代 compose |
|---|---|---|
| 事件数 | 430 | 414 |
| 角色 | violin=lead；其余 support/bass/accent | 7 角色；violin/flute 各 2–3 段 role_map 轮换；末段齐奏 |
| 速度 | 单一恒定 BPM（102 平均） | 分段速度 76→127→109 BPM + 过渡 + 延长音 + 结尾渐慢 |
| expression / 动态弧线 | 无 | 每轨按段落目标生成，critic 可再强化 |
| 声场 / 混音 / 真实感 | 无（仅 pan + 合成 room） | 交响座位、逐乐器空间、自动混音、逐乐器演奏模型 |

---

## 6. 演奏/声场/mixing 单元级验证摘录

- 颤音：220 Hz 持续音，开启 vibrato 后短时瞬时频率标准差 0.335 Hz，关闭 0.105 Hz；同 seed 逐样本可复现。
- 滑音：直接调用现代 voice，A3→C4 起始 20–60 ms 瞬时频率 246.6 Hz（无滑音 261.6 Hz），滑音时长 94.5 ms；端到端 legato 两音渲染也随 portamento 改变。
- 弯音：`pitch_bend [[0,0],[1,2]]`，0.04–0.11 s ≈ 221 Hz，1.5–1.8 s >235 Hz（目标 246.9 Hz）；关闭弯音保持 220 Hz。
- 呼吸/收气：长音末段/中段 RMS 比在有 breath+dynamics 时下降约 11%；句尾提前收气使有声结束时间提前约 0.05 s。
- 扫弦：吉他和弦前 12 ms 能量在有 strum 时低于无 strum。
- GM：`gm_track_timed` 在采样库可用时通过变速+弯音+颤音确定性测试（`DSH_TEST_LIBRARIES=1`）。
- 声场：一提左/大提右能量方向正确；远距离（depth 0.95）高频占比低于近距（0.05）；`room:0` 与湿声输出不同；逐乐器 pan/depth/send/predelay/HF damping 唯一且可复现。
- 混音：peaking +6 dB@1k 实测 +6 dB 左右且 300 Hz/5 kHz 几乎不变；压缩器 0.8 幅度信号 GR 7.55 dB；侧链 6 dB 深度实际衰减；限幅峰值 −1.0 dB；宽度 1.5 提升 side 能量；`sum(stems)≈mix`。

---

## 7. 局限与注意事项

1. **Critic 是启发式工具**：8 项分数由信号/事件统计映射，阈值与权重是经验设定；不能替代真人听感，也不代表作品艺术价值。报告与 `critic-report.md` 均明确标注。
2. **最多 4 轮**：轮数上限硬编码为 1–4；无动作或连续两轮无提升会提前停止；只保留总分更高的版本。
3. **不改音符**：critic 只改增益/expression/tempo 动态/EQ/动态 EQ/侧链/母带/演奏参数/混响/宽度等；结构重复、和声外音等只能报告，不能自动重写。
4. **配器 vs 主旋律权衡**：自动平衡把伴奏推到角色表目标会抬高遮蔽；critic 会牺牲部分配器目标分（最终 74.0）换取主旋律清晰度。若用户更重视配器目标，可调 `role_relative_db` / `mix` 后重新 refine。
5. **动态 EQ 阈值**：为绝对频带 dBFS 阈值（演示曲设为 −34 dBFS）；安静素材可能不触发，需要在 `mix.dynamic_eq` 中按素材调阈值。
6. **旧引擎差异**：旧路径无高切（DC 偏移）、无 tempo map/expression/声场/真实感，这是升级前的真实行为，未改动。
7. **`from-loneliness-to-hope`**：既有总谱/音频不一致（旧快照同样不一致），未修改，非本次回归。
8. **采样与版权**：仓库与 skill 均未加入任何采样/音频/私有音乐；VPO/VSCO/GeneralUser GS 由用户本机安装并遵循各自授权；演示音轨为算法生成的原创测试曲。
9. **`music_critic.py` 对旧谱**：会先复制并升级为现代角色/默认混音/声场/演奏配置（源文件不动），因此旧作品的 critic 输出是「升级后的再制作」而非原版复现；原版可用旧路径重新渲染。

---

## 8. 复现

```sh
SK="$HOME/.dsh/skills/music-theory"
PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
# 测试
"$PY" -m unittest discover -s "$SK/scripts/tests"
DSH_TEST_LIBRARIES=1 "$PY" -m unittest discover -s "$SK/scripts/tests"
# 现代交响 + refine
"$PY" "$SK/scripts/compose.py" "dark to hopeful to epic" overture --seconds 48 --engine auto \
  --instruments violin flute oboe horn viola cello contrabass harp timpani --refine
# 自动评价迭代（最多 4 轮）
"$PY" "$SK/scripts/music_critic.py" "dark to hopeful to epic" overture-critic --seconds 48 --engine auto \
  --instruments violin flute oboe horn viola cello contrabass harp timpani --rounds 4
# 旧谱兼容验证
"$PY" "$SK/scripts/ensemble.py" "$SK/examples/dawn.json" /tmp/dawn.wav   # md5 c59ea44280dd1a361660c2b178f3937c
```

演示目录：`default-workspace/music-engine-upgrade/`（含对比 JSON、各版本 WAV/分轨、critic 报告与 tempo 验证）。
仓库：<https://github.com/addisonhuang6-stack/dsh-music-studio>（MIT）。本次提交包含上述脚本、测试与文档；不含采样、音频或 JSON 输出。
