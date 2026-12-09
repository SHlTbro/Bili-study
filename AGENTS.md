# Bili-Study v2 开发契约

`Bili-Study v2` 是面向教学视频的证据锚定自动出题、先修图谱补漏与轻量伴学系统（FastAPI `:9988` + 静态黏土风前端 `:3322`，五大存储统一托管于 CentOS 7 虚拟机 `192.168.85.101`）。

## 常用命令
- 启动 / 停止：`.\scripts\start-v2.cmd`（T02 落地前沿用根目录 `.\start-bili-study.cmd`）/ `.\stop-bili-study.cmd`
- 后端 TDD：`cd bili-study-agent` 后运行 `.\.venv\Scripts\pytest.exe tests/unit tests/integration --noconftest`
- 前端构建检查：`cd bili-study-frontend` 后运行 `npm run build`
- 仓库防腐烂体检：`python scripts/check_project.py`
- 分支写权范围检查：`python scripts/check_branch_scope.py --issue <id>`
- 真浏览器端到端验收：参见 `.cursor/skills/verify-bili-study/SKILL.md`（T03 落地）

## 核心工程红线
1. 所有开发与验收固定 `DEBUG=false`，以真实数据库与真实浏览器结果为准；测试替身（Mock）仅允许放在外部 LLM HTTP / 时间 / 外部 CLI 边界。
2. 查询与入库始终使用同一 1024 维 `BGE-M3` 向量空间；原视频为播放权威，派生能力故障不影响播放。
3. 单票单分支单会话：基于最新 `origin/dev` 切出 `feat/t<NN>-<slug>`（栈深 ≤ 2），仅修改该 Issue 声明的 `Allowed write paths`。
4. 题目时间戳与答疑引用编号一律由服务端依据 `SourceWindow` / `EvidenceMap` 确定性回填。
5. 架构变更同步就地更新常青文档；已关闭 Issue 的 `docs/specs/` 文件在收尾 PR 中必须 `git rm`。

## 按需阅读（触发对应场景时才读取）
- 涉及术语命名或新增概念 → 读 `GLOSSARY.md`
- 触碰架构边界或怀疑“为何如此实现” → 扫描 `docs/adr/` 目录标题并读对应 ADR
- 修改接口、SSE 帧或数据库 Schema → 读 `docs/contracts.md`
- 调整存储拓扑、模块职责或模型网关 → 读 `docs/architecture.md`
- 编写测试或跑验收探针 → 读 `docs/testing.md`

## Agent skills
### Issue tracker
GitHub Issues on `SHlTbro/Bili-study` via `gh` CLI. See `docs/agents/issue-tracker.md`.
### Triage labels
Canonical 5-label vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.
### Domain docs
Single-context layout: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.
