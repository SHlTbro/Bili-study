# Bili-Study v2

面向教学视频的**证据锚定自动出题、先修图谱补漏与轻量异步伴学系统**。

> 历史 v0.3 快照完整冻结在 Git Tag `v0.3-legacy-snapshot` 中；`dev` 分支为 `Bili-Study v2` 干净重构主线。

## 核心架构与三大主线

- **D · 证据锚定命题与秒级诊断**：基于确定性 `SourceWindow` 锚定、`PydanticAI` 布鲁姆四层出题、双阶段 Blind Solver + Critic 校验与错因 O(1) 原片跳播。
- **B · 教学先修 DAG 与认知补漏**：多 P 课程 `KnowledgePoint` 抽取、确定性消环 DAG、MySQL 事实源 + Neo4j 纯 Cypher 投影、`pyBKT × py-fsrs` 掌握度衰减与最短微课 `RemediationPath`。
- **C · 轻量异步伴学引擎**：多源异步 LLM 熔断网关、RTX 4060 显存守卫与跨进程 Redis 租约、`EduHarness`（`StudyScope` 鉴权、0 召回自愈、Int8 语义缓存、苏格拉底 48 字防泄题滑窗）与 4 节点 LangGraph。

## 目录结构

```text
Bili-study-v2/
├── AGENTS.md                 # 代理开发契约入口（≤ 55 行）
├── GLOSSARY.md               # 领域统一术语表
├── bili-study-agent/         # FastAPI 后端 (:9988, Python 3.11)
├── bili-study-frontend/      # Next.js 代理壳 + 19 个黏土风静态页 (:3322)
├── deploy/                   # VM 五存储编排与 Schema / 迁移脚本
├── docs/
│   ├── adr/                  # 架构决策记录（ADR-0001 ~ ADR-0007）
│   ├── agents/               # Issue Tracker / 标签 / 领域文档规范
│   ├── architecture.md       # 常青系统全景文档
│   ├── contracts.md          # 常青接口 / SSE / Schema 契约
│   ├── testing.md            # TDD 接缝与合并门禁规范
│   └── specs/                # 绑定 Issue 的临时实施 Spec（关单即删）
└── scripts/
    ├── check_project.py      # 防腐烂 CI 守门员
    └── check_branch_scope.py # 分支写权越界拦截器
```

## 快速校验

```powershell
# 仓库防幻觉与防腐烂体检
python scripts/check_project.py

# 前端构建验证
cd bili-study-frontend
npm ci
npm run build
```

详细开发契约与分工请阅读 [AGENTS.md](AGENTS.md)、[架构总览](docs/architecture.md)、[冻结契约](docs/contracts.md) 与 [测试门禁](docs/testing.md)。
