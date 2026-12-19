# CiteFlow 文档中心

## 核心文档

- [项目首页](../README.md)：系统定位、核心架构、消融评测基线与快速启动。
- [架构与工程设计](product/architecture.md)：存储与索引下推、结构感知切块、受控 Agent 状态机、SSE `TraceEvent` 流与幂等恢复。
- [本地快速开始](product/getting-started.md)：环境依赖、数据库迁移与服务启动。
- [测试、回放与评测验证](product/verification.md)：契约测试、PostgreSQL 隔离验证、Trace Replay 与 160 题分层消融评测。
- [产品演示说明](product/showcase.md)：典型高合规检索与规则核算场景。

## 工程与运维参考

- [后端代码导航](../backend/README.md) · [前端开发说明](../frontend/README.md)
- [架构决策记录 (ADR)](adr/README.md)
- [CI 工作流说明](operations/backend-contract-ci.md) · [PostgreSQL CI](operations/backend-postgres-ci.md) · [Frontend CI](operations/frontend-ci.md)
- [公开评测语料与基准集](../examples/README.md)
