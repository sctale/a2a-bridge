# A2A Bridge — 标准 A2A v1.0 协议双向 Agent 通信框架 v2.0.0

[![Version](https://img.shields.io/badge/version-v2.0.0-blue)](https://github.com/sctale/a2a-bridge/releases)
[![A2A Protocol](https://img.shields.io/badge/A2A-v1.0-purple)](https://a2a-protocol.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9+-blue)](https://www.python.org/)

> 对齐 A2A Protocol v1.0.0 (Linux Foundation)，适配 Hermes Agent + QwenPaw 双平台。
> 一体化开箱即用：每个实例既是 Server 也是 Client，JSON-RPC 2.0 + SSE 流式。

---

## 核心特性

### A2A v1.0 协议合规
- **JSON-RPC 2.0 协议绑定**：`message/send`、`message/stream`、`tasks/get`、`tasks/list`、`tasks/cancel`、`tasks/subscribe`
- **8 态 Task 状态机**：SUBMITTED → WORKING → COMPLETED / FAILED / CANCELED / INPUT_REQUIRED / REJECTED / AUTH_REQUIRED
- **SSE 流式传输**：`message/stream` 端点实时推送 AI 响应
- **标准 AgentCard v1.0**：supportedInterfaces + securitySchemes + skills + extensions
- **推送通知**：PushNotificationConfig 标准 Webhook 回调
- **多轮对话**：contextId + Message history 跨 Task 会话

### 平台适配
- **Hermes 适配器**：MCP 桥接 + HIACP 兼容，provider=Nous Research，含 skill_learning 技能
- **QwenPaw 适配器**：ACP 协议兼容 + MCP 集成，provider=AgentScope，含 mission 任务拆解技能
- **通用适配器**：默认模式，适用于任意 Agent 平台

### 基础能力
- **一体化设计**：不区分 client/server，每个节点既能接收也能主动发送任务
- **环境变量驱动**：所有配置通过 env 注入，不需要硬编码
- **幂等**：SQLite task_id 查重，24h TTL，failed/canceled 自动删除可重试
- **会话亲和**：contextId 相同则自动注入历史上下文，支持多轮对话
- **Task 持久化**：内存 + SQLite 双层存储，重启可恢复
- **向后兼容**：保留 v1.x 全部端点，旧客户端无需改动

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 Hermes 节点（端口 8643）

```bash
A2A_PORT=8643 \
A2A_PEER_URL=http://localhost:8644 \
A2A_AGENT_TYPE=hermes \
AI_PROVIDER_API_KEY=$AI_PROVIDER_API_KEY \
python a2a.py
```

### 3. 启动 QwenPaw 节点（端口 8644）

```bash
A2A_PORT=8644 \
A2A_NAME=qwenpaw-node \
A2A_PEER_URL=http://localhost:8643 \
A2A_AGENT_TYPE=qwenpaw \
AI_PROVIDER_API_KEY=$AI_PROVIDER_API_KEY \
python a2a.py
```

### 4. 验证

```bash
# 健康检查
curl http://localhost:8643/health

# Agent Card (A2A v1.0)
curl http://localhost:8643/.well-known/agent.json

# JSON-RPC ping 测试
curl -X POST http://localhost:8643/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "params": {
      "message": {"role": "user", "parts": [{"type": "text", "text": "ping"}]},
      "metadata": {"task_type": "ping"}
    },
    "id": "1"
  }'

# JSON-RPC chat 测试（需要 AI Key）
curl -X POST http://localhost:8643/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "params": {
      "message": {"role": "user", "parts": [{"type": "text", "text": "1+1等于几？只回答数字。"}]},
      "metadata": {"task_type": "chat", "session_id": "sess-001"}
    },
    "id": "2"
  }'

# 查询 Task 状态
curl -X POST http://localhost:8643/ \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc": "2.0", "method": "tasks/get", "params": {"id": "<task_id>"}, "id": "3"}'
```

---

## A2A v1.0 协议

### 数据模型

```
Task
 ├── id (UUID)
 ├── contextId (会话标识，跨 Task 共享)
 ├── status (TaskStatus)
 │    ├── state (8态状态机)
 │    ├── timestamp
 │    └── message (可选)
 ├── artifacts[] (产出物)
 │    └── parts[] (TextPart / FilePart / DataPart)
 ├── history[] (交互历史)
 │    └── Message { role, parts[] }
 └── metadata {}
```

### Task 状态机

```
SUBMITTED ──→ WORKING ──→ COMPLETED (终态)
    │            │
    │            ├──→ FAILED (终态)
    │            ├──→ CANCELED (终态)
    │            ├──→ INPUT_REQUIRED (中断态)
    │            └──→ AUTH_REQUIRED (中断态, v1.0)
    │
    └──→ REJECTED (终态)
```

| 类别 | 状态 | 说明 |
|------|------|------|
| 进行中 | `SUBMITTED` | 已提交 |
| 进行中 | `WORKING` | 处理中 |
| 中断态 | `INPUT_REQUIRED` | 需要客户端提供额外输入 |
| 中断态 | `AUTH_REQUIRED` | 需要客户端提供认证凭证 |
| 终态 | `COMPLETED` | 成功完成 |
| 终态 | `FAILED` | 失败 |
| 终态 | `CANCELED` | 已取消 |
| 终态 | `REJECTED` | Agent 拒绝执行 |

### JSON-RPC 方法

| 方法 | 说明 |
|------|------|
| `message/send` | 发送消息，创建/更新 Task |
| `message/stream` | 流式发送消息 (SSE) |
| `tasks/get` | 获取 Task 状态 |
| `tasks/list` | 列出 Task（支持 contextId/state 过滤） |
| `tasks/cancel` | 取消 Task |
| `tasks/subscribe` | 订阅 Task 状态更新 (SSE) |
| `tasks/pushNotificationConfig/set` | 设置推送通知 |
| `tasks/pushNotificationConfig/get` | 获取推送通知配置 |

### AgentCard v1.0

```json
{
  "name": "hermes-nas",
  "description": "A2A Bridge Agent — hermes-nas (hermes)，支持 chat/web_search/coding/analysis 任务类型",
  "supportedInterfaces": [
    {
      "url": "http://localhost:8643",
      "protocolBinding": "json-rpc",
      "protocolVersion": "1.0"
    }
  ],
  "capabilities": {
    "streaming": true,
    "pushNotifications": true,
    "extendedAgentCard": false
  },
  "provider": {
    "organization": "Nous Research",
    "url": "https://hermes-agent.nousresearch.com"
  },
  "skills": [
    {"id": "chat", "name": "AI 对话", "description": "通用 AI 对话助手", "tags": ["hermes", "conversation"]},
    {"id": "coding", "name": "代码开发", "description": "代码编写、调试与优化", "tags": ["hermes", "code"]},
    {"id": "skill_learning", "name": "技能学习", "description": "从交互中学习新技能", "tags": ["hermes", "learning"]}
  ],
  "securitySchemes": [
    {"id": "api_key", "apiKey": {"in": "header", "name": "Authorization"}}
  ],
  "securityRequirements": [{"api_key": []}],
  "extensions": [
    {"uri": "https://hermes-agent.nousresearch.com/extensions/mcp", "description": "MCP 桥接支持"},
    {"uri": "https://hermes-agent.nousresearch.com/extensions/hiacp", "description": "HIACP 协议兼容"}
  ]
}
```

---

## 配置说明

| 环境变量 | 默认值 | 说明 |
|---------|--------|------|
| `A2A_PORT` | `8643` | 监听端口 |
| `A2A_PEER_URL` | 空 | 对端地址（用于主动发送，不配则只收不发） |
| `A2A_NAME` | `HOSTNAME` | 节点名称，响应中标识身份 |
| `A2A_AGENT_TYPE` | `generic` | Agent 类型：`hermes` / `qwenpaw` / `generic` |
| `AI_PROVIDER_API_KEY` | — | AI API Key（从环境变量或 `.env` 读取） |
| `AI_PROVIDER_BASE_URL` | `https://api.minimaxi.com/anthropic` | AI API 地址 |
| `A2A_MODEL` | `gpt-4o` | AI 模型 |
| `A2A_MAX_TOKENS` | `4096` | 最大 token 数 |
| `A2A_IDEMPOTENCY_DB` | `/tmp/a2a_idempotency_{port}.db` | 幂等数据库路径 |
| `A2A_SESSION_DB` | `/tmp/a2a_sessions_{port}.db` | 会话数据库路径 |
| `A2A_ENV_PATH` | `.env` | .env 文件路径（docker 挂载用） |

---

## API 端点

### A2A v1.0 JSON-RPC 端点

| Method | Path | 说明 |
|--------|------|------|
| POST | `/` | JSON-RPC 2.0 入口（所有 A2A 方法） |
| POST | `/a2a` | JSON-RPC 2.0 入口（兼容路径） |
| GET | `/.well-known/agent.json` | Agent Card (A2A v1.0 Well-Known) |
| GET | `/a2a/.well-known/agent.json` | Agent Card 别名 |

### 旧版兼容端点 (v1.x)

| Method | Path | 说明 |
|--------|------|------|
| POST | `/send` | 主动向对端发送任务（自动转换为 JSON-RPC） |
| GET | `/a2a/{task_id}` | 查询任务状态 |
| GET | `/tasks` | 列出最近任务（支持 `?status=` 过滤，`?limit=`/`?offset=` 分页） |
| POST | `/report` | 接收对端工作汇报 |
| GET | `/health` | 健康检查（包含 agentCardUrl） |
| GET | `/ready` | K8s 就绪探针 |
| GET | `/live` | K8s 存活探针 |
| GET | `/capabilities` | 支持的特性列表 |

---

## 平台适配器

### Hermes Agent

```bash
A2A_AGENT_TYPE=hermes python a2a.py
```

- Provider: Nous Research
- 扩展: MCP 桥接 + HIACP 协议兼容
- 特有技能: `skill_learning`（从交互中学习新技能）
- System Prompt: 包含持久记忆、技能学习提示

### QwenPaw

```bash
A2A_AGENT_TYPE=qwenpaw python a2a.py
```

- Provider: AgentScope (Alibaba)
- 扩展: ACP 协议兼容 + MCP 集成
- 特有技能: `mission`（自动拆解复杂任务为子任务）
- System Prompt: 包含多智能体协作、记忆进化提示

### 自定义适配器

在 `a2a.py` 中继承 `AgentAdapter` 类，实现以下方法：

```python
class MyAdapter(AgentAdapter):
    def get_system_prompt(self, task_type, context) -> str: ...
    def get_skills(self) -> List[AgentSkill]: ...
    def get_provider(self) -> Optional[Dict]: ...
    def get_extensions(self) -> List[Dict]: ...
    def resolve_task_type(self, message, metadata) -> str: ...
```

---

## Docker 部署

```yaml
# docker-compose.yml
services:
  hermes-node:
    image: python:3.11-slim
    ports:
      - "8643:8643"
    environment:
      A2A_PORT: 8643
      A2A_PEER_URL: http://qwenpaw-node:8644
      A2A_AGENT_TYPE: hermes
      AI_PROVIDER_API_KEY: ${AI_PROVIDER_API_KEY}
    volumes:
      - ./.env:/app/.env:ro
    working_dir: /app
    command: >-
      bash -c "pip install fastapi uvicorn httpx && python a2a.py"

  qwenpaw-node:
    image: python:3.11-slim
    ports:
      - "8644:8644"
    environment:
      A2A_PORT: 8644
      A2A_NAME: qwenpaw-node
      A2A_PEER_URL: http://hermes-node:8643
      A2A_AGENT_TYPE: qwenpaw
      AI_PROVIDER_API_KEY: ${AI_PROVIDER_API_KEY}
    volumes:
      - ./.env:/app/.env:ro
    working_dir: /app
    command: >-
      bash -c "pip install fastapi uvicorn httpx && python a2a.py"
```

---

## 健康检查脚本

```bash
scripts/healthcheck.sh 8643
# [OK] port=8643 name=hermes-nas peer=http://192.168.20.252:8644
# exit 0=健康，1=不健康
```

---

## 目录结构

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── scripts/
│   └── healthcheck.sh
└── a2a.py              # 一体化主程序（A2A v1.0 + 适配器 + 旧版兼容）
```

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| **v2.0.0** | 2026-06-16 | **重构对齐 A2A v1.0**：JSON-RPC 2.0 协议绑定；8态 Task 状态机；SSE 流式；AgentCard v1.0；推送通知；Hermes/QwenPaw 适配器；旧版端点兼容 |
| v1.3.0 | 2026-06-01 | `/tasks` 列表端点；`/send` 默认 `sync=false`；锁版本；healthcheck 脚本 |
| v1.2.3 | 2026-06-01 | 修 _get_local_ip 写死对端 IP bug |
| v1.2.2 | 2026-05-28 | sync 参数；reply_to 回调；/report 端点 |
| v1.2.1 | 2026-05-28 | 修复重复 app 实例导致路由 404 |
| v1.2.0 | 2026-05-28 | 移除 Header 认证；修复 ping bug；task_result 中继 |
| v1.1.0 | 2026-05-26 | Agent Card + 客户端认证 |
| v1.0.0 | 2026-05-26 | 一体化通用版本 |
| v0.1.0.0 | 2026-05-12 | 初始版本 |

---

## 扩展方向

- [ ] gRPC 协议绑定 (A2A v1.0 Layer 3)
- [ ] HTTP+JSON/REST 绑定 (A2A v1.0 Layer 3)
- [ ] AgentCard JWS 签名验证
- [ ] OAuth2 / mTLS / DID 认证
- [ ] 多 Agent 路由（N > 2）
- [ ] MCP Server 模式（暴露为 MCP 工具）
