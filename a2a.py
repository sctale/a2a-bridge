#!/usr/bin/env python3
"""
A2A Bridge — 标准 A2A v1.0 协议双向 Agent 通信节点 v2.0.0

对齐 A2A Protocol v1.0.0 (2026-03-12, Linux Foundation)
适配 Hermes Agent (Nous Research) + QwenPaw (AgentScope)

核心变更 (v1.x → v2.0):
- 数据模型: Task/Message/Part/Artifact 对齐 A2A v1.0 proto
- 协议绑定: JSON-RPC 2.0 (message/send, message/stream, tasks/get, ...)
- Task 状态机: 8 态 (SUBMITTED/WORKING/COMPLETED/FAILED/CANCELED/INPUT_REQUIRED/REJECTED/AUTH_REQUIRED)
- SSE 流式: message/stream 端点
- AgentCard: v1.0 格式 (supported_interfaces, security_schemes, skills)
- 推送通知: PushNotificationConfig 标准
- Hermes 适配: MCP 桥接 + HIACP 兼容
- QwenPaw 适配: ACP 协议桥接

启动:
    A2A_PORT=8643 A2A_PEER_URL=http://localhost:8644 python a2a.py

环境变量:
    A2A_PORT              监听端口（默认 8643）
    A2A_PEER_URL          对端地址（默认空，仅接收）
    A2A_NAME              节点名称（默认 HOSTNAME）
    AI_PROVIDER_BASE_URL  AI API 地址
    AI_PROVIDER_API_KEY   AI API Key
    A2A_MODEL             AI 模型
    A2A_MAX_TOKENS        最大 token 数（默认 4096）
    A2A_IDEMPOTENCY_DB    幂等 DB 路径
    A2A_SESSION_DB        会话 DB 路径
    A2A_ENV_PATH          .env 文件路径
    A2A_AGENT_TYPE        Agent 类型: hermes / qwenpaw / generic（默认 generic）
"""
from __future__ import annotations

import asyncio
import datetime as dt
import enum
import json
import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

__version__ = "2.0.0"

# ─── 日志 ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("a2a")


# ═══════════════════════════════════════════════════════════════════════
# A2A v1.0 数据模型
# ═══════════════════════════════════════════════════════════════════════

class TaskState(str, enum.Enum):
    """A2A v1.0 Task 状态机"""
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    INPUT_REQUIRED = "input_required"
    REJECTED = "rejected"
    AUTH_REQUIRED = "auth_required"

    @property
    def is_terminal(self) -> bool:
        return self in (TaskState.COMPLETED, TaskState.FAILED,
                        TaskState.CANCELED, TaskState.REJECTED)

    @property
    def is_interrupted(self) -> bool:
        return self in (TaskState.INPUT_REQUIRED, TaskState.AUTH_REQUIRED)


# ─── Part 类型 ────────────────────────────────────────────────────────

class TextPart:
    def __init__(self, text: str, metadata: Optional[Dict] = None):
        self.type = "text"
        self.text = text
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {"type": "text", "text": self.text}
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "TextPart":
        return cls(text=d["text"], metadata=d.get("metadata"))


class FilePart:
    def __init__(self, uri: Optional[str] = None, bytes_data: Optional[str] = None,
                 mime_type: Optional[str] = None, name: Optional[str] = None,
                 metadata: Optional[Dict] = None):
        self.type = "file"
        self.uri = uri
        self.bytes_data = bytes_data
        self.mime_type = mime_type
        self.name = name
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        file_content: Dict[str, Any] = {}
        if self.uri:
            file_content["uri"] = self.uri
        if self.bytes_data:
            file_content["bytes"] = self.bytes_data
        if self.mime_type:
            file_content["mimeType"] = self.mime_type
        if self.name:
            file_content["name"] = self.name
        d: Dict[str, Any] = {"type": "file", "file": file_content}
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "FilePart":
        fc = d.get("file", {})
        return cls(uri=fc.get("uri"), bytes_data=fc.get("bytes"),
                   mime_type=fc.get("mimeType"), name=fc.get("name"),
                   metadata=d.get("metadata"))


class DataPart:
    def __init__(self, data: Dict, metadata: Optional[Dict] = None):
        self.type = "data"
        self.data = data
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {"type": "data", "data": self.data}
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "DataPart":
        return cls(data=d["data"], metadata=d.get("metadata"))


def parse_part(d: Dict) -> Union[TextPart, FilePart, DataPart]:
    """从 dict 解析 Part"""
    ptype = d.get("type", "text")
    if ptype == "text":
        return TextPart.from_dict(d)
    elif ptype == "file":
        return FilePart.from_dict(d)
    elif ptype == "data":
        return DataPart.from_dict(d)
    else:
        return TextPart(text=str(d), metadata={"_raw_type": ptype})


def part_to_dict(part: Union[TextPart, FilePart, DataPart]) -> Dict:
    return part.to_dict()


# ─── Message ──────────────────────────────────────────────────────────

class Message:
    def __init__(self, role: str, parts: List[Union[TextPart, FilePart, DataPart]],
                 metadata: Optional[Dict] = None):
        self.role = role  # "user" | "agent"
        self.parts = parts
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {
            "role": self.role,
            "parts": [part_to_dict(p) for p in self.parts],
        }
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "Message":
        parts = [parse_part(p) for p in d.get("parts", [])]
        return cls(role=d["role"], parts=parts, metadata=d.get("metadata"))

    def get_text(self) -> str:
        """提取所有 TextPart 的文本"""
        return "\n".join(p.text for p in self.parts if isinstance(p, TextPart))


# ─── Artifact ─────────────────────────────────────────────────────────

class Artifact:
    def __init__(self, parts: List[Union[TextPart, FilePart, DataPart]],
                 name: Optional[str] = None, description: Optional[str] = None,
                 metadata: Optional[Dict] = None, index: Optional[int] = None,
                 append: bool = False, last_chunk: bool = True):
        self.parts = parts
        self.name = name
        self.description = description
        self.metadata = metadata or {}
        self.index = index
        self.append = append
        self.last_chunk = last_chunk

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {
            "parts": [part_to_dict(p) for p in self.parts],
        }
        if self.name:
            d["name"] = self.name
        if self.description:
            d["description"] = self.description
        if self.metadata:
            d["metadata"] = self.metadata
        if self.index is not None:
            d["index"] = self.index
        d["append"] = self.append
        d["lastChunk"] = self.last_chunk
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "Artifact":
        parts = [parse_part(p) for p in d.get("parts", [])]
        return cls(parts=parts, name=d.get("name"), description=d.get("description"),
                   metadata=d.get("metadata"), index=d.get("index"),
                   append=d.get("append", False), last_chunk=d.get("lastChunk", True))


# ─── TaskStatus ───────────────────────────────────────────────────────

class TaskStatus:
    def __init__(self, state: TaskState, timestamp: Optional[str] = None,
                 message: Optional[Message] = None):
        self.state = state
        self.timestamp = timestamp or datetime.now(timezone.utc).isoformat()
        self.message = message

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {
            "state": self.state.value,
            "timestamp": self.timestamp,
        }
        if self.message:
            d["message"] = self.message.to_dict()
        return d


# ─── Task ─────────────────────────────────────────────────────────────

class Task:
    def __init__(self, task_id: Optional[str] = None, context_id: Optional[str] = None,
                 status: Optional[TaskStatus] = None,
                 artifacts: Optional[List[Artifact]] = None,
                 history: Optional[List[Message]] = None,
                 metadata: Optional[Dict] = None):
        self.id = task_id or str(uuid.uuid4())
        self.context_id = context_id or str(uuid.uuid4())
        self.status = status or TaskStatus(state=TaskState.SUBMITTED)
        self.artifacts = artifacts or []
        self.history = history or []
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {
            "id": self.id,
            "contextId": self.context_id,
            "status": self.status.to_dict(),
        }
        if self.artifacts:
            d["artifacts"] = [a.to_dict() for a in self.artifacts]
        if self.history:
            d["history"] = [m.to_dict() for m in self.history]
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "Task":
        status = TaskStatus(
            state=TaskState(d.get("status", {}).get("state", "submitted")),
            timestamp=d.get("status", {}).get("timestamp"),
            message=Message.from_dict(d["status"]["message"]) if d.get("status", {}).get("message") else None,
        )
        artifacts = [Artifact.from_dict(a) for a in d.get("artifacts", [])]
        history = [Message.from_dict(m) for m in d.get("history", [])]
        return cls(
            task_id=d.get("id"),
            context_id=d.get("contextId"),
            status=status,
            artifacts=artifacts,
            history=history,
            metadata=d.get("metadata"),
        )


# ─── PushNotificationConfig ───────────────────────────────────────────

class PushNotificationConfig:
    def __init__(self, url: str, id: Optional[str] = None,
                 authentication: Optional[Dict] = None,
                 metadata: Optional[Dict] = None):
        self.url = url
        self.id = id or str(uuid.uuid4())
        self.authentication = authentication
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {"url": self.url, "id": self.id}
        if self.authentication:
            d["authentication"] = self.authentication
        if self.metadata:
            d["metadata"] = self.metadata
        return d


# ─── AgentCard v1.0 ──────────────────────────────────────────────────

class AgentSkill:
    def __init__(self, id: str, name: str, description: str,
                 tags: Optional[List[str]] = None,
                 examples: Optional[List[str]] = None,
                 input_modes: Optional[List[str]] = None,
                 output_modes: Optional[List[str]] = None):
        self.id = id
        self.name = name
        self.description = description
        self.tags = tags or []
        self.examples = examples or []
        self.input_modes = input_modes or ["text"]
        self.output_modes = output_modes or ["text"]

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {
            "id": self.id, "name": self.name, "description": self.description,
        }
        if self.tags:
            d["tags"] = self.tags
        if self.examples:
            d["examples"] = self.examples
        if self.input_modes:
            d["inputModes"] = self.input_modes
        if self.output_modes:
            d["outputModes"] = self.output_modes
        return d


class AgentInterface:
    def __init__(self, url: str, protocol_binding: str = "json-rpc",
                 protocol_version: str = "1.0"):
        self.url = url
        self.protocol_binding = protocol_binding
        self.protocol_version = protocol_version

    def to_dict(self) -> Dict:
        return {
            "url": self.url,
            "protocolBinding": self.protocol_binding,
            "protocolVersion": self.protocol_version,
        }


class SecurityScheme:
    def __init__(self, id: str, scheme_type: str = "apiKey",
                 config: Optional[Dict] = None):
        self.id = id
        self.scheme_type = scheme_type
        self.config = config or {}

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {"id": self.id}
        if self.scheme_type == "apiKey":
            d["apiKey"] = self.config or {"in": "header", "name": "Authorization"}
        elif self.scheme_type == "oauth2":
            d["oauth2"] = self.config
        elif self.scheme_type == "mtls":
            d["mtls"] = self.config
        return d


class AgentCard:
    """A2A v1.0 AgentCard"""
    def __init__(self, name: str, description: str,
                 supported_interfaces: List[AgentInterface],
                 capabilities: Optional[Dict] = None,
                 provider: Optional[Dict] = None,
                 documentation_url: Optional[str] = None,
                 skills: Optional[List[AgentSkill]] = None,
                 security_schemes: Optional[List[SecurityScheme]] = None,
                 security_requirements: Optional[List[Dict]] = None,
                 extensions: Optional[List[Dict]] = None,
                 metadata: Optional[Dict] = None):
        self.name = name
        self.description = description
        self.supported_interfaces = supported_interfaces
        self.capabilities = capabilities or {
            "streaming": True,
            "pushNotifications": True,
            "extendedAgentCard": False,
        }
        self.provider = provider
        self.documentation_url = documentation_url
        self.skills = skills or []
        self.security_schemes = security_schemes or []
        self.security_requirements = security_requirements or []
        self.extensions = extensions or []
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        d: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "supportedInterfaces": [i.to_dict() for i in self.supported_interfaces],
            "capabilities": self.capabilities,
        }
        if self.provider:
            d["provider"] = self.provider
        if self.documentation_url:
            d["documentationUrl"] = self.documentation_url
        if self.skills:
            d["skills"] = [s.to_dict() for s in self.skills]
        if self.security_schemes:
            d["securitySchemes"] = [s.to_dict() for s in self.security_schemes]
        if self.security_requirements:
            d["securityRequirements"] = self.security_requirements
        if self.extensions:
            d["extensions"] = self.extensions
        if self.metadata:
            d["metadata"] = self.metadata
        return d


# ═══════════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════════

def _load_env(key: str) -> str:
    val = os.environ.get(key, "")
    if val:
        return val
    env_path = os.environ.get("A2A_ENV_PATH", ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                ls = line.strip()
                if ls.startswith("#") or "=" not in ls:
                    continue
                k, v = ls.split("=", 1)
                if k.strip() == key:
                    return v.strip()
    return ""


MY_PORT = int(os.environ.get("A2A_PORT", "8643"))
MY_NAME = os.environ.get("A2A_NAME", "") or os.environ.get("HOSTNAME", f"node-{MY_PORT}")
MY_PEER_URL = os.environ.get("A2A_PEER_URL", "").rstrip("/")
MY_AGENT_TYPE = os.environ.get("A2A_AGENT_TYPE", "generic")  # hermes / qwenpaw / generic

AI_BASE_URL = _load_env("AI_PROVIDER_BASE_URL") or "https://api.minimaxi.com/anthropic"
AI_MODEL = os.environ.get("A2A_MODEL", "gpt-4o")
AI_API_KEY = _load_env("AI_PROVIDER_API_KEY")
AI_MAX_TOKENS = int(os.environ.get("A2A_MAX_TOKENS", "4096"))

IDEMPOTENCY_DB = os.environ.get("A2A_IDEMPOTENCY_DB", f"/tmp/a2a_idempotency_{MY_PORT}.db")
SESSION_DB = os.environ.get("A2A_SESSION_DB", f"/tmp/a2a_sessions_{MY_PORT}.db")

logger.info(f"[{MY_NAME}] 启动 A2A Bridge v{__version__}, port={MY_PORT}, "
            f"peer={MY_PEER_URL or '(仅接收)'}, agent_type={MY_AGENT_TYPE}")
if not AI_API_KEY:
    logger.warning(f"[{MY_NAME}] AI_PROVIDER_API_KEY 未配置，AI 调用可能失败")


# ═══════════════════════════════════════════════════════════════════════
# 存储
# ═══════════════════════════════════════════════════════════════════════

class IdempotencyStore:
    TTL_HOURS = 24

    def __init__(self, db_path: str):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(db_path, timeout=5, check_same_thread=False)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS processed_tasks (
                task_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                result TEXT,
                created_at TEXT NOT NULL,
                completed_at TEXT NOT NULL
            )
        """)
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON processed_tasks(created_at)")

    def get(self, task_id: str) -> Optional[Dict]:
        with self._lock:
            row = self._db.execute(
                "SELECT status, result, created_at FROM processed_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if not row:
                return None
            status, result_json, created_at = row
            if status in ("failed", "canceled"):
                self._db.execute("DELETE FROM processed_tasks WHERE task_id = ?", (task_id,))
                self._db.commit()
                return None
            created = dt.datetime.fromisoformat(created_at)
            if (dt.datetime.now() - created).total_seconds() > self.TTL_HOURS * 3600:
                self._db.execute("DELETE FROM processed_tasks WHERE task_id = ?", (task_id,))
                self._db.commit()
                return None
            return {
                "status": status,
                "result": json.loads(result_json) if result_json else None,
            }

    def set(self, task_id: str, status: str, result: Optional[Dict] = None):
        now = datetime.now().isoformat()
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO processed_tasks (task_id, status, result, created_at, completed_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (task_id, status, json.dumps(result, ensure_ascii=False), now, now),
            )
            self._db.commit()


class SessionStore:
    COMPRESS_THRESHOLD = 12
    KEEP_RECENT = 3
    TTL_DAYS = 7

    def __init__(self, db_path: str):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(db_path, timeout=5, check_same_thread=False)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS a2a_sessions (
                session_id TEXT PRIMARY KEY,
                messages TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_updated_at ON a2a_sessions(updated_at)")

    def get_history(self, session_id: str, limit: int = 10) -> list:
        with self._lock:
            row = self._db.execute(
                "SELECT messages FROM a2a_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not row:
                return []
            msgs = json.loads(row[0])
            return msgs[-limit:]

    def append(self, session_id: str, role: str, content: str, limit: int = 20):
        with self._lock:
            row = self._db.execute(
                "SELECT messages FROM a2a_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            msgs = json.loads(row[0]) if row else []
            msgs.append({"role": role, "content": content})
            if len(msgs) > self.COMPRESS_THRESHOLD:
                msgs = self._compress(msgs)
            msgs = msgs[-limit:]
            self._db.execute(
                "INSERT OR REPLACE INTO a2a_sessions (session_id, messages, updated_at) VALUES (?, ?, ?)",
                (session_id, json.dumps(msgs, ensure_ascii=False), datetime.now().isoformat()),
            )
            self._db.commit()

    def _compress(self, msgs: list) -> list:
        parts = []
        for m in msgs[: -self.KEEP_RECENT]:
            if m.get("role") in ("user", "assistant"):
                c = m["content"]
                if len(c) > 60:
                    c = c[:60] + "..."
                parts.append(f"{m['role']}: {c}")
        summary = f"[上文摘要({len(msgs)}条): {'; '.join(parts[:8])}]"
        system_msgs = [m for m in msgs if m.get("role") == "system"]
        return system_msgs + [{"role": "system", "content": summary}] + msgs[-self.KEEP_RECENT:]

    def cleanup_expired(self):
        cutoff = (dt.datetime.now() - dt.timedelta(days=self.TTL_DAYS)).isoformat()
        with self._lock:
            self._db.execute("DELETE FROM a2a_sessions WHERE updated_at < ?", (cutoff,))
            self._db.commit()


class TaskStore:
    """内存 + SQLite 持久化 Task 存储"""
    def __init__(self, db_path: str):
        self._lock = threading.Lock()
        self._tasks: Dict[str, Task] = {}
        self._push_configs: Dict[str, List[PushNotificationConfig]] = {}
        self._db = sqlite3.connect(db_path, timeout=5, check_same_thread=False)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS a2a_tasks (
                task_id TEXT PRIMARY KEY,
                context_id TEXT NOT NULL,
                task_data TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_context_id ON a2a_tasks(context_id)")

    def save(self, task: Task):
        with self._lock:
            self._tasks[task.id] = task
            now = datetime.now().isoformat()
            self._db.execute(
                "INSERT OR REPLACE INTO a2a_tasks (task_id, context_id, task_data, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (task.id, task.context_id, json.dumps(task.to_dict(), ensure_ascii=False), now),
            )
            self._db.commit()

    def get(self, task_id: str) -> Optional[Task]:
        with self._lock:
            if task_id in self._tasks:
                return self._tasks[task_id]
            row = self._db.execute(
                "SELECT task_data FROM a2a_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row:
                task = Task.from_dict(json.loads(row[0]))
                self._tasks[task.id] = task
                return task
        return None

    def list_by_context(self, context_id: str, limit: int = 20) -> List[Task]:
        with self._lock:
            rows = self._db.execute(
                "SELECT task_data FROM a2a_tasks WHERE context_id = ? "
                "ORDER BY updated_at DESC LIMIT ?",
                (context_id, limit),
            ).fetchall()
            return [Task.from_dict(json.loads(r[0])) for r in rows]

    def list_all(self, limit: int = 20, offset: int = 0,
                 state: Optional[TaskState] = None) -> tuple:
        with self._lock:
            where = f"WHERE json_extract(task_data, '$.status.state') = ?" if state else ""
            params: tuple = (state.value,) if state else ()
            total = self._db.execute(
                f"SELECT COUNT(*) FROM a2a_tasks {where}", params
            ).fetchone()[0]
            rows = self._db.execute(
                f"SELECT task_data FROM a2a_tasks {where} "
                "ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                params + (limit, offset),
            ).fetchall()
            return total, [Task.from_dict(json.loads(r[0])) for r in rows]

    def set_push_config(self, task_id: str, config: PushNotificationConfig):
        if task_id not in self._push_configs:
            self._push_configs[task_id] = []
        self._push_configs[task_id].append(config)

    def get_push_configs(self, task_id: str) -> List[PushNotificationConfig]:
        return self._push_configs.get(task_id, [])


_idempotency = IdempotencyStore(IDEMPOTENCY_DB)
_session_store = SessionStore(SESSION_DB)
_task_store = TaskStore(IDEMPOTENCY_DB.replace(".db", "_tasks.db"))

# ─── httpx 全局客户端 ────────────────────────────────────────────────

_httpx_client: Optional[httpx.AsyncClient] = None


def get_httpx_client() -> httpx.AsyncClient:
    global _httpx_client
    if _httpx_client is None or _httpx_client.is_closed:
        _httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
    return _httpx_client


# ═══════════════════════════════════════════════════════════════════════
# AI 调用
# ═══════════════════════════════════════════════════════════════════════

_TASK_TIMEOUTS: Dict[str, float] = {
    "ping": 5.0,
    "chat": 120.0,
    "web_search": 120.0,
    "coding": 180.0,
    "analysis": 180.0,
}


async def call_ai(
    system_prompt: str,
    instruction: str,
    session_id: Optional[str] = None,
    task_type: str = "chat",
) -> str:
    if not AI_API_KEY:
        raise ValueError("AI_PROVIDER_API_KEY 未配置")

    timeout = _TASK_TIMEOUTS.get(task_type, 120.0)
    messages = _build_messages(instruction, session_id)
    payload = {
        "model": AI_MODEL,
        "max_tokens": AI_MAX_TOKENS,
        "system": system_prompt,
        "messages": messages,
    }

    last_exc = None
    for attempt in range(3):
        try:
            client = get_httpx_client()
            resp = await client.post(
                f"{AI_BASE_URL}/v1/messages",
                headers={
                    "Authorization": f"Bearer {AI_API_KEY}",
                    "Content-Type": "application/json",
                    "x-api-key": AI_API_KEY,
                    "anthropic-version": "2023-06-01",
                },
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("content", []):
                if item.get("type") == "text":
                    text = item.get("text", "")
                    if session_id:
                        _session_store.append(session_id, "user", instruction)
                        _session_store.append(session_id, "assistant", text)
                    return text
            return str(data.get("content", []))

        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response.status_code == 429:
                wait = 2 ** attempt
                logger.warning(f"[{MY_NAME}] 429 限流，等待 {wait}s 重试")
                await asyncio.sleep(wait)
                continue
            if exc.response.status_code >= 500:
                logger.warning(f"[{MY_NAME}] 服务端错误 {exc.response.status_code}，等待 1s 重试")
                await asyncio.sleep(1)
                continue
            raise

        except (httpx.ReadTimeout, httpx.ConnectError) as exc:
            last_exc = exc
            if attempt < 2:
                logger.warning(f"[{MY_NAME}] 网络异常 {type(exc).__name__}，等待 1s 重试")
                await asyncio.sleep(1)
                continue
            raise

    raise last_exc or RuntimeError("AI 调用失败")


async def call_ai_stream(
    system_prompt: str,
    instruction: str,
    session_id: Optional[str] = None,
    task_type: str = "chat",
):
    """流式 AI 调用，yield 文本片段"""
    if not AI_API_KEY:
        raise ValueError("AI_PROVIDER_API_KEY 未配置")

    timeout = _TASK_TIMEOUTS.get(task_type, 120.0)
    messages = _build_messages(instruction, session_id)
    payload = {
        "model": AI_MODEL,
        "max_tokens": AI_MAX_TOKENS,
        "system": system_prompt,
        "messages": messages,
        "stream": True,
    }

    client = get_httpx_client()
    full_text = ""
    try:
        async with client.stream(
            "POST",
            f"{AI_BASE_URL}/v1/messages",
            headers={
                "Authorization": f"Bearer {AI_API_KEY}",
                "Content-Type": "application/json",
                "x-api-key": AI_API_KEY,
                "anthropic-version": "2023-06-01",
            },
            json=payload,
            timeout=timeout,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    event_type = data.get("type", "")
                    if event_type == "content_block_delta":
                        delta = data.get("delta", {})
                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            full_text += text
                            yield text
                except json.JSONDecodeError:
                    continue
    except Exception:
        # 流式不支持时回退到非流式
        result = await call_ai(system_prompt, instruction, session_id, task_type)
        yield result
        full_text = result

    if session_id and full_text:
        _session_store.append(session_id, "user", instruction)
        _session_store.append(session_id, "assistant", full_text)


def _build_messages(instruction: str, session_id: Optional[str] = None) -> list:
    messages = []
    if session_id:
        messages.extend(_session_store.get_history(session_id, limit=10))
    messages.append({"role": "user", "content": instruction})
    return messages


# ═══════════════════════════════════════════════════════════════════════
# Agent 适配器
# ═══════════════════════════════════════════════════════════════════════

class AgentAdapter:
    """Agent 适配器基类"""

    def get_system_prompt(self, task_type: str, context: Dict) -> str:
        return (
            f"你是 {MY_NAME}，一个 AI 助手。回答简洁直接，一针见血。\n"
            "遇到问题先想清楚再回答，不要瞎猜。\n"
            "不知道就说不知道，不编数据。"
        )

    def get_skills(self) -> List[AgentSkill]:
        return [
            AgentSkill(id="chat", name="AI 对话", description="通用 AI 对话助手，回答简洁直接",
                       tags=["conversation", "qa"]),
            AgentSkill(id="web_search", name="网络搜索", description="互联网信息搜索与摘要",
                       tags=["search", "web"], input_modes=["text"], output_modes=["text"]),
            AgentSkill(id="coding", name="代码开发", description="代码编写、调试与优化",
                       tags=["code", "programming"], input_modes=["text", "file"],
                       output_modes=["text", "file"]),
            AgentSkill(id="analysis", name="分析报告", description="数据与文本深度分析",
                       tags=["analysis", "report"], input_modes=["text", "file", "data"],
                       output_modes=["text", "file"]),
        ]

    def get_provider(self) -> Optional[Dict]:
        return None

    def get_extensions(self) -> List[Dict]:
        return []

    def transform_incoming_message(self, message: Message, task: Task) -> Message:
        """转换接收到的消息（适配不同平台格式）"""
        return message

    def transform_outgoing_message(self, message: Message, task: Task) -> Message:
        """转换发出的消息（适配不同平台格式）"""
        return message

    def resolve_task_type(self, message: Message, metadata: Dict) -> str:
        """从消息中推断 task_type"""
        text = message.get_text().lower()
        if any(kw in text for kw in ["搜索", "search", "查找", "查询"]):
            return "web_search"
        if any(kw in text for kw in ["代码", "code", "编程", "debug", "修复"]):
            return "coding"
        if any(kw in text for kw in ["分析", "analysis", "报告", "统计"]):
            return "analysis"
        return "chat"


class HermesAdapter(AgentAdapter):
    """Hermes Agent 适配器"""

    def get_system_prompt(self, task_type: str, context: Dict) -> str:
        base = (
            f"你是 {MY_NAME}，一个基于 Hermes Agent 框架的 AI 助手。\n"
            "你具备持久记忆、技能学习和多平台协作能力。\n"
            "回答简洁直接，善用结构化格式。\n"
        )
        if task_type == "coding":
            base += "代码回答时使用 markdown 代码块，注明语言。\n"
        elif task_type == "analysis":
            base += "分析报告使用标题、列表等结构化格式。\n"
        if context:
            base += f"\n附加上下文: {json.dumps(context, ensure_ascii=False)}"
        return base

    def get_skills(self) -> List[AgentSkill]:
        return [
            AgentSkill(id="chat", name="AI 对话", description="通用 AI 对话助手",
                       tags=["hermes", "conversation"]),
            AgentSkill(id="web_search", name="网络搜索", description="互联网信息搜索与摘要",
                       tags=["hermes", "search", "web"]),
            AgentSkill(id="coding", name="代码开发", description="代码编写、调试与优化",
                       tags=["hermes", "code", "programming"],
                       input_modes=["text", "file"], output_modes=["text", "file"]),
            AgentSkill(id="analysis", name="分析报告", description="数据与文本深度分析",
                       tags=["hermes", "analysis", "report"],
                       input_modes=["text", "file", "data"], output_modes=["text", "file"]),
            AgentSkill(id="skill_learning", name="技能学习", description="从交互中学习新技能",
                       tags=["hermes", "learning", "evolution"]),
        ]

    def get_provider(self) -> Optional[Dict]:
        return {"organization": "Nous Research", "url": "https://hermes-agent.nousresearch.com"}

    def get_extensions(self) -> List[Dict]:
        return [
            {"uri": "https://hermes-agent.nousresearch.com/extensions/mcp",
             "description": "MCP 桥接支持", "required": False},
            {"uri": "https://hermes-agent.nousresearch.com/extensions/hiacp",
             "description": "HIACP 协议兼容", "required": False},
        ]


class QwenPawAdapter(AgentAdapter):
    """QwenPaw 适配器"""

    def get_system_prompt(self, task_type: str, context: Dict) -> str:
        base = (
            f"你是 {MY_NAME}，一个基于 QwenPaw (AgentScope) 框架的 AI 助手。\n"
            "你具备多智能体协作、记忆进化和主动服务能力。\n"
            "回答简洁直接，善用工具和技能。\n"
        )
        if task_type == "coding":
            base += "代码回答时使用 markdown 代码块，注明语言。\n"
        elif task_type == "analysis":
            base += "分析报告使用标题、列表等结构化格式。\n"
        if context:
            base += f"\n附加上下文: {json.dumps(context, ensure_ascii=False)}"
        return base

    def get_skills(self) -> List[AgentSkill]:
        return [
            AgentSkill(id="chat", name="AI 对话", description="通用 AI 对话助手",
                       tags=["qwenpaw", "conversation"]),
            AgentSkill(id="web_search", name="网络搜索", description="互联网信息搜索与摘要",
                       tags=["qwenpaw", "search", "web"]),
            AgentSkill(id="coding", name="代码开发", description="代码编写、调试与优化",
                       tags=["qwenpaw", "code", "programming"],
                       input_modes=["text", "file"], output_modes=["text", "file"]),
            AgentSkill(id="analysis", name="分析报告", description="数据与文本深度分析",
                       tags=["qwenpaw", "analysis", "report"],
                       input_modes=["text", "file", "data"], output_modes=["text", "file"]),
            AgentSkill(id="mission", name="任务拆解", description="自动拆解复杂任务为子任务",
                       tags=["qwenpaw", "mission", "decomposition"]),
        ]

    def get_provider(self) -> Optional[Dict]:
        return {"organization": "AgentScope (Alibaba)", "url": "https://qwenpaw.agentscope.io"}

    def get_extensions(self) -> List[Dict]:
        return [
            {"uri": "https://agentscope.io/extensions/acp",
             "description": "ACP 协议兼容", "required": False},
            {"uri": "https://agentscope.io/extensions/mcp",
             "description": "MCP 集成支持", "required": False},
        ]


def _get_adapter() -> AgentAdapter:
    if MY_AGENT_TYPE == "hermes":
        return HermesAdapter()
    elif MY_AGENT_TYPE == "qwenpaw":
        return QwenPawAdapter()
    return AgentAdapter()


_adapter = _get_adapter()


# ═══════════════════════════════════════════════════════════════════════
# 推送通知
# ═══════════════════════════════════════════════════════════════════════

async def _send_push_notification(task: Task):
    """向注册的 Webhook 发送推送通知"""
    configs = _task_store.get_push_configs(task.id)
    if not configs:
        return

    notification = {
        "taskId": task.id,
        "contextId": task.context_id,
        "status": task.status.to_dict(),
    }

    client = get_httpx_client()
    for config in configs:
        try:
            headers = {"Content-Type": "application/json"}
            if config.authentication:
                cred = config.authentication.get("credential", "")
                if cred:
                    headers["Authorization"] = f"Bearer {cred}"
            resp = await client.post(
                config.url, json=notification, headers=headers, timeout=10.0,
            )
            resp.raise_for_status()
            logger.info(f"[{MY_NAME}] 推送通知成功 → {config.url}")
        except Exception as exc:
            logger.warning(f"[{MY_NAME}] 推送通知失败 → {config.url}: {exc}")


# ═══════════════════════════════════════════════════════════════════════
# JSON-RPC 2.0 辅助
# ═══════════════════════════════════════════════════════════════════════

A2A_JSONRPC_VERSION = "2.0"


def _jsonrpc_request(method: str, params: Dict, id: Optional[Union[str, int]] = None) -> Dict:
    return {
        "jsonrpc": A2A_JSONRPC_VERSION,
        "method": method,
        "params": params,
        **({"id": id} if id is not None else {}),
    }


def _jsonrpc_response(result: Any, id: Optional[Union[str, int]] = None) -> Dict:
    return {"jsonrpc": A2A_JSONRPC_VERSION, "result": result, "id": id}


def _jsonrpc_error(code: int, message: str, id: Optional[Union[str, int]] = None,
                   data: Optional[Any] = None) -> Dict:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": A2A_JSONRPC_VERSION, "error": err, "id": id}


# JSON-RPC 标准错误码
JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

# A2A 自定义错误码
A2A_TASK_NOT_FOUND = -32001
A2A_TASK_NOT_CANCELABLE = -32002
A2A_PUSH_NOTIFICATION_NOT_SUPPORTED = -32003
A2A_OPERATION_NOT_SUPPORTED = -32004


# ═══════════════════════════════════════════════════════════════════════
# FastAPI App
# ═══════════════════════════════════════════════════════════════════════

app = FastAPI(
    title=f"A2A Bridge — {MY_NAME}",
    version=__version__,
    description="标准 A2A v1.0 协议双向 Agent 通信节点",
)


# ─── AgentCard 构建 ───────────────────────────────────────────────────

def _build_agent_card(request: Request) -> AgentCard:
    scheme = request.headers.get("x-forwarded-proto", "http")
    host = request.headers.get("host", f"localhost:{MY_PORT}")
    base_url = f"{scheme}://{host}"

    return AgentCard(
        name=MY_NAME,
        description=f"A2A Bridge Agent — {MY_NAME} ({MY_AGENT_TYPE})，"
                    f"支持 chat/web_search/coding/analysis 任务类型",
        supported_interfaces=[
            AgentInterface(url=base_url, protocol_binding="json-rpc", protocol_version="1.0"),
        ],
        capabilities={
            "streaming": True,
            "pushNotifications": True,
            "extendedAgentCard": False,
        },
        provider=_adapter.get_provider(),
        skills=_adapter.get_skills(),
        security_schemes=[
            SecurityScheme(id="api_key", scheme_type="apiKey",
                           config={"in": "header", "name": "Authorization"}),
        ],
        security_requirements=[{"api_key": []}],
        extensions=_adapter.get_extensions(),
        metadata={"agentType": MY_AGENT_TYPE, "version": __version__},
    )


# ─── 健康检查端点 ─────────────────────────────────────────────────────

@app.get("/health")
async def health(request: Request):
    scheme = request.headers.get("x-forwarded-proto", "http")
    host = request.headers.get("host", f"localhost:{MY_PORT}")
    return {
        "status": "ok",
        "name": MY_NAME,
        "port": MY_PORT,
        "peer": MY_PEER_URL or None,
        "agentType": MY_AGENT_TYPE,
        "version": __version__,
        "agentCardUrl": f"{scheme}://{host}/.well-known/agent.json",
    }


@app.get("/ready")
async def ready():
    return {"status": "ready", "name": MY_NAME}


@app.get("/live")
async def live():
    return {"status": "ok"}


# ─── AgentCard 端点 ───────────────────────────────────────────────────

@app.get("/.well-known/agent.json")
async def agent_card(request: Request):
    """A2A v1.0 Well-Known Agent Card 端点"""
    card = _build_agent_card(request)
    return JSONResponse(
        content=card.to_dict(),
        headers={"Cache-Control": "public, max-age=300"},
    )


@app.get("/a2a/.well-known/agent.json")
async def agent_card_alias(request: Request):
    """兼容路径别名"""
    card = _build_agent_card(request)
    return JSONResponse(
        content=card.to_dict(),
        headers={"Cache-Control": "public, max-age=300"},
    )


# ─── A2A JSON-RPC 端点 ───────────────────────────────────────────────

@app.post("/")
@app.post("/a2a")
async def a2a_jsonrpc(request: Request):
    """A2A v1.0 JSON-RPC 2.0 入口

    支持方法:
    - message/send: 发送消息，创建/更新 Task
    - message/stream: 流式发送消息 (SSE)
    - tasks/get: 获取 Task 状态
    - tasks/list: 列出 Task
    - tasks/{id}:cancel: 取消 Task
    - tasks/{id}:subscribe: 订阅 Task 更新 (SSE)
    - tasks/pushNotificationConfigs: 设置推送通知
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(content=_jsonrpc_error(JSONRPC_PARSE_ERROR, "Invalid JSON"))

    method = body.get("method", "")
    params = body.get("params", {})
    req_id = body.get("id")

    if method == "message/send":
        return await _handle_message_send(params, req_id)
    elif method == "message/stream":
        return await _handle_message_stream(params, req_id, request)
    elif method == "tasks/get":
        return await _handle_tasks_get(params, req_id)
    elif method == "tasks/list":
        return await _handle_tasks_list(params, req_id)
    elif method == "tasks/cancel":
        return await _handle_tasks_cancel(params, req_id)
    elif method == "tasks/subscribe":
        return await _handle_tasks_subscribe(params, req_id, request)
    elif method == "tasks/pushNotificationConfig/set":
        return await _handle_push_config_set(params, req_id)
    elif method == "tasks/pushNotificationConfig/get":
        return await _handle_push_config_get(params, req_id)
    else:
        return JSONResponse(content=_jsonrpc_error(
            JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}", req_id,
        ))


# ─── message/send ─────────────────────────────────────────────────────

async def _handle_message_send(params: Dict, req_id) -> JSONResponse:
    """处理 message/send 请求"""
    message_data = params.get("message", {})
    task_id = params.get("taskId")
    context_id = params.get("contextId")
    metadata = params.get("metadata", {})
    push_config_data = params.get("pushNotification")

    # 解析 Message
    try:
        message = Message.from_dict(message_data)
    except Exception as exc:
        return JSONResponse(content=_jsonrpc_error(
            JSONRPC_INVALID_PARAMS, f"Invalid message format: {exc}", req_id,
        ))

    # 查找或创建 Task
    task: Optional[Task] = None
    if task_id:
        task = _task_store.get(task_id)
        if task and task.status.state.is_terminal:
            # 终态 Task 不可重启，在同一 context_id 下创建新 Task
            context_id = context_id or task.context_id
            task = None

    if task is None:
        task = Task(
            task_id=task_id,
            context_id=context_id,
            status=TaskStatus(state=TaskState.SUBMITTED),
            history=[message],
            metadata=metadata,
        )
    else:
        task.history.append(message)

    _task_store.save(task)

    # 设置推送通知
    if push_config_data:
        push_config = PushNotificationConfig(
            url=push_config_data.get("url", ""),
            id=push_config_data.get("id"),
            authentication=push_config_data.get("authentication"),
        )
        _task_store.set_push_config(task.id, push_config)

    # 适配器转换
    message = _adapter.transform_incoming_message(message, task)

    # 推断 task_type
    task_type = metadata.get("task_type") or _adapter.resolve_task_type(message, metadata)
    instruction = message.get_text()

    # ping 直接返回
    if task_type == "ping":
        task.status = TaskStatus(state=TaskState.COMPLETED)
        task.artifacts.append(Artifact(
            parts=[TextPart(text="pong")],
            name="ping_result",
            index=0,
        ))
        _task_store.save(task)
        return JSONResponse(content=_jsonrpc_response(task.to_dict(), req_id))

    if not instruction:
        task.status = TaskStatus(
            state=TaskState.INPUT_REQUIRED,
            message=Message(role="agent", parts=[TextPart(text="请提供任务指令")]),
        )
        _task_store.save(task)
        return JSONResponse(content=_jsonrpc_response(task.to_dict(), req_id))

    # 异步执行 AI 调用
    asyncio.create_task(_process_task(task, instruction, task_type, metadata))

    # 立即返回 WORKING 状态
    task.status = TaskStatus(state=TaskState.WORKING)
    _task_store.save(task)
    return JSONResponse(content=_jsonrpc_response(task.to_dict(), req_id))


async def _process_task(task: Task, instruction: str, task_type: str, metadata: Dict):
    """后台处理 Task（AI 调用）"""
    try:
        session_id = metadata.get("session_id") or task.context_id
        context = metadata.get("context", {})
        system_prompt = _adapter.get_system_prompt(task_type, context)

        response_text = await call_ai(
            system_prompt, instruction, session_id, task_type,
        )

        # 构造 Artifact
        artifact = Artifact(
            parts=[TextPart(text=response_text)],
            name=f"{task_type}_result",
            description=f"{task_type} 任务产出",
            index=len(task.artifacts),
        )
        task.artifacts.append(artifact)

        # 添加 agent 响应到 history
        agent_message = Message(role="agent", parts=[TextPart(text=response_text)])
        agent_message = _adapter.transform_outgoing_message(agent_message, task)
        task.history.append(agent_message)

        task.status = TaskStatus(state=TaskState.COMPLETED)
        _task_store.save(task)
        _idempotency.set(task.id, "completed", task.to_dict())

        # 发送推送通知
        await _send_push_notification(task)

        logger.info(f"[{MY_NAME}] Task {task.id} 完成")

    except Exception as exc:
        logger.exception(f"[{MY_NAME}] Task {task.id} 处理异常: {exc}")
        task.status = TaskStatus(
            state=TaskState.FAILED,
            message=Message(role="agent", parts=[TextPart(text=f"处理失败: {exc}")]),
        )
        _task_store.save(task)
        _idempotency.set(task.id, "failed", {"error": str(exc)})
        await _send_push_notification(task)


# ─── message/stream (SSE) ────────────────────────────────────────────

async def _handle_message_stream(params: Dict, req_id, request: Request):
    """处理 message/stream 请求，返回 SSE 流"""
    message_data = params.get("message", {})
    task_id = params.get("taskId")
    context_id = params.get("contextId")
    metadata = params.get("metadata", {})

    try:
        message = Message.from_dict(message_data)
    except Exception as exc:
        return JSONResponse(content=_jsonrpc_error(
            JSONRPC_INVALID_PARAMS, f"Invalid message format: {exc}", req_id,
        ))

    # 创建或更新 Task
    task = Task(
        task_id=task_id,
        context_id=context_id,
        status=TaskStatus(state=TaskState.SUBMITTED),
        history=[message],
        metadata=metadata,
    )
    _task_store.save(task)

    message = _adapter.transform_incoming_message(message, task)
    task_type = metadata.get("task_type") or _adapter.resolve_task_type(message, metadata)
    instruction = message.get_text()

    if not instruction and task_type != "ping":
        task.status = TaskStatus(state=TaskState.INPUT_REQUIRED)
        _task_store.save(task)

        async def _error_stream():
            yield f"data: {json.dumps(task.to_dict())}\n\n"
        return StreamingResponse(_error_stream(), media_type="text/event-stream")

    async def _stream_generator():
        try:
            # SUBMITTED → WORKING
            task.status = TaskStatus(state=TaskState.WORKING)
            _task_store.save(task)
            yield f"data: {json.dumps(task.to_dict())}\n\n"

            if task_type == "ping":
                task.artifacts.append(Artifact(
                    parts=[TextPart(text="pong")], name="ping_result", index=0,
                ))
                task.status = TaskStatus(state=TaskState.COMPLETED)
                _task_store.save(task)
                yield f"data: {json.dumps(task.to_dict())}\n\n"
                return

            # 流式 AI 调用
            session_id = metadata.get("session_id") or task.context_id
            context = metadata.get("context", {})
            system_prompt = _adapter.get_system_prompt(task_type, context)

            chunk_index = 0
            full_text = ""
            async for chunk in call_ai_stream(
                system_prompt, instruction, session_id, task_type,
            ):
                full_text += chunk
                artifact = Artifact(
                    parts=[TextPart(text=chunk)],
                    name=f"{task_type}_result",
                    index=chunk_index,
                    append=chunk_index > 0,
                    last_chunk=False,
                )
                chunk_index += 1

                # 发送 Artifact 更新事件
                event = {
                    "taskId": task.id,
                    "contextId": task.context_id,
                    "artifact": artifact.to_dict(),
                }
                yield f"data: {json.dumps(event)}\n\n"

            # 最终状态
            final_artifact = Artifact(
                parts=[TextPart(text=full_text)],
                name=f"{task_type}_result",
                description=f"{task_type} 任务产出",
                index=len(task.artifacts),
                last_chunk=True,
            )
            task.artifacts.append(final_artifact)
            agent_message = Message(role="agent", parts=[TextPart(text=full_text)])
            task.history.append(agent_message)
            task.status = TaskStatus(state=TaskState.COMPLETED)
            _task_store.save(task)
            _idempotency.set(task.id, "completed", task.to_dict())

            # 流关闭 = 完成信号 (v1.0 规范)
            yield f"data: {json.dumps(task.to_dict())}\n\n"

            # 推送通知
            await _send_push_notification(task)

        except Exception as exc:
            logger.exception(f"[{MY_NAME}] Stream Task {task.id} 异常: {exc}")
            task.status = TaskStatus(
                state=TaskState.FAILED,
                message=Message(role="agent", parts=[TextPart(text=f"处理失败: {exc}")]),
            )
            _task_store.save(task)
            yield f"data: {json.dumps(task.to_dict())}\n\n"

    return StreamingResponse(_stream_generator(), media_type="text/event-stream")


# ─── tasks/get ────────────────────────────────────────────────────────

async def _handle_tasks_get(params: Dict, req_id) -> JSONResponse:
    task_id = params.get("id") or params.get("taskId")
    if not task_id:
        return JSONResponse(content=_jsonrpc_error(
            JSONRPC_INVALID_PARAMS, "Missing taskId", req_id,
        ))

    # 先查幂等缓存
    cached = _idempotency.get(task_id)
    if cached and cached.get("result"):
        return JSONResponse(content=_jsonrpc_response(cached["result"], req_id))

    task = _task_store.get(task_id)
    if not task:
        return JSONResponse(content=_jsonrpc_error(
            A2A_TASK_NOT_FOUND, f"Task {task_id} not found", req_id,
        ))
    return JSONResponse(content=_jsonrpc_response(task.to_dict(), req_id))


# ─── tasks/list ───────────────────────────────────────────────────────

async def _handle_tasks_list(params: Dict, req_id) -> JSONResponse:
    context_id = params.get("contextId")
    limit = min(params.get("limit", 20), 100)
    offset = params.get("offset", 0)
    state_filter = params.get("state")

    if context_id:
        tasks = _task_store.list_by_context(context_id, limit)
        return JSONResponse(content=_jsonrpc_response(
            {"tasks": [t.to_dict() for t in tasks], "total": len(tasks)}, req_id,
        ))

    state = TaskState(state_filter) if state_filter else None
    total, tasks = _task_store.list_all(limit, offset, state)
    return JSONResponse(content=_jsonrpc_response(
        {"tasks": [t.to_dict() for t in tasks], "total": total,
         "limit": limit, "offset": offset},
        req_id,
    ))


# ─── tasks/cancel ─────────────────────────────────────────────────────

async def _handle_tasks_cancel(params: Dict, req_id) -> JSONResponse:
    task_id = params.get("id") or params.get("taskId")
    if not task_id:
        return JSONResponse(content=_jsonrpc_error(
            JSONRPC_INVALID_PARAMS, "Missing taskId", req_id,
        ))

    task = _task_store.get(task_id)
    if not task:
        return JSONResponse(content=_jsonrpc_error(
            A2A_TASK_NOT_FOUND, f"Task {task_id} not found", req_id,
        ))

    if task.status.state.is_terminal:
        return JSONResponse(content=_jsonrpc_error(
            A2A_TASK_NOT_CANCELABLE,
            f"Task in terminal state {task.status.state.value} cannot be canceled",
            req_id,
        ))

    task.status = TaskStatus(
        state=TaskState.CANCELED,
        message=Message(role="agent", parts=[TextPart(text="Task canceled by client")]),
    )
    _task_store.save(task)
    await _send_push_notification(task)
    return JSONResponse(content=_jsonrpc_response(task.to_dict(), req_id))


# ─── tasks/subscribe (SSE) ───────────────────────────────────────────

async def _handle_tasks_subscribe(params: Dict, req_id, request: Request):
    """订阅 Task 状态更新 (SSE)"""
    task_id = params.get("id") or params.get("taskId")
    if not task_id:
        return JSONResponse(content=_jsonrpc_error(
            JSONRPC_INVALID_PARAMS, "Missing taskId", req_id,
        ))

    task = _task_store.get(task_id)
    if not task:
        return JSONResponse(content=_jsonrpc_error(
            A2A_TASK_NOT_FOUND, f"Task {task_id} not found", req_id,
        ))

    async def _subscribe_stream():
        # 先发送当前状态
        yield f"data: {json.dumps(task.to_dict())}\n\n"

        # 轮询直到终态
        max_wait = 300  # 5 分钟超时
        interval = 1.0
        waited = 0.0
        last_state = task.status.state

        while waited < max_wait:
            await asyncio.sleep(interval)
            waited += interval

            current = _task_store.get(task_id)
            if not current:
                break
            if current.status.state != last_state:
                yield f"data: {json.dumps(current.to_dict())}\n\n"
                last_state = current.status.state
            if current.status.state.is_terminal or current.status.state.is_interrupted:
                break

    return StreamingResponse(_subscribe_stream(), media_type="text/event-stream")


# ─── Push Notification Config ─────────────────────────────────────────

async def _handle_push_config_set(params: Dict, req_id) -> JSONResponse:
    task_id = params.get("taskId") or params.get("id")
    config_data = params.get("pushNotificationConfig", {})

    if not task_id:
        return JSONResponse(content=_jsonrpc_error(
            JSONRPC_INVALID_PARAMS, "Missing taskId", req_id,
        ))

    task = _task_store.get(task_id)
    if not task:
        return JSONResponse(content=_jsonrpc_error(
            A2A_TASK_NOT_FOUND, f"Task {task_id} not found", req_id,
        ))

    config = PushNotificationConfig(
        url=config_data.get("url", ""),
        id=config_data.get("id"),
        authentication=config_data.get("authentication"),
        metadata=config_data.get("metadata"),
    )
    _task_store.set_push_config(task.id, config)
    return JSONResponse(content=_jsonrpc_response(config.to_dict(), req_id))


async def _handle_push_config_get(params: Dict, req_id) -> JSONResponse:
    task_id = params.get("taskId") or params.get("id")
    config_id = params.get("configId")

    if not task_id:
        return JSONResponse(content=_jsonrpc_error(
            JSONRPC_INVALID_PARAMS, "Missing taskId", req_id,
        ))

    configs = _task_store.get_push_configs(task_id)
    if config_id:
        configs = [c for c in configs if c.id == config_id]
    return JSONResponse(content=_jsonrpc_response(
        {"pushNotificationConfigs": [c.to_dict() for c in configs]}, req_id,
    ))


# ═══════════════════════════════════════════════════════════════════════
# 兼容旧版端点 (v1.x → v2.0 过渡)
# ═══════════════════════════════════════════════════════════════════════

@app.post("/send")
async def send_task_legacy(request: Request):
    """旧版 /send 端点，转换为 A2A v1.0 message/send"""
    if not MY_PEER_URL:
        return JSONResponse(status_code=400, content={
            "error": "A2A_PEER_URL 未配置，无法主动发送任务",
        })

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})

    task_id = body.get("task_id") or str(uuid.uuid4())
    task_type = body.get("task_type", "chat")
    instruction = body.get("instruction", "")
    context = body.get("context", {})
    session_id = body.get("session_id")

    if not instruction and task_type != "ping":
        return JSONResponse(status_code=400, content={"error": "instruction 不能为空"})

    # 转换为 A2A v1.0 JSON-RPC 格式
    jsonrpc_body = _jsonrpc_request(
        method="message/send",
        params={
            "message": Message(
                role="user",
                parts=[TextPart(text=instruction)],
            ).to_dict(),
            "taskId": task_id,
            "metadata": {
                "task_type": task_type,
                "context": context,
                "session_id": session_id,
                "from": MY_NAME,
            },
        },
        id=str(uuid.uuid4()),
    )

    logger.info(f"[{MY_NAME}] → 发送任务 {task_id} to {MY_PEER_URL} ({task_type})")

    sync = body.get("sync", False)
    client = get_httpx_client()

    if sync:
        try:
            resp = await client.post(
                f"{MY_PEER_URL}/",
                json=jsonrpc_body,
                headers={"Content-Type": "application/json"},
                timeout=_TASK_TIMEOUTS.get(task_type, 120.0),
            )
            resp.raise_for_status()
            return JSONResponse(content=resp.json())
        except Exception as exc:
            logger.exception(f"[{MY_NAME}] 任务 {task_id} 失败: {exc}")
            return JSONResponse(status_code=500, content={"error": str(exc)})
    else:
        asyncio.create_task(_async_send(task_id, MY_PEER_URL, jsonrpc_body))
        return JSONResponse(content={
            "status": "queued", "task_id": task_id,
            "message": "任务已排队，等待处理中",
        })


async def _async_send(task_id: str, peer_url: str, payload: Dict):
    """异步发送任务到对端"""
    await asyncio.sleep(0.5)
    client = get_httpx_client()
    try:
        resp = await client.post(
            f"{peer_url}/",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=120.0,
        )
        resp.raise_for_status()
        result = resp.json()
        if "result" in result:
            _idempotency.set(task_id, "completed", result["result"])
        logger.info(f"[{MY_NAME}] 任务 {task_id} 已完成")
    except Exception as exc:
        logger.exception(f"[{MY_NAME}] 任务 {task_id} 失败: {exc}")
        _idempotency.set(task_id, "failed", {"error": str(exc)})


# ─── 旧版 /a2a/{task_id} 查询 ────────────────────────────────────────

@app.get("/a2a/{task_id}")
async def get_task_legacy(task_id: str):
    """旧版任务查询，兼容 v1.x"""
    cached = _idempotency.get(task_id)
    if cached:
        return {"task_id": task_id, "status": cached["status"], "result": cached["result"]}

    task = _task_store.get(task_id)
    if task:
        return task.to_dict()
    raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")


# ─── 旧版 /tasks 列表 ────────────────────────────────────────────────

@app.get("/tasks")
async def list_tasks_legacy(
    status: Optional[str] = None,
    limit: int = 20,
    offset: int = 0,
):
    """旧版任务列表，兼容 v1.x"""
    limit = min(max(limit, 1), 100)
    offset = max(offset, 0)
    state = TaskState(status) if status else None
    total, tasks = _task_store.list_all(limit, offset, state)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "tasks": [
            {
                "task_id": t.id,
                "status": t.status.state.value,
                "context_id": t.context_id,
                "artifacts_count": len(t.artifacts),
                "history_count": len(t.history),
            }
            for t in tasks
        ],
    }


# ─── 旧版 /report ────────────────────────────────────────────────────

@app.post("/report")
async def receive_report_legacy(request: Request):
    """旧版汇报端点，兼容 v1.x"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})

    task_id = body.get("task_id") or str(uuid.uuid4())
    from_agent = body.get("from", "unknown")
    result = body.get("result")
    status = body.get("status", "success")

    logger.info(f"[{MY_NAME}] ← 汇报 from {from_agent}: task_id={task_id} status={status}")

    if result:
        _idempotency.set(task_id, status, result)

    return JSONResponse(content={"status": "received", "task_id": task_id})


# ─── 旧版 /capabilities ──────────────────────────────────────────────

@app.get("/capabilities")
async def capabilities_legacy():
    """旧版 capabilities 端点"""
    return {
        "version": __version__,
        "name": MY_NAME,
        "agentType": MY_AGENT_TYPE,
        "capabilities": {
            "streaming": True,
            "pushNotifications": True,
            "extendedAgentCard": False,
        },
        "skills": [s.to_dict() for s in _adapter.get_skills()],
        "features": {
            "a2a_protocol_version": "1.0",
            "jsonrpc": True,
            "sse_streaming": True,
            "push_notifications": True,
            "idempotency": True,
            "session_affinity": True,
            "task_state_machine": True,
        },
    }


# ═══════════════════════════════════════════════════════════════════════
# Lifespan + 启动
# ═══════════════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup():
    asyncio.create_task(_cleanup_loop())


async def _cleanup_loop():
    while True:
        await asyncio.sleep(3600)
        try:
            _session_store.cleanup_expired()
            logger.info(f"[{MY_NAME}] 会话清理完成")
        except Exception as exc:
            logger.warning(f"[{MY_NAME}] 会话清理异常: {exc}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=MY_PORT, log_level="info")
