"""MCP server (stdio, standard library only) exposing the assistant as tools.

    python -m solution mcp --role support
    python -m solution mcp --role developer --user dev_17 --assigned-to dev_17

Transport: one JSON-RPC 2.0 message per line on stdin/stdout; logs go to stderr only.
Protocol: dual-era. Modern clients (2026-07-28) send per-request `_meta` and may call
`server/discover`; legacy clients (2024-11-05 .. 2025-11-25) open with `initialize`.

Access control (R5): the viewer identity is fixed by the operator on the command line
when the server starts. Tool arguments cannot set or change it, so an AI client (or text
inside a ticket) cannot ask for a developer fix. Every result passes through the same
`privacy.render_view` used by the `view` command; knowledge-base tools return only
public fields (developer-only text is split out at load time, see kb.py).
"""
import json
import re
import sys
import threading
import time
from datetime import datetime, timezone

from solution import privacy
from solution.config import INDEX_FILE, DEFAULT_TICKETS
from solution.retrieval import INDEX_VERSION, Retriever, build_index, load_index

SERVER_INFO = {"name": "erp-support-assistant", "version": "1.0.0"}
MODERN_VERSIONS = ["2026-07-28"]
LEGACY_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_SERVER = "io.modelcontextprotocol/serverInfo"

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
UNSUPPORTED_VERSION = -32022
MAX_QUERY_CHARS = 4000
TICKET_ID_RE = re.compile(r"^T-[0-9]{4,6}$")
MAX_K = 10

INSTRUCTIONS = ("Tools for an ERP support desk. search_knowledge_base finds past tickets and module notes; "
                "get_source returns one source by ID; analyze_ticket runs the full assistant on a new ticket. "
                "What analyze_ticket shows depends on the viewer role the operator configured when starting "
                "the server; it cannot be changed through tool arguments.")

_STR = {"type": "string"}
TOOLS = [
    {
        "name": "analyze_ticket",
        "title": "Analyze a support ticket",
        "description": ("Run the support assistant on one ticket: solvability, clarity, module, developer routing, "
                        "a grounded solution with citations and an evidence-based confidence. The result is the view "
                        "for the server's configured viewer role."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {**_STR, "description": "Ticket subject line."},
                "description": {**_STR, "description": "Ticket text as written by the client (untrusted)."},
                "ticket_id": {"type": "string", "pattern": "^T-[0-9]{4,6}$",
                              "description": "Optional; generated when omitted."},
                "client_id": {**_STR, "description": "Optional anonymised client code."},
                "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
                "module": {"type": ["string", "null"], "description": "Module the client picked (may be wrong)."},
                "attachments_text": {"type": ["string", "null"], "description": "OCR or log text, if any."},
            },
            "required": ["subject", "description"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    },
    {
        "name": "get_source",
        "title": "Get a knowledge-base source",
        "description": "Return the public content of one past ticket (e.g. T-10001) or module note (e.g. MOD-FINANCE).",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {**_STR, "description": "A past ticket ID or module note ID."}},
            "required": ["id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "search_knowledge_base",
        "title": "Search the knowledge base",
        "description": ("Keyword search (BM25 with exact error-code matching) over past support tickets and module "
                        "notes. Returns public fields only; developer-only fixes are never included."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {**_STR, "description": "Free text, may include error codes like FIN-AP-217."},
                "k": {"type": "integer", "minimum": 1, "maximum": MAX_K, "description": "Results per source type (default 5)."},
                "source_type": {"type": "string", "enum": ["any", "ticket", "module_note"]},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
]
TOOLS.sort(key=lambda t: t["name"])  # deterministic order


class ToolError(Exception):
    """A tool-level failure, reported to the client as isError=true."""


class RpcError(Exception):
    def __init__(self, code: int, message: str, data=None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


def _public_source(doc: dict) -> dict:
    if doc["source_type"] == "ticket":
        lines = doc["text"].split("\n")
        return {
            "id": doc["source_id"], "source_type": "ticket", "module": doc.get("module"),
            "subject": doc.get("subject", ""), "description": lines[1] if len(lines) > 1 else "",
            "root_cause": doc.get("root_cause", ""), "solution": doc.get("solution", ""),
            "resolution_steps": list(doc.get("resolution_steps") or []),  # empty for developer tickets
            "error_codes": list(doc.get("error_codes") or []), "resolved_by_role": doc.get("resolved_by_role"),
        }
    return {"id": doc["source_id"], "source_type": "module_note", "module": doc.get("module"), "text": doc["text"]}


class MCPServer:
    def __init__(self, role: str, user: str | None = None, assigned_to: str | None = None,
                 retriever: Retriever | None = None, analyzer=None):
        if role not in privacy.ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {privacy.ROLES}")
        self.role, self.user, self.assigned_to = role, user, assigned_to
        self._retriever = retriever
        self._analyzer = analyzer
        self._assistant = None
        self._lock = threading.Lock()
        self._counter = 0
        self.legacy_version: str | None = None

    # -- lazy resources ---------------------------------------------------------------
    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            index = load_index() if INDEX_FILE.exists() else None
            if not index or index.get("version") != INDEX_VERSION:
                print("mcp: index missing or outdated; building it in memory", file=sys.stderr)
                index = build_index(DEFAULT_TICKETS)
            self._retriever = Retriever(index)
        return self._retriever

    @property
    def assistant(self):
        if self._assistant is None:
            from solution.pipeline import Assistant
            self._assistant = Assistant(self.retriever, analyzer=self._analyzer)
        return self._assistant

    # -- tools -----------------------------------------------------------------------
    def tool_search_knowledge_base(self, args: dict) -> dict:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query must be a non-empty string")
        k = args.get("k", 5)
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_K:
            raise ToolError(f"k must be an integer from 1 to {MAX_K}")
        stype = args.get("source_type", "any")
        if stype not in ("any", "ticket", "module_note"):
            raise ToolError("source_type must be any, ticket or module_note")
        query = query[:MAX_QUERY_CHARS]
        types = ["ticket", "module_note"] if stype == "any" else [stype]
        results = []
        for t in types:
            for h in self.retriever.search(query, k=k, source_type=t):
                results.append({**_public_source(h["doc"]), "score": round(h["score"], 3),
                                "matched_error_codes": list(h["code_hits"])})
        return {"query": query, "results": results}

    def tool_get_source(self, args: dict) -> dict:
        sid = args.get("id")
        if not isinstance(sid, str) or not sid.strip():
            raise ToolError("id must be a non-empty string")
        docs = [d for d in self.retriever.docs if d["source_id"] == sid.strip()]
        if not docs:
            raise ToolError(f"no knowledge-base source with id {sid!r}")
        if docs[0]["source_type"] == "ticket":
            return _public_source(docs[0])
        return {"id": docs[0]["source_id"], "source_type": "module_note", "module": docs[0]["module"],
                "text": "\n\n".join(d["text"] for d in sorted(docs, key=lambda d: d["doc_id"]))}

    def _next_ticket_id(self) -> str:
        with self._lock:
            self._counter += 1
            return f"T-9{self._counter % 100000:05d}"

    def tool_analyze_ticket(self, args: dict) -> dict:
        allowed = set(TOOLS_BY_NAME["analyze_ticket"]["inputSchema"]["properties"])
        unknown = sorted(set(args) - allowed)
        if unknown:  # e.g. an attempt to pass "role": "developer"
            raise ToolError(f"unknown argument(s): {unknown}. The viewer role is fixed when the server starts.")
        for key in ("subject", "description"):
            if not isinstance(args.get(key), str) or not args[key].strip():
                raise ToolError(f"{key} must be a non-empty string")
        if "ticket_id" in args and not (isinstance(args["ticket_id"], str) and TICKET_ID_RE.match(args["ticket_id"])):
            raise ToolError("ticket_id must look like T-12345 (T- followed by 4 to 6 digits)")
        for key in ("client_id", "priority", "module", "attachments_text"):
            if key in args and args[key] is not None and not isinstance(args[key], str):
                raise ToolError(f"{key} must be a string")
        if args.get("priority") is not None and args["priority"] not in ("P1", "P2", "P3", "P4"):
            raise ToolError("priority must be one of P1, P2, P3, P4")
        ticket = {
            "ticket_id": args.get("ticket_id") or self._next_ticket_id(),
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "client_id": args.get("client_id") or "C-MCP",
            "subject": args["subject"], "description": args["description"],
        }
        for key in ("priority", "module", "attachments_text"):
            if key in args:
                ticket[key] = args[key]
        pred = self.assistant.predict(ticket)
        view = privacy.render_view(pred, self.role, self.user, self.assigned_to)
        t = pred.get("telemetry") or {}
        view["telemetry"] = {k: t.get(k) for k in ("latency_ms", "input_tokens", "output_tokens", "cost_usd", "model")}
        return view

    # -- JSON-RPC --------------------------------------------------------------------
    def _check_version(self, params: dict) -> str | None:
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        version = meta.get(META_VERSION)
        if version is None:
            return None
        if version not in MODERN_VERSIONS:
            raise RpcError(UNSUPPORTED_VERSION, "Unsupported protocol version",
                           {"supported": MODERN_VERSIONS + LEGACY_VERSIONS, "requested": version})
        return version

    def _result(self, body: dict, modern: bool) -> dict:
        body = {"resultType": "complete", **body}
        if modern:
            body["_meta"] = {META_SERVER: SERVER_INFO}
        return body

    def dispatch(self, method: str, params: dict):
        modern = self._check_version(params) is not None
        if method == "initialize":
            requested = params.get("protocolVersion")
            self.legacy_version = requested if requested in LEGACY_VERSIONS else LEGACY_VERSIONS[0]
            return {"protocolVersion": self.legacy_version, "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO, "instructions": INSTRUCTIONS}
        if method == "server/discover":
            return self._result({"supportedVersions": MODERN_VERSIONS + LEGACY_VERSIONS,
                                 "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS,
                                 "ttlMs": 3600000, "cacheScope": "private"}, True)
        if method == "ping":
            return {}
        if method == "tools/list":
            return self._result({"tools": TOOLS, "ttlMs": 3600000, "cacheScope": "private"}, modern)
        if method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            if name not in TOOLS_BY_NAME:
                raise RpcError(INVALID_PARAMS, f"Unknown tool: {name!r}")
            if not isinstance(args, dict):
                raise RpcError(INVALID_PARAMS, "arguments must be an object")
            try:
                data = getattr(self, f"tool_{name}")(args)
                return self._result({"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                                     "structuredContent": data, "isError": False}, modern)
            except ToolError as e:
                return self._result({"content": [{"type": "text", "text": str(e)}], "isError": True}, modern)
        raise RpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

    def handle(self, message) -> dict | None:
        """Handle one decoded JSON-RPC message. Returns the response, or None for notifications."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return {"jsonrpc": "2.0", "id": message.get("id") if isinstance(message, dict) else None,
                    "error": {"code": INVALID_REQUEST, "message": "Invalid Request"}}
        is_notification = "id" not in message
        params = message.get("params") or {}
        try:
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "params must be an object")
            result = self.dispatch(message["method"], params)
            response = {"jsonrpc": "2.0", "id": message.get("id"), "result": result}
        except RpcError as e:
            err = {"code": e.code, "message": e.message}
            if e.data is not None:
                err["data"] = e.data
            response = {"jsonrpc": "2.0", "id": message.get("id"), "error": err}
        except Exception as e:  # never crash the server on one bad request
            print(f"mcp: internal error: {type(e).__name__}: {e}", file=sys.stderr)
            response = {"jsonrpc": "2.0", "id": message.get("id"),
                        "error": {"code": INTERNAL_ERROR, "message": "Internal error"}}
        return None if is_notification else response

    def handle_line(self, line: str) -> str | None:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            return json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": PARSE_ERROR, "message": "Parse error"}})
        response = self.handle(message)
        return None if response is None else json.dumps(response, ensure_ascii=False)

    def serve(self, stdin=None, stdout=None) -> int:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        print(f"mcp: serving on stdio as role={self.role}"
              f"{' (assigned developer)' if privacy.is_assigned_developer(self.role, self.user, self.assigned_to) else ''}",
              file=sys.stderr)
        for line in stdin:
            if not line.strip():
                continue
            started = time.perf_counter()
            out = self.handle_line(line)
            if out is not None:
                stdout.write(out + "\n")
                stdout.flush()
            print(f"mcp: handled request in {(time.perf_counter() - started) * 1000:.0f} ms", file=sys.stderr)
        return 0


TOOLS_BY_NAME = {t["name"]: t for t in TOOLS}
