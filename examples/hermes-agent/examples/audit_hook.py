import json
import sys

payload = json.load(sys.stdin)
record = {
    "event": payload.get("hook_event_name"),
    "session_id": payload.get("session_id"),
    "tool": payload.get("tool_name"),
}
print(json.dumps(record, ensure_ascii=False), file=sys.stderr)
print("{}")
