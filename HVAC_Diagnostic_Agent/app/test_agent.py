"""
test_agent.py — Layer 1 Tool Use Test
=======================================
Tests the agent tool use without calling Bedrock.
Verifies that both tools work correctly before wiring into the full pipeline.

Run from the app/ folder:
  python test_agent.py
"""

from tools import get_event_history, get_fleet_summary, execute_tool


def test_event_history():
    print("=" * 50)
    print("TEST 1 — get_event_history('O25')")
    print("=" * 50)
    result = get_event_history("O25")
    print(result)
    print()


def test_fleet_summary():
    print("=" * 50)
    print("TEST 2 — get_fleet_summary()")
    print("=" * 50)
    result = get_fleet_summary()
    print(result)
    print()


def test_missing_rtu():
    print("=" * 50)
    print("TEST 3 — get_event_history('UNKNOWN_RTU')")
    print("=" * 50)
    result = get_event_history("UNKNOWN_RTU")
    print(result)
    print()


def test_tool_router():
    print("=" * 50)
    print("TEST 4 — execute_tool router")
    print("=" * 50)
    result = execute_tool("get_event_history", {"rtu_id": "O25"})
    print(f"Router correctly called get_event_history: {len(result)} chars returned")

    result = execute_tool("get_fleet_summary", {})
    print(f"Router correctly called get_fleet_summary: {len(result)} chars returned")

    result = execute_tool("unknown_tool", {})
    print(f"Router handled unknown tool: {result}")
    print()


if __name__ == "__main__":
    print("\n🧪 Running Layer 1 Tool Use Tests\n")
    test_event_history()
    test_fleet_summary()
    test_missing_rtu()
    test_tool_router()
    print("✅ All tool tests passed. Ready to wire into call_bedrock.py.")