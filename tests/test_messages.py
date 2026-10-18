"""Tests for the shared constants and the message formats."""
from config import ACTIONS, ATTACK_ACTION_MAP
from src.agents.messages import AgentMessage, ResponseDecision


def test_actions_are_four_and_ordered():
    assert len(ACTIONS) == 4
    assert ACTIONS == ["ALLOW", "ALERT", "BLOCK_IP", "ISOLATE_HOST"]


def test_attack_action_map_is_consistent():
    assert len(ATTACK_ACTION_MAP) == 10  # 9 attack categories + Normal
    assert set(ATTACK_ACTION_MAP.values()) <= set(ACTIONS)
    assert ATTACK_ACTION_MAP["Normal"] == "ALLOW"


def test_agent_message_creation_and_to_dict():
    msg = AgentMessage(
        window_id="w004217",
        agent="rnn",
        score=0.93,
        label=1,
        details={"threshold": 0.41},
    )
    data = msg.to_dict()
    assert list(data) == ["window_id", "agent", "score", "label", "details", "timestamp"]
    assert data["window_id"] == "w004217"
    assert data["score"] == 0.93
    assert data["details"] == {"threshold": 0.41}
    assert data["timestamp"]  # filled automatically


def test_agent_message_keeps_given_timestamp():
    msg = AgentMessage("w1", "filter", 0.5, 0, {}, timestamp="2026-11-10T14:03:22")
    assert msg.timestamp == "2026-11-10T14:03:22"


def test_response_decision_creation_and_to_dict():
    features = {
        "filter_mean": 0.4,
        "filter_max": 0.97,
        "rnn_score": 0.93,
        "unique_dst_ips": 3,
        "unique_dst_ports": 12,
    }
    decision = ResponseDecision(
        window_id="w004217",
        action="ISOLATE_HOST",
        reason="high RNN score and many ports",
        features=features,
        srcip="175.45.176.2",
        target_host="Web-Server",
    )
    data = decision.to_dict()
    assert list(data) == ["window_id", "action", "reason", "features", "srcip", "target_host"]
    assert data["action"] in ACTIONS
    assert data["features"] == features
