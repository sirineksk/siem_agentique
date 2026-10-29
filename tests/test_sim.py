"""Tests for the network simulator (technical spec, section 7)."""
import hashlib

import pytest

from src.simulation.network_sim import FIREWALL, HOSTS, ROUTER, NetworkSimulator

SRC = "175.45.176.2"
DST = "149.171.126.10"
PNG_SIGNATURE = b"\x89PNG"


@pytest.fixture
def sim():
    return NetworkSimulator()


def test_initial_network(sim):
    assert sim.graph.number_of_nodes() == 10
    assert sim.graph.number_of_edges() == 9
    assert sim.graph.has_edge(FIREWALL, ROUTER)
    assert all(sim.graph.has_edge(ROUTER, host) for host in HOSTS)
    state = sim.state()
    assert state["attackers"] == [] and state["blocklist"] == [] and state["alerts"] == []
    assert set(state["hosts"].values()) == {"normal"}


def test_map_target_uses_the_sha1_formula(sim):
    expected = HOSTS[int(hashlib.sha1(DST.encode()).hexdigest(), 16) % 8]
    assert sim.map_target(DST) == expected
    assert NetworkSimulator().map_target(DST) == expected
    assert {sim.map_target(f"149.171.126.{i}") for i in range(60)} <= set(HOSTS)


def test_allow_changes_nothing(sim):
    before = sim.state()
    assert sim.apply("ALLOW", SRC, DST)["status"] == "noop"
    assert sim.state() == before


def test_alert_marks_the_attack_link(sim):
    host = sim.map_target(DST)
    result = sim.apply("ALERT", SRC, DST)
    attacker = f"ATK:{SRC}"
    assert result["status"] == "applied"
    assert sim.graph.has_edge(attacker, FIREWALL)
    assert sim.graph[attacker][host]["kind"] == "alert"
    assert sim.state()["alerts"] == [[SRC, host]]
    assert sim.apply("ALERT", SRC, DST)["status"] == "noop"


def test_block_cuts_the_attacker_links(sim):
    sim.apply("ALERT", SRC, DST)
    result = sim.apply("BLOCK_IP", SRC, DST)
    attacker = f"ATK:{SRC}"
    assert result["status"] == "applied"
    assert SRC in sim.state()["blocklist"]
    assert sim.graph.degree[attacker] == 0  # the Firewall link and the alert link are gone
    assert sim.apply("BLOCK_IP", SRC, DST)["status"] == "noop"
    assert sim.apply("ALERT", SRC, DST)["status"] == "noop"  # a blocked address raises nothing


def test_block_without_previous_alert(sim):
    assert sim.apply("BLOCK_IP", SRC, DST)["status"] == "applied"
    assert sim.graph.degree[f"ATK:{SRC}"] == 0


def test_isolate_removes_all_links_of_the_host(sim):
    host = sim.map_target(DST)
    result = sim.apply("ISOLATE_HOST", SRC, DST)
    assert result["status"] == "applied"
    hosts = sim.state()["hosts"]
    assert hosts[host] == "isolated"
    assert sim.graph.degree[host] == 0
    assert all(hosts[h] == "normal" for h in HOSTS if h != host)
    assert sim.apply("ISOLATE_HOST", SRC, DST)["status"] == "noop"
    assert sim.apply("ALERT", SRC, DST)["status"] == "noop"  # nothing to mark on an isolated host


def test_reset_restores_the_initial_network(sim):
    initial = NetworkSimulator().state()
    for action in ("ALERT", "BLOCK_IP", "ISOLATE_HOST"):
        sim.apply(action, SRC, DST)
    assert sim.state() != initial
    sim.reset()
    assert sim.state() == initial
    assert sim.graph.number_of_nodes() == 10


def test_unknown_action_is_rejected(sim):
    with pytest.raises(ValueError):
        sim.apply("DELETE", SRC, DST)


def test_draw_saves_a_png(sim, tmp_path):
    sim.apply("ALERT", SRC, DST)
    sim.apply("BLOCK_IP", "10.0.0.9", DST)
    sim.apply("ISOLATE_HOST", SRC, "149.171.126.77")
    path = sim.draw(tmp_path / "net.png")
    assert path.read_bytes().startswith(PNG_SIGNATURE)