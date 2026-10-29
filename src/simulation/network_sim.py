"""Simulated network of 10 hosts (technical spec, section 7)."""
import hashlib
from pathlib import Path

import networkx as nx

from config import ACTIONS

FIREWALL = "Firewall"
ROUTER = "Router"
HOSTS = ["Web-Server", "DB-Server", "Mail-Server", "PC-1", "PC-2", "PC-3", "PC-4", "PC-5"]

GREEN, GRAY, RED, ORANGE = "#2e9e4f", "#9e9e9e", "#d62728", "#ff8c00"


class NetworkSimulator:
    """Network of 10 nodes on which the response actions are applied."""

    def __init__(self):
        """Build the initial network."""
        self.reset()

    def reset(self):
        """Return to the initial network: no attacker, no block, no isolation."""
        self.graph = nx.Graph()
        self.graph.add_nodes_from([FIREWALL, ROUTER, *HOSTS])
        self.graph.add_edge(FIREWALL, ROUTER)
        self.graph.add_edges_from((ROUTER, host) for host in HOSTS)
        self.isolated = set()
        self.blocklist = set()
        self.alerts = []  # (srcip, host), in the order they were raised

    def map_target(self, dstip):
        """Host that receives the traffic to dstip (the same host in every run)."""
        digest = int(hashlib.sha1(str(dstip).encode("utf-8")).hexdigest(), 16)
        return HOSTS[digest % len(HOSTS)]

    def _attacker(self, srcip):
        """Return the attacker node, creating it (linked to the Firewall) if needed."""
        node = f"ATK:{srcip}"
        if node not in self.graph:
            self.graph.add_node(node)
            if srcip not in self.blocklist:
                self.graph.add_edge(node, FIREWALL)
        return node

    @staticmethod
    def _result(changed, details):
        """Result of apply(): status 'applied' if the network changed, else 'noop'."""
        return {"status": "applied" if changed else "noop", "details": details}

    def apply(self, action, srcip, dstip):
        """Apply one response action; return {'status': 'applied'|'noop', 'details': str}."""
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action!r}. Known: {ACTIONS}")
        host = self.map_target(dstip)

        if action == "ALLOW":
            return self._result(False, f"ALLOW: nothing to change for {srcip} -> {host}")

        if action == "ALERT":
            if host in self.isolated or srcip in self.blocklist:
                return self._result(False, f"ALERT ignored: {host} is isolated "
                                           f"or {srcip} is blocked")
            node = self._attacker(srcip)
            if self.graph.has_edge(node, host):
                return self._result(False, f"ALERT already raised for {srcip} -> {host}")
            self.graph.add_edge(node, host, kind="alert")
            self.alerts.append((srcip, host))
            return self._result(True, f"ALERT raised for {srcip} -> {host}")

        if action == "BLOCK_IP":
            if srcip in self.blocklist:
                return self._result(False, f"{srcip} is already blocked")
            self.blocklist.add(srcip)
            node = self._attacker(srcip)
            self.graph.remove_edges_from(list(self.graph.edges(node)))
            return self._result(True, f"{srcip} added to the blocklist, "
                                      "its link to the Firewall is cut")

        # ISOLATE_HOST
        if host in self.isolated:
            return self._result(False, f"{host} is already isolated")
        self._attacker(srcip)
        self.isolated.add(host)
        self.graph.remove_edges_from(list(self.graph.edges(host)))
        return self._result(True, f"{host} isolated, all its links removed")

    def state(self):
        """Plain dictionary describing the network (used by the tests and the interface)."""
        return {
            "hosts": {h: ("isolated" if h in self.isolated else "normal") for h in HOSTS},
            "attackers": sorted(n[4:] for n in self.graph.nodes if n.startswith("ATK:")),
            "blocklist": sorted(self.blocklist),
            "alerts": [list(alert) for alert in self.alerts],
            "edges": sorted(sorted(edge) for edge in self.graph.edges),
        }

    def _positions(self):
        """Fixed node positions, so the drawings before and after can be compared."""
        pos = {FIREWALL: (0.0, 2.0), ROUTER: (0.0, 1.0)}
        for i, host in enumerate(HOSTS):
            pos[host] = (-3.5 + i, 0.0)
        attackers = sorted(n for n in self.graph.nodes if n.startswith("ATK:"))
        for i, node in enumerate(attackers):
            pos[node] = ((i - (len(attackers) - 1) / 2) * 1.8, 3.2)
        return pos

    def draw(self, path, title="Network"):
        """Save a PNG: green normal, gray isolated, red blocked, orange alert."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pos = self._positions()
        alert_edges = [(u, v) for u, v, d in self.graph.edges(data=True)
                       if d.get("kind") == "alert"]
        normal_edges = [(u, v) for u, v in self.graph.edges
                        if (u, v) not in alert_edges and (v, u) not in alert_edges]
        cut_links = [(f"ATK:{ip}", FIREWALL) for ip in sorted(self.blocklist)
                     if f"ATK:{ip}" in self.graph]
        colors = []
        for node in self.graph.nodes:
            if node in self.isolated:
                colors.append(GRAY)
            elif node.startswith("ATK:"):
                colors.append(RED if node[4:] in self.blocklist else ORANGE)
            else:
                colors.append(GREEN)

        fig, ax = plt.subplots(figsize=(10, 5))
        nx.draw_networkx_edges(self.graph, pos, edgelist=normal_edges,
                               edge_color="#666666", ax=ax)
        nx.draw_networkx_edges(self.graph, pos, edgelist=alert_edges,
                               edge_color=ORANGE, width=3, ax=ax)
        nx.draw_networkx_edges(self.graph, pos, edgelist=cut_links,
                               edge_color=RED, style="dashed", ax=ax)
        nx.draw_networkx_nodes(self.graph, pos, node_color=colors, node_size=1500, ax=ax)
        nx.draw_networkx_labels(self.graph, pos, font_size=7, ax=ax)
        ax.set_title(title)
        ax.axis("off")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        return Path(path)