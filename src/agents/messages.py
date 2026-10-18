"""Message formats exchanged between agents.

Every agent returns the same structure. No field or name is changed
without team agreement and an update of the technical specification.
"""
from dataclasses import asdict, dataclass
from datetime import datetime


def _now_iso():
    """Current time as an ISO string (default timestamp)."""
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class AgentMessage:
    """Result of a detection agent (filter or rnn) for one window."""

    window_id: str
    agent: str  # 'filter' or 'rnn'
    score: float  # 0 to 1
    label: int  # 0 or 1, according to the agent's threshold
    details: dict
    timestamp: str = ""

    def __post_init__(self):
        """Fill the timestamp if it was not given."""
        if not self.timestamp:
            self.timestamp = _now_iso()

    def to_dict(self):
        """Return the message as a plain dictionary."""
        return asdict(self)


@dataclass
class ResponseDecision:
    """Action chosen by the response agent for one window."""

    window_id: str
    action: str  # one of config.ACTIONS
    reason: str
    features: dict  # the five values given to the decision tree
    srcip: str
    target_host: str

    def to_dict(self):
        """Return the decision as a plain dictionary."""
        return asdict(self)
