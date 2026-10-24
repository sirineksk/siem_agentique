import pytest
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression

from src.agents.filter_agent import FilterAgent
from src.agents.messages import AgentMessage

N_FEATURES = 49


@pytest.fixture
def dummy_model_path(tmp_path):
    """Create a dummy trained model in a temporary directory for testing."""
    model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    X = np.random.rand(100, N_FEATURES)
    y = np.random.randint(0, 2, 100)
    model.fit(X, y)

    path = tmp_path / "dummy_filter.joblib"
    joblib.dump(model, str(path))
    return str(path)


def test_filter_agent_initialization(dummy_model_path):
    """Test that FilterAgent initializes correctly and loads the model."""
    agent = FilterAgent(model_path=dummy_model_path, threshold=0.5)
    assert agent.model is not None
    assert agent.threshold == 0.5


def test_filter_agent_predict_returns_agent_message(dummy_model_path):
    """predict returns an AgentMessage using only the original fields."""
    agent = FilterAgent(model_path=dummy_model_path, threshold=0.5)
    window = np.random.rand(10, N_FEATURES)  # 10 flows, 49 features (fake data)
    result = agent.predict(window_id="w1", window=window)

    assert isinstance(result, AgentMessage)
    assert result.window_id == "w1"
    assert result.agent == "filter"
    assert 0.0 <= result.score <= 1.0
    assert result.label in (0, 1)
    assert result.details["n_flows"] == 10
    assert 0 <= result.details["n_suspicious"] <= 10
    assert result.timestamp != ""