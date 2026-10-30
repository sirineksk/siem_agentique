import json

import pytest
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression

import config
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


def test_filter_agent_run_returns_agent_message(dummy_model_path):
    """run returns an AgentMessage with max, mean and flow_scores in details."""
    agent = FilterAgent(model_path=dummy_model_path, threshold=0.5)
    window = np.random.rand(10, N_FEATURES)
    result = agent.run(window, "w1")

    assert isinstance(result, AgentMessage)
    assert result.window_id == "w1"
    assert result.agent == "filter"
    assert 0.0 <= result.score <= 1.0
    assert result.label in (0, 1)
    assert result.details["max"] == result.score
    assert 0.0 <= result.details["mean"] <= result.details["max"]
    assert len(result.details["flow_scores"]) == 10
    assert result.details["n_flows"] == 10


def test_filter_agent_no_args_uses_chosen_model(dummy_model_path, tmp_path, monkeypatch):
    """FilterAgent() reads the chosen model and threshold from filter_meta.json."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    joblib.dump(joblib.load(dummy_model_path), str(models_dir / "filter_logisticregression.joblib"))
    meta = {
        "chosen_model": "LogisticRegression",
        "LogisticRegression": {
            "best_threshold": 0.3,
            "val_f1": 0.5,
            "model_path": "filter_logisticregression.joblib",
        },
    }
    (models_dir / "filter_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(config, "MODELS_DIR", str(models_dir))

    agent = FilterAgent()
    assert agent.model_name == "LogisticRegression"
    assert agent.threshold == 0.3