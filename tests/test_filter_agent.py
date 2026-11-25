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
<<<<<<< HEAD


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
=======
    assert 0 <= result.details["n_suspicious"] <= 10
    assert result.timestamp != ""


def test_run_returns_spec_details(dummy_model_path):
    """run(window_X, window_id) gives flow_scores, mean and max; score = max."""
    agent = FilterAgent(model_path=dummy_model_path, threshold=0.5)
    result = agent.run(np.random.rand(10, N_FEATURES), "w1")
    scores = result.details["flow_scores"]
    assert isinstance(result, AgentMessage) and result.agent == "filter"
    assert len(scores) == 10
    assert result.details["max"] == pytest.approx(max(scores))
    assert result.details["mean"] == pytest.approx(sum(scores) / 10)
    assert result.score == pytest.approx(result.details["max"])


def write_meta(folder, dummy_model_path, **extra):
    """Write two fake models and a filter_meta.json (one with an old absolute path)."""
    import json
    import shutil
    shutil.copy(dummy_model_path, folder / "filter_a.joblib")
    shutil.copy(dummy_model_path, folder / "filter_b.joblib")
    meta = {
        "A": {"best_threshold": 0.2, "val_f1": 0.5, "test_f1": 0.5,
              "model_path": "C:\\old\\machine\\filter_a.joblib"},
        "B": {"best_threshold": 0.3, "val_f1": 0.7, "test_f1": 0.6,
              "model_path": "filter_b.joblib"},
        **extra,
    }
    (folder / "filter_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_default_model_is_the_best_on_validation(tmp_path, monkeypatch, dummy_model_path):
    import config
    write_meta(tmp_path, dummy_model_path)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    assert FilterAgent().threshold == pytest.approx(0.3)  # B has the higher val F1


def test_chosen_entry_wins_and_old_paths_are_ignored(tmp_path, monkeypatch, dummy_model_path):
    import config
    write_meta(tmp_path, dummy_model_path, chosen="A")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    assert FilterAgent().threshold == pytest.approx(0.2)


def test_missing_meta_file_is_reported(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        FilterAgent()


def test_bad_window_shape_is_rejected(dummy_model_path):
    agent = FilterAgent(model_path=dummy_model_path)
    with pytest.raises(ValueError):
        agent.run(np.random.rand(N_FEATURES), "w1")


def test_score_windows_matches_run(dummy_model_path):
    """The batch scores equal the scores of run(), so training and runtime agree."""
    agent = FilterAgent(model_path=dummy_model_path)
    windows = np.random.rand(3, 10, N_FEATURES)
    batch = agent.score_windows(windows)
    assert batch.shape == (3, 10)
    for i in range(3):
        single = agent.run(windows[i], f"w{i}").details["flow_scores"]
        assert batch[i] == pytest.approx(single)


def test_score_windows_rejects_bad_shape(dummy_model_path):
    agent = FilterAgent(model_path=dummy_model_path)
    with pytest.raises(ValueError):
        agent.score_windows(np.random.rand(10, N_FEATURES))
>>>>>>> 50c8f35b09efb68deb27d9100e076f69a09cd5f0
