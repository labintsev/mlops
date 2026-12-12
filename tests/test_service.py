import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

# Добавляем корень проекта и service в PYTHONPATH
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERVICE_DIR = os.path.join(ROOT_DIR, "service")
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, SERVICE_DIR)

import app as flask_app
import predict as prediction_models


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Тестовый клиент Flask с изолированной SQLite-базой и тестовой моделью."""
    test_db = str(tmp_path / "test_predictions.db")
    monkeypatch.setattr(flask_app, "DB_PATH", test_db)
    monkeypatch.setitem(flask_app.tokens, "test-ci-token", "ci_user")
    flask_app.init_db()

    # Подменяем предиктор на мини-модель Ridge, обученную на 7 фичах
    X_dummy = pd.DataFrame(
        [
            [35.0, 9, 1, 0, 0, True, False],
            [54.0, 12, 0, 1, 0, False, False],
            [78.0, 17, 0, 0, 1, False, True],
            [42.0, 5, 1, 0, 0, False, True],
        ],
        columns=prediction_models.FEATURES,
    )
    y_dummy = np.array([9_500_000, 14_200_000, 21_000_000, 11_000_000])

    reg = Ridge(alpha=1.0).fit(X_dummy, y_dummy)

    def test_predictor(X):
        df = pd.DataFrame(X, columns=prediction_models.FEATURES)
        return reg.predict(df)

    flask_app.app.config["predictor"] = test_predictor
    flask_app.app.config["model_name"] = "ci_ridge_model"
    flask_app.app.config["TESTING"] = True

    with flask_app.app.test_client() as test_client:
        yield test_client


def test_baseline_predictor_contract():
    """Проверка контракта базового предиктора: принимает матрицу X, возвращает список цен."""
    predictor = prediction_models.get_predictor("baseline_const")
    sample_X = [
        [50.1, 9, 0, 0, 1, False, False],
        [88.0, 21, 0, 0, 1, False, True],
    ]
    preds = predictor(sample_X)
    assert len(preds) == 2
    assert all(p > 0 and np.isfinite(p) for p in preds)


def test_api_predict_and_sqlite_logging(client):
    """Проверка POST /api/numbers, авторизации, записи в SQLite и /dashboard."""
    payload = {"area": 56.0, "total_floors": 9, "rooms": 2, "floor": 5}

    # 1. Без токена должен вернуться 401
    resp_unauth = client.post("/api/numbers", json=payload)
    assert resp_unauth.status_code == 401

    # 2. С валидным токеном возвращается адекватная цена
    resp = client.post(
        "/api/numbers",
        json=payload,
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert isinstance(body["data"], int)
    assert 1_000_000 < body["data"] < 100_000_000

    # 3. Запись появилась в SQLite и отображается на /dashboard
    records, stats = flask_app.get_dashboard_data(limit=10)
    assert stats["total"] == 1
    assert stats["ok_count"] == 1
    first_record = next(iter(records))
    assert first_record["raw_input"]["area"] == 56.0

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "ci_ridge_model" in dash_resp.get_data(as_text=True)


def test_chat_requires_auth_and_question(client):
    """POST /api/chat требует токен и непустой вопрос."""
    resp_unauth = client.post("/api/chat", json={"question": "двухкомнатная"})
    assert resp_unauth.status_code == 401

    resp_empty = client.post(
        "/api/chat",
        json={"question": "   "},
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert resp_empty.status_code == 400


def test_chat_returns_answer_and_documents(client, monkeypatch):
    """Успешный ответ RAG-чата отдаётся в формате {answer, documents}."""
    fake_result = {
        "answer": "Нашлась одна квартира.",
        "documents": [{"id": "1", "address": "Москва", "price": 10_000_000}],
    }
    monkeypatch.setattr(flask_app.llm_chat, "ask", lambda question: fake_result)

    resp = client.post(
        "/api/chat",
        json={"question": "квартира с ремонтом"},
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert body["data"]["answer"] == "Нашлась одна квартира."
    assert body["data"]["documents"][0]["id"] == "1"


def test_chat_reports_rag_errors(client, monkeypatch):
    """Ошибки RAG-движка возвращаются как 503 с понятным текстом."""
    def failing_ask(question):
        raise flask_app.llm_chat.ChatError("Ollama недоступна")

    monkeypatch.setattr(flask_app.llm_chat, "ask", failing_ask)

    resp = client.post(
        "/api/chat",
        json={"question": "квартира"},
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert resp.status_code == 503
    assert "Ollama" in resp.get_json()["data"]


def _sample_listings():
    return [
        {
            "id": "1",
            "url": "https://domclick.ru/card/sale__flat__1",
            "description": "Светлая квартира с видом на парк",
            "rooms": 2,
            "area": 54.0,
            "floor": 5,
            "total_floors": 9,
            "price": 15_000_000,
            "address": "Москва, Парковая 1",
            "metro": "Парковая",
            "source_file": "test.xlsx",
        },
        {
            "id": "2",
            "url": "https://domclick.ru/card/sale__flat__2",
            "description": "Компактная студия около метро",
            "rooms": 0,
            "area": 25.0,
            "floor": 2,
            "total_floors": 12,
            "price": 8_000_000,
            "address": "Москва, Центральная 2",
            "metro": "Центральная",
            "source_file": "test.xlsx",
        },
    ]


def test_rag_engine_searches_populated_index(tmp_path, monkeypatch):
    """Движок ищет по эмбеддингам, которые заранее записал extract_descriptions.py."""
    import extract_descriptions as ed

    vector_store = flask_app.llm_chat.vector_store
    db_path = str(tmp_path / "listings.db")
    listings = _sample_listings()
    ed.save_listings(listings, db_path)

    monkeypatch.setattr(
        vector_store,
        "embed_texts",
        lambda texts, **kwargs: [[1.0, 0.0] if "парк" in text.lower() else [0.0, 1.0] for text in texts],
    )
    conn = vector_store.connect(db_path)
    try:
        vector_store.index_documents(
            conn,
            [{"id": item["id"], "text": vector_store.build_content(item)} for item in listings],
            model="test-embed",
        )
    finally:
        conn.close()

    monkeypatch.setenv("LISTINGS_DB_PATH", db_path)
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "test-embed")

    captured = {}

    class FakePipeline:
        def run(self, data, **kwargs):
            captured["documents"] = data["prompt"]["documents"]
            return {"llm": {"replies": [SimpleNamespace(text="Ответ ассистента")]}}

    monkeypatch.setattr(flask_app.llm_chat, "_build_generation_pipeline", lambda cfg: FakePipeline())

    engine = flask_app.llm_chat._RagEngine()
    result = engine.ask("Нужна квартира рядом с парком")

    assert result["answer"] == "Ответ ассистента"
    assert [doc["id"] for doc in result["documents"]] == ["1", "2"]
    assert result["documents"][0]["score"] > result["documents"][1]["score"]
    assert captured["documents"][0].content.startswith("Адрес: Москва, Парковая 1")


def test_rag_engine_reports_index_not_built(tmp_path, monkeypatch):
    """Если эмбеддинги ещё не посчитаны, движок подсказывает запустить extract_descriptions.py."""
    import extract_descriptions as ed

    db_path = str(tmp_path / "listings.db")
    ed.save_listings(_sample_listings(), db_path)
    monkeypatch.setenv("LISTINGS_DB_PATH", db_path)

    engine = flask_app.llm_chat._RagEngine()
    with pytest.raises(flask_app.llm_chat.ChatError) as excinfo:
        engine.ask("квартира")

    assert "extract_descriptions.py" in str(excinfo.value)
