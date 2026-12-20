import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location("enhanced_ml_pipeline", ROOT / "enhanced-ml-pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def ml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + (tmp_path / "mlflow.db").as_posix())
    mod = _load_module()
    return mod.EnhancedMarketingML(log_path=str(tmp_path / "test.log"), quick=True)


def test_modulo_compila():
    # Antes da correção o arquivo terminava truncado (SyntaxError).
    _load_module()


@pytest.mark.parametrize("n", [1000, 1001, 333])
def test_dataset_tem_n_linhas_para_qualquer_n(ml, n):
    df = ml.criar_dados_avancados(n)
    assert len(df) == n
    assert set(df["converteu"].unique()) <= {0, 1}


def test_preprocessador_aceita_sklearn_atual(ml):
    ml.criar_dados_avancados(200)
    X, y, _, pre = ml.preprocessar_dados()
    Xt = pre.fit_transform(X)
    assert Xt.shape[0] == 200


def test_validacao_rejeita_nulos(ml):
    import pandas as pd

    with pytest.raises(ValueError, match="nulos"):
        ml.validar_dados(pd.DataFrame({"idade": [20, None]}))


def test_treino_e_avaliacao_ponta_a_ponta(ml):
    ml.criar_dados_avancados(400)
    metricas = ml.treinar_modelos()
    assert 0.0 <= metricas["conversion_metrics"]["accuracy"] <= 1.0
    assert metricas["value_prediction_mse"] >= 0
    assert -1.0 <= metricas["silhouette_score"] <= 1.0
    aval = ml.avaliar_modelo()
    assert 0.0 <= aval["cv_f1_selection"] <= 1.0
    fi = aval["feature_importance"]
    assert len(fi) > 0 and {"feature", "importance"} <= set(fi.columns)


def test_modelo_de_valor_nao_usa_o_proprio_alvo(ml):
    ml.criar_dados_avancados(300)
    ml.treinar_modelos()
    nomes = ml.models["value"].named_steps["preprocessor"].get_feature_names_out()
    assert not any("valor_interesse" in n for n in nomes)

def test_clip_bounds_are_fitted_only_on_train():
    import pandas as pd

    clipper = _load_module().IQRClipper().fit(pd.DataFrame({"sinal": [0, 1, 2, 3]}))
    assert clipper.transform(pd.DataFrame({"sinal": [1000]}))["sinal"].tolist() == [4.5]


def test_synthetic_data_replays_identically_without_global_rng(ml):
    import numpy as np
    import pandas as pd

    sample = ml.criar_dados_avancados(200)
    np.random.seed(19)
    expected = np.random.random()
    np.random.seed(19)
    regenerated = ml.criar_dados_avancados(200)
    assert np.random.random() == expected
    pd.testing.assert_frame_equal(sample, regenerated)


def test_generator_score_not_used_as_input(ml):
    ml.criar_dados_avancados(100)
    features, *targets = ml.preprocessar_dados()
    assert "engagement_score" not in features.columns


def test_validacao_rejeita_numero_infinito(ml):
    import pandas as pd

    with pytest.raises(ValueError, match="não finitos"):
        ml.validar_dados(pd.DataFrame({"metrica": [float("inf")]}))
