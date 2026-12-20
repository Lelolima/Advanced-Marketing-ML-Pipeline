import argparse
from html import escape
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, mean_squared_error, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GridSearchCV
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import mlflow
import logging
from typing import Dict, Tuple

class IQRClipper(TransformerMixin, BaseEstimator):
    """Aprende limites apenas no treino; não recebe a coluna dos alvos."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        spread = q3 - q1
        # Se IQR é zero, mantenha valores válidos desta variável.
        self.lower_ = (q1 - 1.5 * spread).where(spread > 0, -np.inf)
        self.upper_ = (q3 + 1.5 * spread).where(spread > 0, np.inf)
        return self

    def transform(self, X):
        return X.clip(self.lower_, self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return self.feature_names_in_
        return np.asarray(input_features, dtype=object)


class EnhancedMarketingML:
    def __init__(self, log_path: str = 'marketing_ml.log', *, quick: bool = False, seed: int = 42):
        """
        Inicializa o modelo com logging e validações
        """
        self.setup_logging(log_path)
        self.data = None
        self.models = {}
        self.preprocessors = {}
        self.feature_importance = None
        self.quick = quick
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.selection_score = None
        self.metrics_history = []
        
    def setup_logging(self, log_path: str) -> None:
        """
        Configura sistema de logging
        """
        logging.basicConfig(
            filename=log_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def validar_dados(self, df: pd.DataFrame) -> bool:
        """
        Valida o DataFrame de entrada
        """
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("A entrada deve ser um DataFrame não vazio")
        if df.isnull().any().any():
            raise ValueError("Dados contêm valores nulos")
        if not np.isfinite(df.select_dtypes(include=[np.number]).to_numpy()).all():
            raise ValueError("Dados contêm valores numéricos não finitos")
        if "idade" in df.columns and not df["idade"].between(18, 80).all():
            raise ValueError("Idades devem estar entre 18 e 80")
        if "valor_interesse" in df.columns and not df["valor_interesse"].between(0, 10000).all():
            raise ValueError("Valores devem estar entre 0 e 10000")
        self.logger.info("Validação de dados concluída com sucesso")
        return True

    def criar_dados_avancados(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Cria dataset mais complexo com features adicionais
        """
        if n_samples < 1:
            raise ValueError("Número de amostras precisa ser positivo")
        self.rng = np.random.default_rng(self.seed)
        
        # Features base
        data = self._gerar_features_base(n_samples)
        
        # Features avançadas
        data = self._adicionar_features_avancadas(data)
        
        # Criar target com mais nuance
        data = self._gerar_target_avancado(data)
        
        self.data = pd.DataFrame(data)
        self.validar_dados(self.data)
        
        self.logger.info(f"Dataset criado com {n_samples} amostras e {len(data.keys())} features")
        return self.data
    
    def _gerar_features_base(self, n_samples: int) -> Dict:
        """
        Gera as features base do dataset
        """
        dates = pd.date_range(end=pd.Timestamp("2026-01-01", tz="UTC"), periods=n_samples, freq='h')
        
        return {
            'data': dates,
            'categoria': self.rng.choice(
                ['Transição de Carreira', 'Estudante', 'Sem Experiência'],
                n_samples, p=[0.40, 0.35, 0.25]
            ),
            'idade': np.clip(np.concatenate([
                self.rng.normal(30, 3, int(n_samples * 0.6)),
                self.rng.normal(20, 2, int(n_samples * 0.2)),
                # restante garante exatamente n_samples linhas para qualquer n
                self.rng.normal(45, 5, n_samples - int(n_samples * 0.6) - int(n_samples * 0.2))
            ]), 18, 55).astype(int),
            'recursos_disponiveis': self.rng.choice([True, False], n_samples, p=[0.3, 0.7]),
            'forma_pagamento': self.rng.choice(['PIX', 'Cartão de Crédito'], n_samples, p=[0.6, 0.4]),
            'nivel_tech': self.rng.choice(['Básico', 'Intermediário', 'Avançado'], n_samples, p=[0.5, 0.3, 0.2]),
            'interesse_ferramentas': self.rng.choice(['Power BI', 'SQL', 'Python', 'Todos'], n_samples, p=[0.3, 0.2, 0.2, 0.3])
        }
    
    def _adicionar_features_avancadas(self, data: Dict) -> Dict:
        """
        Adiciona features mais complexas ao dataset
        """
        n_samples = len(data['idade'])
        
        # Features comportamentais
        data.update({
            'tempo_site': self.rng.exponential(5, n_samples),
            'paginas_visitadas': self.rng.poisson(4, n_samples),
            'interacoes_email': self.rng.poisson(2, n_samples),
            'cliques_anuncios': self.rng.poisson(3, n_samples),
            'visualizacoes_video': self.rng.poisson(2, n_samples),
            'compartilhamentos_social': self.rng.poisson(1, n_samples),
            
            # Features financeiras
            'valor_interesse': self.rng.uniform(1000, 5000, n_samples),
            'orcamento_declarado': self.rng.uniform(800, 6000, n_samples),
            
            # Features de origem
            'origem_trafego': self.rng.choice(
                ['Orgânico', 'Social', 'Email', 'Ads', 'Referral'],
                n_samples, p=[0.25, 0.2, 0.2, 0.25, 0.1]
            ),
            'dispositivo': self.rng.choice(
                ['Mobile', 'Desktop', 'Tablet'],
                n_samples, p=[0.5, 0.4, 0.1]
            )
        })
        
        return data
    
    def _gerar_target_avancado(self, data: Dict) -> Dict:
        """
        Gera target mais sofisticado baseado em múltiplas variáveis
        """
        # Calculando score de engajamento
        engagement_score = (
            (data['tempo_site'] > 5) * 0.2 +
            (data['paginas_visitadas'] > 3) * 0.15 +
            (data['interacoes_email'] > 1) * 0.15 +
            (data['cliques_anuncios'] > 2) * 0.1 +
            (data['visualizacoes_video'] > 1) * 0.1 +
            (data['compartilhamentos_social'] > 0) * 0.1 +
            (data['recursos_disponiveis'] == True) * 0.2
        )
        
        # Ajustando probabilidade baseado em outros fatores
        tech_bonus = np.where(data['nivel_tech'] == 'Avançado', 0.1, 
                            np.where(data['nivel_tech'] == 'Intermediário', 0.05, 0))
        
        interesse_bonus = np.where(data['interesse_ferramentas'] == 'Todos', 0.1, 0)
        
        probabilidade_final = np.clip(engagement_score + tech_bonus + interesse_bonus, 0, 1)
        
        data['converteu'] = self.rng.binomial(1, probabilidade_final)
        data['engagement_score'] = engagement_score
        
        return data
    
    def preprocessar_dados(self) -> Tuple:
        """
        Prepara os dados para modelagem com preprocessamento avançado
        """
        # Definindo features
        cat_features = [
            'categoria', 'forma_pagamento', 'nivel_tech', 
            'interesse_ferramentas', 'origem_trafego', 'dispositivo'
        ]
        num_features = [
            'idade', 'tempo_site', 'paginas_visitadas', 'interacoes_email',
            'cliques_anuncios', 'visualizacoes_video', 'compartilhamentos_social',
            'valor_interesse', 'orcamento_declarado'
        ]
        
        # Features temporais
        self.data['hora_dia'] = self.data['data'].dt.hour
        self.data['dia_semana'] = self.data['data'].dt.day_of_week
        self.data['mes'] = self.data['data'].dt.month
        num_features.extend(['hora_dia', 'dia_semana', 'mes'])
        
        # Preprocessamento
        X = self.data[cat_features + num_features]
        y_conversion = self.data['converteu']
        y_value = self.data['valor_interesse']
        
        # Pipeline de preprocessamento robusto
        numeric_transformer = Pipeline([
            ('clipper', IQRClipper()),
            ('scaler', RobustScaler())
        ])
        
        categorical_transformer = Pipeline([
            ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, num_features),
                ('cat', categorical_transformer, cat_features)
            ])
        
        return X, y_conversion, y_value, preprocessor
    
    def otimizar_hiperparametros(self, X: pd.DataFrame, y: pd.Series, pipeline: Pipeline) -> Dict:
        """
        Otimiza hiperparâmetros usando GridSearchCV
        """
        param_grid = {
            'classifier__max_depth': [3, 4, 5],
            'classifier__n_estimators': [100, 200],
            'classifier__learning_rate': [0.01, 0.1]
        }
        
        if self.quick:
            param_grid = {'classifier__max_depth': [3], 'classifier__n_estimators': [20]}

        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=3 if self.quick else 5,
            scoring='f1',
            n_jobs=1,
            error_score='raise',
        )
        grid_search.fit(X, y)
        self.selection_score = float(grid_search.best_score_)
        self.logger.info("Melhores parâmetros encontrados: %s", grid_search.best_params_)
        return grid_search.best_estimator_

    def treinar_modelos(self) -> Dict:
        """
        Treina os modelos com validação cruzada e balanceamento
        """
        X, y_conversion, y_value, preprocessor = self.preprocessar_dados()
        
        # Divisão treino-teste
        X_train, X_test, y_conv_train, y_conv_test, y_val_train, y_val_test = train_test_split(
            X, y_conversion, y_value, test_size=0.2, random_state=self.seed, stratify=y_conversion
        )
        
        if y_conv_train.value_counts().min() < 10:
            raise ValueError("A amostra não suporta a validação estratificada com SMOTE")

        # Pipeline de conversão com SMOTE
        conversion_pipeline = ImbPipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=self.seed, k_neighbors=2)),
            ('classifier', xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='logloss',
                n_jobs=1,
                random_state=self.seed
            ))
        ])
        
        # Pipeline de valor
        # O alvo da regressão (valor_interesse) não pode ser feature dela mesma (vazamento de dados)
        value_preprocessor = clone(preprocessor)
        value_preprocessor.transformers = [
            (nome, transf, [c for c in cols if c != 'valor_interesse'])
            for nome, transf, cols in value_preprocessor.transformers
        ]
        value_pipeline = Pipeline([
            ('preprocessor', value_preprocessor),
            ('regressor', GradientBoostingRegressor(random_state=self.seed))
        ])
        
        # Otimização e treinamento
        with mlflow.start_run():
            # Modelo de conversão
            best_conversion_model = self.otimizar_hiperparametros(
                X_train, y_conv_train, conversion_pipeline
            )
            conv_pred = best_conversion_model.predict(X_test)
            
            # Modelo de valor
            value_pipeline.fit(X_train, y_val_train)
            val_pred = value_pipeline.predict(X_test)
            
            # Métricas
            conv_report = classification_report(y_conv_test, conv_pred, output_dict=True, labels=[0, 1], zero_division=0)
            val_mse = mean_squared_error(y_val_test, val_pred)
            
            # Log métricas
            mlflow.log_metrics({
                'accuracy': conv_report['accuracy'],
                'f1_score': conv_report['1']['f1-score'],
                'mse_valor': val_mse,
                'cv_f1_internal_selection': self.selection_score
            })
            
        self.models['conversion'] = best_conversion_model
        self.models['value'] = value_pipeline
        
        # Segmentação de clientes
        X_transformed = preprocessor.fit_transform(X)
        kmeans = KMeans(n_clusters=4, random_state=42)
        clusters = kmeans.fit_predict(X_transformed)
        
        self.models['cluster'] = kmeans
        
        return {
            'conversion_metrics': conv_report,
            'value_prediction_mse': val_mse,
            'silhouette_score': silhouette_score(X_transformed, clusters)
        }
    
    def avaliar_modelo(self) -> Dict:
        """
        Realiza uma avaliação completa do modelo
        """
        # Feature importance (do classificador já treinado)
        modelo = self.models['conversion']
        nomes = modelo.named_steps['preprocessor'].get_feature_names_out()
        importancias = modelo.named_steps['classifier'].feature_importances_
        feature_importance = pd.DataFrame({
            'feature': nomes,
            'importance': importancias
        }).sort_values('importance', ascending=False).reset_index(drop=True)
        self.feature_importance = feature_importance

        resultado = {
            'cv_f1_selection': self.selection_score,
            'feature_importance': feature_importance
        }
        self.metrics_history.append({k: v for k, v in resultado.items() if k != 'feature_importance'})
        self.logger.info("F1 interno de seleção: %.4f", self.selection_score)
        return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo de ML com dados exclusivamente sintéticos")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="busca interna reduzida")
    parser.add_argument("--output", type=Path, help="diretório novo; padrão: temporário no diretório atual")
    args = parser.parse_args()
    if not 64 <= args.samples <= 10_000 or not 0 <= args.seed <= 2**32 - 1:
        parser.error("use 64–10.000 amostras e uma semente inteira de 0 a 4294967295")
    if args.output is None:
        output = Path(mkdtemp(prefix="marketing-demo-", dir=Path.cwd())).resolve()
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)

    # Sobrescreve a configuração do ambiente: a CLI nunca usa tracking remoto.
    mlflow.set_tracking_uri(f"sqlite:///{output / 'tracking.db'}")
    mlflow.create_experiment("marketing-synthetic", artifact_location=(output / "artifacts").as_uri())
    mlflow.set_experiment("marketing-synthetic")
    ml = EnhancedMarketingML(str(output / "demo.log"), quick=args.quick, seed=args.seed)
    ml.criar_dados_avancados(args.samples)
    metrics = ml.treinar_modelos()
    evaluation = ml.avaliar_modelo()
    report = conversion_report(metrics, evaluation)
    (output / "relatorio.html").write_text(report, encoding="utf-8")
    print("DEMONSTRAÇÃO COM DADOS SINTÉTICOS · NÃO USAR PARA DECISÕES REAIS")
    print(f"F1 (conjunto reservado): {metrics['conversion_metrics']['1']['f1-score']:.4f}")
    print(f"MSE (conjunto reservado): {metrics['value_prediction_mse']:.2f}")
    print(f"Relatório local: {output / 'relatorio.html'}")


def conversion_report(metrics: Dict, evaluation: Dict) -> str:
    scores = metrics["conversion_metrics"]
    rows = evaluation["feature_importance"].head(10)
    features = "".join(
        f"<li>{escape(row.feature)}: {row.importance:.4f}</li>" for row in rows.itertuples()
    )
    return f"""<!doctype html><html lang="pt-BR"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Marketing ML | Resumo sintético</title>
    <style>body{{margin:3em auto;max-width:45em;padding:0 1em;background:#102332;color:#effaff;
      font:18px system-ui}} details{{border:1px solid #74dfca;border-radius:12px;padding:1em;margin:1em 0}}
      summary{{cursor:pointer;color:#a9ffee}}</style>
    <h1>Marketing ML · dados sintéticos</h1>
    <p>Não usar para decisões reais. A avaliação usa dados da própria simulação.</p>
    <details open><summary>Conjunto reservado</summary>
      <p>F1 conversão: {scores['1']['f1-score']:.4f} · Acurácia: {scores['accuracy']:.4f}</p>
      <p>MSE valor: {metrics['value_prediction_mse']:.2f}</p></details>
    <details><summary>Seleção e segmentação (descritivas)</summary>
      <p>F1 da busca interna: {evaluation['cv_f1_selection']:.4f}, não é validação independente.</p>
      <p>Silhouette sobre a própria amostra: {metrics['silhouette_score']:.4f}</p></details>
    <details><summary>Variáveis com maior importância na simulação</summary><ol>{features}</ol></details>
    </html>"""


if __name__ == '__main__':
    main()
