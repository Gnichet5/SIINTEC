# Otimização do treinamento de agentes de aprendizado por reforço em processos industriais simulados

Pesquisa premiada no **XI SIINTEC**, na categoria **Tecnologias Digitais e Computação de Alto Desempenho**. Guilherme Peniche Cordeiro, Eduardo Mansur Ferreira Bittencourt Júnior e Michell Thompson Ferreira Santiago compararam estratégias de treinamento de agentes PPO em um ambiente simulado de controle térmico industrial, com execução sequencial, paralelismo e ajuste de hiperparâmetros. É um trabalho de conferência independente do TCC sobre detecção de fraudes.

[Anais do XI SIINTEC](https://doity.com.br/anais/senaicimatec/trabalho/471047) · [Artigo publicado no Journal of Bioengineering, Technologies and Health](https://doi.org/10.34178/jbth.v9i7.657)

## Código e resultados

- [Ambiente de simulação](custom_env/temp_control_env.py), implementado com Gymnasium.
- [Treinamento sequencial](base.py) e [treinamento paralelo](parallel.py), com PPO do Stable-Baselines3.
- [Otimização com Optuna](optuna_experiment.py) e [avaliação paralela com ajustes](parallel_optuna.py).
- [Resultados sequenciais](base_heavy_evaluation.csv), [resultados paralelos](parallel_final_evaluation.csv) e [resultados com Optuna](optuna_final_evaluation.csv).

## Reprodução

Use Python 3.11 ou 3.12 e instale as [dependências](requirements.txt) em um ambiente virtual. Os scripts de treinamento gravam CSVs com os mesmos nomes dos resultados versionados. Execute em uma cópia de trabalho separada para preservar os registros do artigo.

```bash
python -m pip install -r requirements.txt
python base.py
python parallel.py
```

As medições de desempenho dependem do hardware, da disponibilidade de GPU e da configuração de cada experimento.
