import time
import pandas as pd
from contextlib import ExitStack, closing
from utils.resource_monitor import ResourceMonitor
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor # CORREÇÃO: Importação adicionada
from stable_baselines3.common.vec_env import SubprocVecEnv
from custom_env.temp_control_env import TempControlEnv

def make_env(env_id, rank, seed=0, config={}):
    """Função para criar um ambiente para o SubprocVecEnv."""
    def _init():
        env = Monitor(TempControlEnv(config=config))
        env.reset(seed=seed + rank)
        return env
    return _init

if __name__ == "__main__":
    N_RUNS = 5
    NUM_CPU = 4 # 
    CONFIG = {
        "enable_matrix_calcs": True,
        "enable_high_precision": True
    }
    
    results = []
    output_file = 'parallel_evaluation.csv'

    for i in range(N_RUNS):
        run_seed = 42 + i 
        print(f"[RUN {i+1}] Seed: {run_seed} - Inicializando {NUM_CPU} ambientes em paralelo...")

        with ResourceMonitor() as monitor, ExitStack() as environments:
            start_time = time.time()

            vec_env = environments.enter_context(closing(SubprocVecEnv(
                [make_env('temp-control', j, seed=run_seed, config=CONFIG) for j in range(NUM_CPU)]
            )))

            model = PPO("MlpPolicy", vec_env, verbose=0, seed=run_seed)

            print(f"[RUN {i+1}] Iniciando treinamento...")
            model.learn(total_timesteps=20000)

            training_time = time.time() - start_time

            print(f"[RUN {i+1}] Treinamento concluído. Iniciando avaliação...")

            eval_env = environments.enter_context(closing(Monitor(TempControlEnv(config=CONFIG))))
            mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)

        resource_usage = monitor.result
        print(f"[RUN {i+1}] Finalizado. Média recompensa: {mean_reward:.2f} (±{std_reward:.2f})\n")

        run_data = {
            'config': 'parallel_pesado',
            'run': i + 1,
            'reward_mean': mean_reward,
            'reward_std': std_reward,
            'time': training_time,
            'cpu_mean': resource_usage['cpu_mean'],
            'gpu_mean': resource_usage['gpu_mean'],
        }
        results.append(run_data)

    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"Resultados da avaliação paralela salvos em {output_file}")