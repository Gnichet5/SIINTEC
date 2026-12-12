import time
import pandas as pd
from contextlib import ExitStack, closing
from utils.resource_monitor import ResourceMonitor
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from custom_env.temp_control_env import TempControlEnv

if __name__ == "__main__":
    N_RUNS = 5
    
    CONFIG = {
        "enable_matrix_calcs": True,
        "enable_high_precision": True
    }
    
    results = []
    output_file = 'base_heavy_evaluation.csv' 

    for i in range(N_RUNS):
        print(f"--- Iniciando Execução BASE (PESADO) N° {i+1}/{N_RUNS} ---")
        
        with ResourceMonitor() as monitor, ExitStack() as environments:
            start_time = time.time()

            env = environments.enter_context(closing(Monitor(TempControlEnv(config=CONFIG))))

            model = PPO("MlpPolicy", env, verbose=0)
            model.learn(total_timesteps=20000)

            training_time = time.time() - start_time

            mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)

        resource_usage = monitor.result

        run_data = {
            'config': 'base_pesado',
            'run': i + 1,
            'reward_mean': mean_reward,
            'reward_std': std_reward,
            'time': training_time,
            'cpu_mean': resource_usage['cpu_mean'],
            'gpu_mean': resource_usage['gpu_mean']
        }
        results.append(run_data)
        print(f"Resultado da execução {i+1}: {run_data}")

    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"Resultados da avaliação base (pesado) salvos em {output_file}")