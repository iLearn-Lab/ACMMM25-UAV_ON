"""
Evaluation entrypoint for the BEEA-inspired UAV-ON wrapper.

This script mirrors the existing UAV-ON baseline evaluators (`eval_2.py` and
`eval_cliph.py`) but swaps the model wrapper for `BEEAUAVON`. It keeps the normal
UAV-ON evaluation loop, environment reset/action calls, metric tracking, and
result saving behavior unchanged.

Typical usage:

    uv run python -u ./src/eval_beea.py \
        --maxActions 150 \
        --eval_save_path ./beea_uavon_logs/scene \
        --dataset_path /path/to/dataset.json \
        --is_fixed true \
        --gpu_id 0 \
        --batchSize 1 \
        --simulator_tool_port 30000 \
        --beea_feature_mode simple \
        --beea_debug true

The AirSim simulator server must already be running, exactly as with the existing
AOA/CLIP-H baselines.
"""

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tqdm

sys.path.append(str(Path(str(os.getcwd())).resolve()))

from common.param import args
from env_uav import AirVLNENV
from model_wrapper.base_model import BaseModelWrapper
from model_wrapper.beea.wrapper import BEEAUAVON
from src.closeloop_util import BatchIterator, EvalBatchState, initialize_env_eval
from utils.logger import logger


def eval(modelWrapper: BaseModelWrapper, env: AirVLNENV, is_fixed: bool, save_eval_path: str) -> None:
    """
    Run closed-loop UAV-ON evaluation for one model wrapper.

    Args:
        modelWrapper: Model wrapper implementing `prepare_inputs(...)` and
            `run(...)`. For this script it is normally `BEEAUAVON`.
        env: Initialized UAV-ON AirSim evaluation environment.
        is_fixed: Whether action magnitudes are fixed by AirSim settings.
        save_eval_path: Evaluation output path. Kept for compatibility with the
            existing evaluator signature; saving is handled inside `EvalBatchState`.

    Returns:
        None. Results are saved by `EvalBatchState` under `args.eval_save_path`.
    """
    _ = save_eval_path

    with torch.no_grad():
        data = BatchIterator(env)
        data_len = len(data)
        pbar = tqdm.tqdm(total=data_len, desc="batch")
        completed = 0

        while True:
            # Pull the next dataset minibatch and initialize per-episode state.
            env_batch = env.next_minibatch(skip_scenes=[])
            if env_batch is None:
                break

            batch_state = EvalBatchState(batch_size=env.batch_size, env_batchs=env_batch, env=env, save_eval_path=save_eval_path)
            pbar.update(n=env.batch_size)
            completed += env.batch_size

            # Prepare the first decision input from reset observations.
            inputs, user_prompts = modelWrapper.prepare_inputs(batch_state.episodes, is_fixed)

            for step in range(args.maxActions):
                logger.info("Step: {} \t Completed: {} / {}".format(step, completed - batch_state.skips.count(False), data_len))

                start_time = time.time()
                actions, steps_size, dones = modelWrapper.run(inputs, is_fixed)
                print("get actions time:", time.time() - start_time)

                # A predicted `stop` marks the episode done before the environment
                # action update, matching the existing baseline loop behavior.
                for i, done in enumerate(dones):
                    if done:
                        batch_state.dones[i] = True

                for i, action in enumerate(actions):
                    print(action, ":", steps_size[i])

                env.makeActions(actions, steps_size, is_fixed)
                obs = env.get_obs()
                batch_state.update_from_env_output(obs, user_prompts, actions, steps_size, is_fixed)
                batch_state.update_metric()

                if batch_state.check_batch_termination(step):
                    break

                # Build the next step's model inputs from the updated episode history.
                inputs, user_prompts = modelWrapper.prepare_inputs(batch_state.episodes, is_fixed)

        try:
            pbar.close()
        except Exception:
            pass


def main() -> None:
    """
    Initialize seeds, environment, wrapper, and run evaluation.

    Returns:
        None.
    """
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    env = initialize_env_eval(dataset_path=args.dataset_path, save_path=args.eval_save_path)
    fixed = args.is_fixed
    save_eval_path = os.path.join(args.eval_save_path, args.name)

    if not os.path.exists(args.eval_save_path):
        os.makedirs(args.eval_save_path)

    modelWrapper = BEEAUAVON(fixed=fixed, batch_size=args.batchSize)
    eval(modelWrapper=modelWrapper, env=env, is_fixed=fixed, save_eval_path=save_eval_path)
    env.delete_VectorEnvUtil()


if __name__ == "__main__":
    main()
