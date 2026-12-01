"""PPO in PyTorch on a ruxla ``VecEnv``: the environments on CPU threads, the
agent on the GPU.

A single-file PPO in the style of CleanRL's ``ppo.py`` (an MLP actor-critic,
GAE, clipped objective, several epochs of minibatches per rollout). The
environments are compiled to native code and stepped by ``ruxla.VecEnv`` on
CPU threads, with no JAX at run time; the agent runs on the GPU (or the CPU
with ``--device cpu``). Each step:

1. the agent samples actions on the device, which are copied into a pinned
   host buffer (this waits for the device: the environments need them);
2. ``VecEnv.step_into`` writes the observations, rewards, and end flags into
   preallocated pinned buffers (no allocation per step, the GIL released
   while the threads step);
3. the buffers are copied to the device without blocking
   (``non_blocking=True``), and the episode statistics are accumulated on the
   device, so nothing else synchronizes until the end of the rollout.

``--compile`` runs the agent as LeanRL does: the policy of each step under
``torch.compile`` with CUDA graphs (``mode="reduce-overhead"``; the actions
sampled with the Gumbel-max trick, the same distribution as a categorical
sample), the PPO loss compiled, and a fused Adam. It removes most of the
agent's Python and kernel launch overhead per step, which otherwise dominates
with small batches of environments.

Usage::

    python python/examples/ppo_torch.py Breakout-MinAtar --num-envs 64
    python python/examples/ppo_torch.py CartPole-v1 --device cpu --total-steps 2e5
    python python/examples/ppo_torch.py Breakout-MinAtar --num-envs 64 --compile

The environment is a name of ``ruxla.VecEnv`` (``CartPole-v1``,
``Breakout-MinAtar``, ..., or the module name of an imported environment when
the extension was built with ``jax-envs``), or a module of a library built by
``ruxla.compile_env`` with ``--library``. The environment must have discrete
actions. Needs ``torch``.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn

import ruxla


def layer(i: int, o: int, std: float = math.sqrt(2)) -> nn.Linear:
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.constant_(lin.bias, 0.0)
    return lin


class Agent(nn.Module):
    """Separate actor and critic MLPs with two hidden layers (CleanRL's)."""

    def __init__(self, obs_dim: int, num_actions: int, width: int) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer(obs_dim, width), nn.Tanh(), layer(width, width), nn.Tanh(), layer(width, 1, 1.0)
        )
        self.actor = nn.Sequential(
            layer(obs_dim, width), nn.Tanh(), layer(width, width), nn.Tanh(), layer(width, num_actions, 0.01)
        )

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env", nargs="?", default="Breakout-MinAtar", help="a ruxla.VecEnv name or a library module")
    ap.add_argument("--library", help="a shared library of ruxla.compile_env (env is then one of its modules)")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--threads", type=int, help="threads that step the environments (default: all cores)")
    ap.add_argument("--total-steps", type=float, default=2e6, help="environment steps to train for")
    ap.add_argument("--num-steps", type=int, default=64, help="steps per environment per rollout")
    ap.add_argument("--width", type=int, default=256, help="hidden units of the MLPs")
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--compile", action="store_true", help="compile the agent (CUDA graphs on the GPU, LeanRL)")
    ap.add_argument("--log-every", type=int, default=10, help="print every this many updates")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    on_gpu = device.type == "cuda"
    torch.manual_seed(args.seed)
    n, T = args.num_envs, args.num_steps
    gamma, lam, clip, epochs, minibatches = 0.99, 0.95, 0.2, 4, 4
    ent_coef, vf_coef, max_grad_norm = 0.01, 0.5, 0.5
    updates = max(1, int(args.total_steps) // (n * T))

    envs = ruxla.VecEnv(args.env, n, seed=args.seed, num_threads=args.threads, library=args.library)
    if envs.action_space[0] != "discrete":
        raise SystemExit(f"{envs.name} does not have discrete actions")
    obs_dim = math.prod(envs.obs_shape)

    # The host buffers of `step_into`, allocated once. Pinned memory makes
    # the copies to the GPU asynchronous; `.numpy()` gives NumPy views of the
    # same memory (C-contiguous, float32 and bool), which ruxla writes into.
    pin = on_gpu
    obs_host = torch.zeros((n, obs_dim), dtype=torch.float32, pin_memory=pin)
    rew_host = torch.zeros(n, dtype=torch.float32, pin_memory=pin)
    term_host = torch.zeros(n, dtype=torch.bool, pin_memory=pin)
    trunc_host = torch.zeros(n, dtype=torch.bool, pin_memory=pin)
    act_host = torch.zeros(n, dtype=torch.int32, pin_memory=pin)
    obs_np, rew_np, term_np, trunc_np, act_np = (
        x.numpy() for x in (obs_host, rew_host, term_host, trunc_host, act_host)
    )
    # Their copies on the device.
    obs = torch.zeros((n, obs_dim), device=device)
    reward = torch.zeros(n, device=device)
    term = torch.zeros(n, dtype=torch.bool, device=device)
    trunc = torch.zeros(n, dtype=torch.bool, device=device)

    obs_np[:] = envs.reset().reshape(n, obs_dim)
    obs.copy_(obs_host)

    agent = Agent(obs_dim, envs.num_actions, args.width).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5, fused=args.compile)

    def policy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Samples actions (Gumbel-max) with their log-probabilities and the
        values."""
        logits = agent.actor(x)
        logp_all = torch.log_softmax(logits, -1)
        u = torch.rand_like(logits).clamp_(1e-20, 1.0)
        action = torch.argmax(logits - torch.log(-torch.log(u)), -1)
        return action, logp_all.gather(-1, action[:, None]).squeeze(-1), agent.value(x)

    def ppo_loss(
        o: torch.Tensor, act: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor, ret: torch.Tensor
    ) -> torch.Tensor:
        logp_all = torch.log_softmax(agent.actor(o), -1)
        logp = logp_all.gather(-1, act[:, None]).squeeze(-1)
        entropy = -(logp_all.exp() * logp_all).sum(-1)
        ratio = (logp - logp_old).exp()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - clip, 1 + clip)).mean()
        v_loss = ((agent.value(o) - ret) ** 2).mean()
        return pg + vf_coef * v_loss - ent_coef * entropy.mean()

    step_policy: Callable[[torch.Tensor], tuple[torch.Tensor, ...]] = policy
    loss_fn: Callable[..., torch.Tensor] = ppo_loss
    if args.compile:
        # CUDA graphs on the GPU; their outputs are overwritten at the next
        # replay, hence `cudagraph_mark_step_begin` and the clones below.
        step_policy = torch.compile(policy, mode="reduce-overhead" if on_gpu else None, fullgraph=True)
        loss_fn = torch.compile(ppo_loss, fullgraph=True)

    buf_obs = torch.zeros((T, n, obs_dim), device=device)
    buf_act = torch.zeros((T, n), dtype=torch.long, device=device)
    buf_logp = torch.zeros((T, n), device=device)
    buf_rew = torch.zeros((T, n), device=device)
    buf_done = torch.zeros((T, n), device=device)
    buf_val = torch.zeros((T, n), device=device)
    ep_ret = torch.zeros(n, device=device)
    # The returns of the episodes that ended since the last log, on the device.
    ended_ret = torch.zeros((), device=device)
    ended = torch.zeros((), device=device)

    print(f"{envs!r}, agent on {device}{' (compiled)' if args.compile else ''}, {updates} updates", flush=True)
    t_start = time.perf_counter()
    t_log, steps_log = t_start, 0
    for u in range(1, updates + 1):
        with torch.no_grad():
            for t in range(T):
                buf_obs[t] = obs
                if args.compile:
                    if on_gpu:
                        torch.compiler.cudagraph_mark_step_begin()
                    action, logp, value = (x.clone() for x in step_policy(obs))
                else:
                    action, logp, value = step_policy(obs)
                buf_act[t], buf_logp[t], buf_val[t] = action, logp, value
                # A blocking copy: it waits for the device, so the previous
                # step's asynchronous copies out of the host buffers are done
                # before `step_into` overwrites them.
                act_host.copy_(action)
                envs.step_into(act_np, obs_np, rew_np, term_np, trunc_np)
                obs.copy_(obs_host, non_blocking=True)
                reward.copy_(rew_host, non_blocking=True)
                term.copy_(term_host, non_blocking=True)
                trunc.copy_(trunc_host, non_blocking=True)
                # `step_into` has no final observations, so truncated episodes
                # are not bootstrapped (as in CleanRL's ppo.py).
                done = (term | trunc).float()
                buf_rew[t], buf_done[t] = reward, done
                ep_ret += reward
                ended_ret += (ep_ret * done).sum()
                ended += done.sum()
                ep_ret *= 1 - done

            # Generalized advantage estimation.
            next_val = agent.value(obs)
            adv = torch.zeros_like(buf_rew)
            last = torch.zeros(n, device=device)
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv * (1 - buf_done[t]) - buf_val[t]
                last = delta + gamma * lam * (1 - buf_done[t]) * last
                adv[t] = last
            ret = adv + buf_val

        b_obs, b_act, b_logp = buf_obs.reshape(T * n, -1), buf_act.reshape(-1), buf_logp.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        mb = T * n // minibatches
        for _ in range(epochs):
            perm = torch.randperm(T * n, device=device)
            for k in range(minibatches):
                idx = perm[k * mb : (k + 1) * mb]
                loss = loss_fn(b_obs[idx], b_act[idx], b_logp[idx], b_adv[idx], b_ret[idx])
                opt.zero_grad(set_to_none=not args.compile)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm, foreach=True)
                opt.step()

        if u % args.log_every == 0 or u == updates:
            # The only synchronization: once per log.
            mean_ret, episodes = float(ended_ret) / max(float(ended), 1.0), int(ended)
            now, steps = time.perf_counter(), u * n * T
            sps = (steps - steps_log) / (now - t_log)
            print(
                f"update {u:5d}  steps {steps:10,d}  return {mean_ret:8.3f} ({episodes} episodes)  {sps:10,.0f} steps/s",
                flush=True,
            )
            ended_ret.zero_()
            ended.zero_()
            t_log, steps_log = now, steps
    total = time.perf_counter() - t_start
    print(f"{updates * n * T:,d} steps in {total:.1f} s ({updates * n * T / total:,.0f} steps/s)")


if __name__ == "__main__":
    main()
