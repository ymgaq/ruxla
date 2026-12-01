[English](README.md) | [日本語](README.ja.md) | 简体中文

<p align="center">
  <img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-banner.png" alt="ruxla" width="640">
</p>

<p align="center">
  <a href="https://ymgaq.github.io/ruxla/"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/button-project.png" alt="Project page" height="30"></a>&nbsp;
  <a href="https://ymgaq.github.io/ruxla/paper/ruxla.pdf"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/button-paper.png" alt="Paper" height="30"></a>&nbsp;
  <a href="https://ymgaq.github.io/ruxla/docs/"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/button-docs.png" alt="Docs" height="30"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/ruxla/"><img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pypi.org/project/ruxla/"><img src="https://img.shields.io/pypi/v/ruxla?logo=pypi&logoColor=white&label=PyPI&cacheSeconds=3600" alt="PyPI"></a>
  <a href="https://crates.io/crates/ruxla"><img src="https://img.shields.io/crates/v/ruxla?logo=rust&label=crates.io&cacheSeconds=3600" alt="crates.io"></a>
  <a href="https://docs.rs/ruxla"><img src="https://img.shields.io/docsrs/ruxla?logo=docsdotrs&label=docs.rs&cacheSeconds=3600" alt="docs.rs"></a>
  <a href="https://github.com/ymgaq/ruxla/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License: Apache 2.0"></a>
  <a href="https://github.com/ymgaq/ruxla/actions/workflows/ci.yml"><img src="https://github.com/ymgaq/ruxla/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
</p>

ruxla 以原生速度运行强化学习环境，同时保持与 [JAX](https://github.com/jax-ml/jax) 的兼容。用与 JAX 相同的写法在 Rust 中只写一次环境，
既可以作为原生代码运行，也可以导出到 JAX 中，在 `jit`、`vmap` 和 `grad` 下使用。也可以把已经用 JAX
写好的环境从其 jaxpr 导入，无需重写，提前编译（AOT）为 Rust。ruxla 的定位是与 JAX 配合使用，而不是取代它。

<p align="center">
  <img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-overview.png" alt="经过同一个 IR 的两条路径：把 JAX 环境编译为原生代码，把 Rust 环境导出到 JAX" width="800">
</p>

## 性能

在 [gymnax](https://github.com/RobertTLange/gymnax)、[Pgx](https://github.com/sotetsuk/pgx) 和 [Jumanji](https://github.com/instadeepai/jumanji) 的 71 个环境上（Ryzen 9 9950X），导入的环境在单个环境时比 JAX 快 **11.2 倍**，
4,096 个环境时快 **6.5 倍**；与更强的 JAX 基线相比，仍快 **3.1 倍**和 **2.1 倍**。在 GPU 上使用编译后的
PyTorch PPO 智能体、8 或 64 个环境时，在九个任务中的八个上，训练吞吐量是最快的 JAX 后端的 **1.4–5.8 倍**。详见
[基准测试](site/docs/benchmarks.md)和[论文](https://ymgaq.github.io/ruxla/paper/ruxla.pdf)。

<p align="center">
  <img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-speed.png" alt="每秒环境步数" width="800"><br>
  <em>每秒环境步数（gymnax、Pgx 和 Jumanji 的 71 个环境的几何平均）：CPU 上的 ruxla、CPU 上的 JAX 以及 RTX 5090 上的 JAX。</em>
</p>

<table align="center">
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-go2-backflip.gif" alt="Go2 后空翻（MJX）" width="230"><br><sub>Go2 后空翻（MJX）</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-waymax.gif" alt="Waymax" width="230"><br><sub>Waymax</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-craftax.gif" alt="Craftax" width="230"><br><sub>Craftax</sub></td>
  </tr>
</table>
<p align="center"><em>从 JAX 实现导入并作为原生代码运行的环境：使用训练好的策略完成后空翻的 Unitree Go2（MJX）、Waymax 和 Craftax。</em></p>

## 为什么选择 ruxla

- **在 CPU 上的小批量场景中更快。** CPU 核上的一个到几千个环境（搜索、评估、actor）以普通 Rust 代码运行，
  速度接近手写代码，运行时不需要 Python，也不需要 XLA。
- **一份实现，两边通用。** 同一份 Rust 代码既能原生运行，也能在 JAX 中于 `jit`、`vmap` 和 `grad` 下运行。
- **可配合 PyTorch 使用。** `ruxla.VecEnv` 在 CPU 线程上运行环境，并把 NumPy 数组交给 GPU 上的智能体；
  用 PyTorch 的 PPO 时，在 Craftax 上达到目标回报的时间是 JAX（在 GPU 上运行环境）的三分之一。
- **无需重写 JAX 环境。** gymnax、Pgx、Jumanji，以及按需指定的 [Craftax](https://github.com/MichaelTMatthews/Craftax)、[Brax](https://github.com/google/brax)、[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)、
  [NAVIX](https://github.com/epignatelli/navix)、[XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid)、[JaxMARL](https://github.com/FLAIROx/JaxMARL) 和 [Waymax](https://github.com/waymo-research/waymax) 都可以编译为 Rust，结果与 JAX 一致。

## 安装

```bash
pip install ruxla           # Python: ruxla.VecEnv with NumPy; "ruxla[jax]" adds the JAX parts (JAX 0.12)
cargo add ruxla             # Rust
cargo add --build ruxla-build   # Rust: compile environments exported from JAX in build.rs
```

软件包：[PyPI](https://pypi.org/project/ruxla/) · [crates.io](https://crates.io/crates/ruxla) ·
[API 参考 (docs.rs)](https://docs.rs/ruxla)。`ruxla.compile_env` 和 `ruxla-build` 还需要 Rust 工具链（`cargo`）。

也可以从克隆的仓库构建，Python 包用 [maturin](https://www.maturin.rs/) 构建：

```bash
git clone https://github.com/ymgaq/ruxla && cd ruxla
pip install "jax==0.12.*" maturin
cd python && maturin develop --release
```

提供 Linux（x86-64、AArch64）和 Apple 芯片 macOS 的 wheel；Windows 需从源码构建，未经测试。从 Rust
运行 XLA（`jit`）需要 PJRT 插件：在这三个平台上 ruxla 会自动下载 CPU 插件（在克隆的仓库中用
`scripts/fetch-pjrt-plugins.sh`）；其他功能无需插件。详见[安装指南](site/docs/getting-started/installation.md#platforms)。

## 快速示例

### 1. 用 Rust 编写环境并原生运行

```rust
use ruxla::env::{ActionSpace, Environment, Transition, VecEnv};
use ruxla::prelude::*;

/// A walk on a line: each step moves left or right; the episode ends at either end.
#[derive(Clone, Debug, Tree)]
pub struct WalkState<B: Backend> {
    pub x: F32<B>,
    pub time: I32<B>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Walk;

impl Environment for Walk {
    type State<B: Backend> = WalkState<B>;
    type Params<B: Backend> = ();
    type Obs<B: Backend> = F32<B>;
    type Action<B: Backend> = I32<B>;

    fn name(&self) -> &str {
        "Walk"
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(2)
    }

    fn default_params<B: Backend>(&self) {}

    fn reset<B: Backend>(&self, key: Key<B>, _: &()) -> (F32<B>, WalkState<B>) {
        let x: F32<B> = random::uniform(&key, [], -1.0f32, 1.0f32).to_scalar();
        (x, WalkState { x, time: I32::new(0) })
    }

    fn step_env<B: Backend>(
        &self,
        key: Key<B>,
        s: &WalkState<B>,
        action: I32<B>,
        _: &(),
    ) -> Transition<B, WalkState<B>, F32<B>> {
        let noise: F32<B> = random::normal(&key, []).to_scalar();
        let x = s.x + action.cast::<f32>() * 2.0 - 1.0 + noise * 0.1;
        let terminated = x.gt(5.0) | x.lt(-5.0);
        let reward = lax::select(terminated, F32::new(1.0), F32::new(0.0));
        let state = WalkState { x, time: s.time + 1 };
        Transition { obs: x, state, reward, terminated }
    }

    fn is_truncated<B: Backend>(&self, s: &WalkState<B>, _: &()) -> Bool<B> {
        s.time.ge(100)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Natively: 1,024 walks stepped in parallel on all cores, with automatic resets.
    let mut envs = VecEnv::new(Walk, 1024, 0);
    let step = envs.step(&vec![1; 1024]);
    println!("reward of the first walk: {}", step.reward[0]);

    // As IR: a package for JAX.
    ruxla::env::export(&Walk, "walk.ruxlapkg")?;
    Ok(())
}
```

`ruxla_env::compiled::generate` 可以把同一个环境提前编译为 Rust，得到最快的原生代码
（[指南](site/docs/guide/aot.md)）；`crates/ruxla-env-aot` 是一个模板。

### 2. 在 JAX 中配合 `jit`、`vmap` 和 `grad` 使用

```python
import jax
import jax.numpy as jnp
import ruxla

env = ruxla.load_env("walk.ruxlapkg")  # gymnax's API
keys = jax.random.split(jax.random.key(0), 4096)
obs, states = jax.vmap(env.reset)(keys)
step = jax.jit(jax.vmap(env.step))
obs, states, reward, terminated, truncated, info = step(keys, states, jnp.ones(4096, jnp.int32))

# Derivatives flow through the environment (here Pendulum, a reference environment
# exported with `cargo run -p ruxla-env --example export_env -- pendulum pendulum.ruxlapkg`).
pendulum = ruxla.load_env("pendulum.ruxlapkg")
key = jax.random.key(1)
_, state = pendulum.reset(key)
d_reward = jax.grad(lambda a: pendulum.step(key, state, a)[2])(jnp.array([0.5]))
```

在 JAX 中，环境是原语 `ruxla_call`，XLA 会把它与程序的其余部分一起编译（[指南](site/docs/guide/jax-interop.md)）。

### 3. 导入已有的 JAX 环境并原生运行

```python
import numpy as np
import ruxla

# Export gymnax's CartPole (its jaxprs), compile it to native code with cargo, and load it.
compiled = ruxla.compile_env("gymnax:CartPole-v1")
envs = compiled.vec_env("gymnax_cartpole_v1", num_envs=4096, seed=0)  # NumPy, CPU threads
obs = envs.reset()
obs, reward, terminated, truncated, info = envs.step(np.zeros(4096, np.int32))
```

`compile_env` 需要 Rust 工具链（`cargo`）。在 Rust 程序中，`ruxla-build` 在构建脚本里编译导出的环境：

```bash
python -m ruxla.export gymnax:CartPole-v1 --out envs   # exported jaxprs in envs/gymnax_cartpole_v1
```

```rust
// build.rs (with ruxla-build as a build dependency)
fn main() { ruxla_build::compile_envs("envs"); }

// src/main.rs
ruxla_env::include_envs!();
use ruxla_env::compiled::{CompiledEnv, key, split_key};

fn main() {
    let env = gymnax_cartpole_v1::Env;
    let (_obs, mut state) = env.reset(key(0));
    let mut k = key(1);
    for t in 0..1000 {
        let (next, sub) = split_key(k);
        k = next;
        state = env.step(sub, &state, t % 2).state;
    }
}
```

其他库（Craftax、Brax、MuJoCo Playground、NAVIX、XLand-MiniGrid、JaxMARL、Waymax）请参阅
[指南](site/docs/guide/import-jax-envs.md)。

### 4. 训练 PyTorch 智能体

环境输出的是 NumPy 数组，任何框架都可以用来学习。以 PyTorch 为例：

```python
import torch, ruxla

envs = ruxla.VecEnv("Breakout-MinAtar", num_envs=64, seed=0)   # CPU threads, NumPy arrays
obs = torch.from_numpy(envs.reset()).cuda()
for t in range(1000):
    action = policy(obs)                                        # your PyTorch agent on the GPU
    obs, reward, terminated, truncated, info = envs.step(action.int().cpu().numpy())
    obs = torch.from_numpy(obs).cuda()
```

`step_into` 会把结果写入预先分配好的数组（使用 pinned tensor 时，到 GPU 的拷贝是异步的）。导入的 JAX 环境
（如 Craftax）也可以通过 `ruxla.compile_env(...).vec_env(...)` 得到同样的 `VecEnv`。
[`python/examples/ppo_torch.py`](python/examples/ppo_torch.py) 是完整的 CleanRL 风格 PPO，也可以选择用
`torch.compile` 编译的智能体；详见 [Using ruxla from PyTorch](site/docs/guide/pytorch.md)。


## 文档

- [入门](site/docs/getting-started/quickstart.md)与[指南](site/docs/index.md)
  （文档站点的源文件，在 `site/` 中用 MkDocs 构建；英文）
- [参考环境与可导入的库](site/docs/environments.md)
- [开发者指南](site/docs/development.md)与[贡献指南](CONTRIBUTING.md)

## 引用

```bibtex
@misc{yamaguchi2026ruxla,
  title  = {ruxla: Native-Speed {JAX} Environments for Reinforcement Learning at Small Batch Sizes},
  author = {Yamaguchi, Yu},
  year   = {2026},
  url    = {https://ymgaq.github.io/ruxla/paper/ruxla.pdf},
  note   = {Preprint}
}
```

## 许可证

[Apache License 2.0](LICENSE)。源自 JAX 和 XLA 的部分请参见 [NOTICE](NOTICE)。
