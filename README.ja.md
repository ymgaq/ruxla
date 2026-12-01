[English](README.md) | 日本語 | [简体中文](README.zh-CN.md)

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

ruxla は、強化学習の環境をネイティブの速さで動かし、[JAX](https://github.com/jax-ml/jax) との互換性を保つライブラリです。
環境を JAX と同じ書き味で Rust で一度だけ書けば、ネイティブコードとして動かすことも、JAX に書き出して
`jit`、`vmap`、`grad` の中で使うこともできます。また、JAX ですでに書かれた環境を jaxpr から取り込み、
書き直さずに Rust へ事前コンパイルすることもできます。ruxla は JAX を置き換えるのではなく、JAX と併用する
ためのものです。

<p align="center">
  <img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-overview.png" alt="1つの IR を通る2つの流れ: JAX の環境をネイティブコードへ、Rust の環境を JAX へ" width="800">
</p>

## 性能

[gymnax](https://github.com/RobertTLange/gymnax)、[Pgx](https://github.com/sotetsuk/pgx)、[Jumanji](https://github.com/instadeepai/jumanji) の 71 環境(Ryzen 9 9950X)で、取り込んだ環境は JAX より、環境 1 個で **11.2 倍**、
4,096 個で **6.5 倍**速く、より強い JAX の基準と比べても **3.1 倍**と **2.1 倍**です。GPU 上のコンパイルした
PyTorch の PPO エージェントと 8 個または 64 個の環境では、9 タスク中 8 つで学習のスループットが最速の JAX の
バックエンドの **1.4〜5.8 倍**になります。詳しくは
[ベンチマーク](site/docs/benchmarks.md)と[論文](https://ymgaq.github.io/ruxla/paper/ruxla.pdf)を見てください。

<p align="center">
  <img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-speed.png" alt="1 秒あたりの環境のステップ数" width="800"><br>
  <em>1 秒あたりの環境のステップ数(gymnax、Pgx、Jumanji の 71 環境の幾何平均): CPU 上の ruxla、CPU 上の JAX、RTX 5090 上の JAX。</em>
</p>

<table align="center">
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-go2-backflip.gif" alt="Go2 のバックフリップ(MJX)" width="230"><br><sub>Go2 のバックフリップ(MJX)</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-waymax.gif" alt="Waymax" width="230"><br><sub>Waymax</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/ymgaq/ruxla/main/docs/assets/ruxla-craftax.gif" alt="Craftax" width="230"><br><sub>Craftax</sub></td>
  </tr>
</table>
<p align="center"><em>JAX の実装から取り込み、ネイティブコードとして動かした環境: 学習した方策による Unitree Go2 のバックフリップ(MJX)、Waymax、Craftax。</em></p>

## なぜ ruxla か

- **CPU の小さなバッチで速い。** CPU コア上の1個から数千個の環境(探索、評価、アクター)を、手書きに
  近い速さの素の Rust として動かします。実行時に Python も XLA も要りません。
- **1つの実装をネイティブと JAX の両方で。** 同じ Rust のコードが、ネイティブにも、JAX の中で `jit`、
  `vmap`、`grad` の下でも動きます。
- **PyTorch からも使える。** `ruxla.VecEnv` が CPU のスレッドで環境を動かし、NumPy の配列を GPU 上の
  エージェントに渡します。PyTorch の PPO では、Craftax で目標の収益に JAX(GPU で環境を実行)の 3 分の 1
  の時間で到達します。
- **JAX の環境を書き直さない。** gymnax、Pgx、Jumanji と、指定すれば [Craftax](https://github.com/MichaelTMatthews/Craftax)、[Brax](https://github.com/google/brax)、[MuJoCo
  Playground](https://github.com/google-deepmind/mujoco_playground)、[NAVIX](https://github.com/epignatelli/navix)、[XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid)、[JaxMARL](https://github.com/FLAIROx/JaxMARL)、[Waymax](https://github.com/waymo-research/waymax) を Rust にコンパイルし、結果は JAX と一致します。

## インストール

```bash
pip install ruxla           # Python: ruxla.VecEnv with NumPy; "ruxla[jax]" adds the JAX parts (JAX 0.12)
cargo add ruxla             # Rust
cargo add --build ruxla-build   # Rust: compile environments exported from JAX in build.rs
```

パッケージ: [PyPI](https://pypi.org/project/ruxla/) · [crates.io](https://crates.io/crates/ruxla) ·
[API リファレンス (docs.rs)](https://docs.rs/ruxla)。`ruxla.compile_env` と `ruxla-build` には Rust の
ツールチェイン(`cargo`)も必要です。

クローンしたリポジトリからビルドすることもできます。Python パッケージは [maturin](https://www.maturin.rs/) でビルドします。

```bash
git clone https://github.com/ymgaq/ruxla && cd ruxla
pip install "jax==0.12.*" maturin
cd python && maturin develop --release
```

wheel は Linux(x86-64、AArch64)と Apple シリコンの macOS 向けに用意しています。Windows はソースからの
ビルドで、テストしていません。Rust から XLA を動かす(`jit`)には PJRT プラグインが必要で、この 3 つの
プラットフォームでは ruxla が CPU 用のプラグインをダウンロードします(クローンでは
`scripts/fetch-pjrt-plugins.sh`)。それ以外の機能はプラグインなしで動きます。
[インストールのガイド](site/docs/getting-started/installation.md#platforms)を参照してください。

## 簡単な例

### 1. Rust で環境を書き、ネイティブに動かす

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

`ruxla_env::compiled::generate` は、同じ環境を Rust へ事前コンパイルし、最も速いネイティブコードにします
([ガイド](site/docs/guide/aot.md))。`crates/ruxla-env-aot` がその雛形です。

### 2. JAX の中で `jit`、`vmap`、`grad` と使う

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

JAX の中では環境はプリミティブ `ruxla_call` になり、XLA がプログラムのほかの部分と一緒にコンパイルします
([ガイド](site/docs/guide/jax-interop.md))。

### 3. 既存の JAX の環境を取り込み、ネイティブに動かす

```python
import numpy as np
import ruxla

# Export gymnax's CartPole (its jaxprs), compile it to native code with cargo, and load it.
compiled = ruxla.compile_env("gymnax:CartPole-v1")
envs = compiled.vec_env("gymnax_cartpole_v1", num_envs=4096, seed=0)  # NumPy, CPU threads
obs = envs.reset()
obs, reward, terminated, truncated, info = envs.step(np.zeros(4096, np.int32))
```

`compile_env` には Rust のツールチェーン(`cargo`)が要ります。Rust のプログラムでは、`ruxla-build` が
ビルドスクリプトから書き出した環境をコンパイルします。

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

ほかのライブラリ(Craftax、Brax、MuJoCo Playground、NAVIX、XLand-MiniGrid、JaxMARL、Waymax)は
[ガイド](site/docs/guide/import-jax-envs.md)を見てください。

### 4. PyTorch のエージェントを訓練する

環境の出力は NumPy の配列なので、どのフレームワークからでも学習できます。PyTorch では次のようになります。

```python
import torch, ruxla

envs = ruxla.VecEnv("Breakout-MinAtar", num_envs=64, seed=0)   # CPU threads, NumPy arrays
obs = torch.from_numpy(envs.reset()).cuda()
for t in range(1000):
    action = policy(obs)                                        # your PyTorch agent on the GPU
    obs, reward, terminated, truncated, info = envs.step(action.int().cpu().numpy())
    obs = torch.from_numpy(obs).cuda()
```

`step_into` を使うと、一度確保した配列に結果を書き込みます(pinned の tensor なら GPU への転送が非同期に
なります)。取り込んだ JAX の環境(Craftax など)も、`ruxla.compile_env(...).vec_env(...)` で同じ `VecEnv`
として使えます。[`python/examples/ppo_torch.py`](python/examples/ppo_torch.py) は CleanRL 風の完全な PPO
で、`torch.compile` したエージェントも選べます。[Using ruxla from PyTorch](site/docs/guide/pytorch.md) を参照してください。


## ドキュメント

- [はじめに](site/docs/getting-started/quickstart.md)と[ガイド](site/docs/index.md)
  (ドキュメントサイトの原稿。`site/` から MkDocs でビルドします。英語)
- [参照用の環境と取り込めるライブラリ](site/docs/environments.md)
- [開発者ガイド](site/docs/development.md)と[コントリビューションの手引き](CONTRIBUTING.md)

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

## ライセンス

[Apache License 2.0](LICENSE)。JAX と XLA に由来する部分については [NOTICE](NOTICE) を参照してください。
