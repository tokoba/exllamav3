# ExLlamaV3 アーキテクチャドキュメント

## 目次

1. [プロジェクト概要](#プロジェクト概要)
2. [アーキテクチャ概要](#アーキテクチャ概要)
3. [主要コンポーネント](#主要コンポーネント)
   - [Models & Config](#models--config)
   - [Modules](#modules)
   - [Generator](#generator)
   - [Cache](#cache)
   - [Tokenizer](#tokenizer)
   - [Sampler](#sampler)
4. [EXL3量子化システム](#exl3量子化システム)
5. [CUDA拡張とカーネル](#cuda拡張とカーネル)
6. [モデル変換プロセス](#モデル変換プロセス)
7. [使用例とワークフロー](#使用例とワークフロー)
8. [パフォーマンス最適化](#パフォーマンス最適化)

---

## プロジェクト概要

**ExLlamaV3**は、大規模言語モデル（LLM）の高速推論を実現するための、最新の推論エンジンライブラリです。

### 主な特徴

- **SOTA量子化**: QTIP ベースの EXL3 量子化フォーマット
- **高速推論**: Marlin 風 GEMM カーネルによるメモリバウンド性能
- **モジュラー設計**: クリーンで拡張可能なアーキテクチャ
- **ページドKVキャッシュ**: 効率的なメモリ管理
- **動的バッチング**: 複数ジョブの並列実行
- **投機的デコーディング**: ドラフトモデルによる高速化
- **FlashAttention統合**: 最適化されたアテンション計算

### サポートアーキテクチャ

- **Llama** (Llama 2, Llama 3, Llama 3.1)
- **Mistral**
- **Qwen2/Qwen3**
- **Phi3**
- **Gemma2**
- **DeciLM**
- **GLM4**
- **Cohere/Cohere2**

### 依存関係

```python
torch>=2.6.0           # PyTorchコア
flash_attn>=2.7.4      # FlashAttention実装
tokenizers>=0.21.1     # HuggingFace Tokenizers
numpy>=2.1.0           # 数値計算
safetensors>=0.3.2     # 安全なテンソル保存
```

---

## アーキテクチャ概要

ExLlamaV3は、以下の主要レイヤーで構成されています：

```
┌─────────────────────────────────────────────────┐
│              Application Layer                   │
│         (examples/chat.py, etc.)                │
└─────────────────────────────────────────────────┘
                       │
┌─────────────────────────────────────────────────┐
│            Generator & Sampler                   │
│  (Job管理, バッチング, サンプリング)            │
└─────────────────────────────────────────────────┘
                       │
┌─────────────────────────────────────────────────┐
│         Model & Modules Layer                    │
│  (Transformer, Attention, MLP, Norms)           │
└─────────────────────────────────────────────────┘
                       │
┌─────────────────────────────────────────────────┐
│        Quantization & Linear Layers              │
│      (EXL3, FP16, GEMM Kernels)                 │
└─────────────────────────────────────────────────┘
                       │
┌─────────────────────────────────────────────────┐
│         CUDA Extensions (C++/CUDA)               │
│  (Kernels, RoPE, Norms, Attention)              │
└─────────────────────────────────────────────────┘
```

---

## 主要コンポーネント

### Models & Config

#### Config クラス (`exllamav3/models/config.py`)

**役割**: モデル設定の読み込みと検証

**主要機能**:
- HuggingFace `config.json` の読み込み
- アーキテクチャ検証
- SafeTensors コレクション管理
- RoPE設定の読み込み

**コード構造**:
```python
class Config(ABC):
    arch_string = None  # アーキテクチャ識別子

    def __init__(self, directory: str, model_class, **kwargs):
        # config.json の読み込み
        # SafeTensors ファイルの収集
        # トークンID設定（BOS, EOS, PAD）
        # アーキテクチャ検証

    @staticmethod
    def from_directory(directory: str, **kwargs) -> Config:
        # ディレクトリからアーキテクチャを自動検出
        # 対応するConfigサブクラスのインスタンスを返す
```

**アーキテクチャ登録** (`exllamav3/models/architectures.py`):
```python
ARCHITECTURES = {
    "LlamaForCausalLM": {...},
    "MistralForCausalLM": {...},
    "Qwen2ForCausalLM": {...},
    # ... 全10アーキテクチャ
}
```

#### Model クラス (`exllamav3/models/model.py`)

**役割**: モデルの実行と管理

**主要機能**:
- モジュールの順序管理
- 前方伝播（forward）とプリフィル（prefill）
- デバイス間の自動分割（autosplit）
- メモリ管理

**主要メソッド**:

1. **forward**: 推論実行
   ```python
   def forward(self, input_ids: torch.Tensor, params: dict):
       x = self.prepare_inputs(input_ids, params)
       for module in self.modules:
           x = module.forward(x, params)
       return x
   ```

2. **prefill**: プロンプト事前処理（KVキャッシュ構築）
   ```python
   def prefill(self, input_ids: torch.Tensor, params: dict):
       x = self.prepare_inputs(input_ids, params)
       for idx, module in enumerate(self.modules):
           x = module.forward(x, params)
           if idx == self.last_kv_module_idx:
               break  # KVキャッシュ構築完了
   ```

3. **_load_autosplit**: 複数GPU間での自動分割ロード
   - VRAM制約を考慮
   - 動的なデバイス選択
   - OOMエラー時の自動リトライ

---

### Modules

モジュールはTransformerの構成要素です。

#### Module 基底クラス (`exllamav3/modules/module.py`)

全モジュールの基底クラス。以下の機能を提供：
- デバイス管理
- サブモジュール登録
- ロード/アンロード
- 能力（capabilities）管理

**能力フラグ**:
```python
caps = {
    "kv_cache": True,      # KVキャッシュを使用
    "logits_output": True, # ロジット出力
    "prefer_cpu": False,   # CPU実行を優先
}
```

#### Linear (`exllamav3/modules/linear.py`)

線形変換層。FP16またはEXL3量子化をサポート。

```python
class Linear(Module):
    def __init__(self, config, key, in_features, out_features, ...):
        # 量子化タイプに応じてLinearFP16またはLinearEXL3を選択
```

#### Attention (`exllamav3/modules/attn.py`)

**複数のアテンションモード**:

1. **flash_attn**: FlashAttention（ページドキャッシュ）
   - ページテーブル管理
   - 高速KVキャッシュ更新
   - メモリ効率的

2. **flash_attn_nc**: FlashAttention（キャッシュなし）
   - バッチ推論用
   - プリフィルのみ

3. **sdpa_nc**: PyTorch SDPA（キャッシュなし）
   - フォールバックモード

**主要機能**:
```python
class Attention(Module):
    def __init__(self, config, key, ...):
        self.q_proj = Linear(...)  # Query投影
        self.k_proj = Linear(...)  # Key投影
        self.v_proj = Linear(...)  # Value投影
        self.o_proj = Linear(...)  # Output投影
        self.rope = RoPE(...)      # Rotary Position Embedding

    def forward(self, x, params):
        # Q, K, V計算
        # RoPE適用
        # FlashAttention実行
        # Output投影
```

**RoPE統合**:
- Dynamic NTK scaling
- YaRN scaling
- Long rope factors

#### MLP/GatedMLP (`exllamav3/modules/mlp.py`)

フィードフォワードネットワーク。

**GatedMLP** (SwiGLUなど):
```python
class GatedMLP(Module):
    def forward(self, x, params):
        gate = self.gates.forward(x, params)  # ゲート値
        up = self.ups.forward(x, params)      # Up投影
        y = F.silu(gate) * up                 # ゲート適用
        down = self.downs.forward(y, params)  # Down投影
        return down
```

#### TransformerBlock (`exllamav3/modules/transformer.py`)

標準的なTransformerデコーダブロック。

```python
class TransformerBlock(Module):
    def forward(self, x, params):
        # アテンション
        if self.attn:
            y = self.attn_norm.forward(x, params)
            y = self.attn.forward(y, params)
            if params.get("prefill"): return x
            x = x + y  # 残差接続

        # MLP
        if self.mlp:
            y = self.mlp_norm.forward(x, params)
            y = self.mlp.forward(y, params)
            x = x + y  # 残差接続

        return x
```

#### 正規化層

- **RMSNorm** (`rmsnorm.py`): Root Mean Square Normalization
- **LayerNorm** (`layernorm.py`): 標準Layer Normalization

#### Embedding (`exllamav3/modules/embedding.py`)

トークン埋め込み層。

---

### Generator

**ファイル**: `exllamav3/generator/generator.py`

Generatorは推論エンジンの中核です。

#### 主要機能

1. **ジョブキュー管理**
   - `pending_jobs`: 待機中のジョブ
   - `active_jobs`: 実行中のジョブ
   - 動的優先度管理

2. **ページドメモリ管理**
   - `PageTable`: KVキャッシュのページ管理
   - Copy-on-write セマンティクス
   - 自動デフラグメンテーション

3. **バッチング**
   - 動的バッチサイズ調整
   - チャンキング（`max_chunk_size`）
   - VRAM制約の考慮

4. **投機的デコーディング**
   - ドラフトモデル統合
   - マルチトークン検証
   - 受理/拒否統計

#### クラス構造

```python
class Generator:
    def __init__(
        self,
        model: Model,
        cache: Cache,
        tokenizer: Tokenizer,
        max_batch_size: int = 256,
        max_chunk_size: int = 2048,
        max_q_size: int = 8,
        draft_model: Model | None = None,
        num_draft_tokens: int = 4,
        show_visualizer: bool = False,
    ):
        self.model = model
        self.cache = cache
        self.tokenizer = tokenizer
        self.pagetable = PageTable(self, cache)

        # ジョブキュー
        self.pending_jobs = []
        self.active_jobs = []

        # ドラフトモデル
        self.draft_model = draft_model
        self.num_draft_tokens = num_draft_tokens
```

#### 主要メソッド

**1. enqueue**: ジョブをキューに追加
```python
def enqueue(self, job: Job | list[Job]) -> int | list[int]:
    job.prepare_for_queue(self, self.job_serial)
    self.pending_jobs.append(job)
    return job.serial_number
```

**2. iterate**: 推論の1イテレーション
```python
def iterate(self) -> list[dict]:
    results = []

    # 新規ジョブの開始
    self.iterate_start_jobs(results)

    # プリフィル（プロンプト処理）
    for job in self.active_jobs:
        job.prefill(results)

    # 生成
    if self.draft_model:
        draft_tokens = self.iterate_draftmodel_gen(results)
        self.iterate_gen(results, draft_tokens)
    else:
        self.iterate_gen(results)

    return results
```

**3. generate**: 高レベルAPI（同期）
```python
def generate(
    self,
    prompt: str | list[str],
    max_new_tokens: int = 128,
    add_bos: bool = False,
    encode_special_tokens: bool = False,
    **kwargs
) -> str | list[str]:
    # プロンプトのトークン化
    # Jobの作成とエンキュー
    # 完了までiterate
    # テキストデコードして返す
```

**4. generate_stream**: ストリーミング生成
```python
def generate_stream(
    self,
    prompt: str | list[str],
    ...
) -> Generator:
    # Jobの作成とエンキュー
    while job.state != "finished":
        results = self.iterate()
        for result in results:
            if result["eos"]:
                return
            yield result
```

#### Job クラス (`exllamav3/generator/job.py`)

個々の生成タスクを表します。

**主要属性**:
```python
class Job:
    def __init__(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        sampler: Sampler,
        stop_conditions: list,
        token_healing: bool = False,
        banned_strings: list[str] = None,
        ...
    ):
        self.input_ids = input_ids
        self.sequences = []  # Sequenceオブジェクトのリスト
        self.sampler = sampler
        self.stop_conditions = stop_conditions
```

**Sequence**: 個別の生成シーケンス
- KVキャッシュページの管理
- トークン履歴
- ストップ条件のマッチング

**主要機能**:
- **prefill**: プロンプトの処理とKVキャッシュ構築
- **sampling**: 次トークンのサンプリング
- **stop_condition_check**: 停止条件の確認
- **banned_strings_check**: 禁止文字列の検出

---

### Cache

**ファイル**: `exllamav3/cache/cache.py`

KVキャッシュの管理システム。

#### Cache クラス

```python
class Cache:
    def __init__(
        self,
        model: Model,
        max_num_tokens: int,
        layer_type: Type[CacheLayer] = CacheLayer_fp16,
        **kwargs
    ):
        self.model = model
        self.max_num_tokens = max_num_tokens
        self.layer_type = layer_type

        # 各アテンション層にキャッシュレイヤーを作成
        self.layers = [
            layer_type(config, attn, max_num_tokens, **kwargs)
            for attn in model.get_cache_layers()
        ]
```

#### CacheLayer 実装

**1. CacheLayer_fp16** (`cache/fp16.py`):
- FP16精度のKVキャッシュ
- 高精度、高メモリ使用

```python
class CacheLayer_fp16(CacheLayer):
    def alloc(self, device):
        # K, V用のテンソルを割り当て
        # shape: (max_num_tokens, num_kv_heads, head_dim)

    def update_kv(self, cache_seqlens, block_table, k, v, length):
        # KVキャッシュの更新
        # ページドアクセス
```

**2. CacheLayer_quant** (`cache/quant.py`):
- 量子化KVキャッシュ
- メモリ効率的（2-4 bits/element）
- わずかな精度低下

#### ページドキャッシュ

**ページサイズ**: 256トークン（`PAGE_SIZE` 定数）

**PageTable** (`generator/pagetable.py`):
```python
class PageTable:
    def __init__(self, generator, cache):
        self.max_pages = cache.max_num_tokens // PAGE_SIZE
        self.pages = [CachePage(i) for i in range(self.max_pages)]
        self.free_pages = set(range(self.max_pages))

    def allocate_page(self) -> CachePage:
        # フリーリストからページを割り当て

    def free_page(self, page: CachePage):
        # ページをフリーリストに戻す

    def copy_page(self, src_page, dst_page):
        # ページ内容のコピー（COW用）
```

**CachePage**:
```python
class CachePage:
    def __init__(self, page_index: int):
        self.page_index = page_index
        self.ref_count = 0  # 参照カウント（COW用）
        self.tokens_used = 0
```

---

### Tokenizer

**ファイル**: `exllamav3/tokenizer/tokenizer.py`

HuggingFace Tokenizersのラッパー。

```python
class Tokenizer:
    def __init__(self, config: Config):
        # tokenizer.jsonの読み込み
        self.tokenizer = HFTokenizer.from_file(path)

        # 特殊トークンの設定
        self.bos_token_id = config.bos_token_id
        self.eos_token_id = config.eos_token_id
        self.pad_token_id = config.pad_token_id
```

**主要メソッド**:

1. **encode**: テキスト→トークンID
```python
def encode(
    self,
    text: str | list[str],
    add_bos: bool = False,
    add_eos: bool = False,
    encode_special_tokens: bool = False
) -> torch.Tensor:
    # HF tokenizerでエンコード
    # BOS/EOSの追加
    # torch.Tensorとして返す
```

2. **decode**: トークンID→テキスト
```python
def decode(
    self,
    ids: torch.Tensor | list[int],
    decode_special_tokens: bool = False
) -> str | list[str]:
    # デコード
    # 特殊トークンの処理
```

---

### Sampler

**ファイル**: `exllamav3/generator/sampler/`

次トークンのサンプリング戦略。

#### Sampler 基底クラス

```python
class Sampler:
    @abstractmethod
    def forward(
        self,
        logits: torch.Tensor,
        sequence_ids: torch.Tensor = None,
        ...
    ) -> torch.Tensor:
        pass
```

#### プリセットサンプラー (`presets.py`)

1. **ArgmaxSampler**: 最大確率トークンを選択
2. **GreedySampler**: 貪欲探索
3. **CategoricalSampler**: カテゴリカル分布
4. **GumbelSampler**: Gumbel-Maxトリック
5. **TopKSampler**: Top-Kサンプリング
6. **TopPSampler**: Nucleus (Top-P) サンプリング
7. **ComboSampler**: 複合サンプラー

#### CustomSampler (`custom.py`)

サンプリングステップを組み合わせるモジュラーシステム。

**サンプリングステップ (SS_*)**:
- `SS_Temperature`: 温度スケーリング
- `SS_TopK`: Top-K フィルタリング
- `SS_TopP`: Top-P (nucleus) フィルタリング
- `SS_MinP`: Min-P フィルタリング
- `SS_RepP`: 繰り返しペナルティ
- `SS_PresFreqP`: 存在/頻度ペナルティ
- `SS_Sample`: サンプリング実行
- `SS_Argmax`: 最大値選択

**例**:
```python
sampler = CustomSampler([
    SS_Temperature(1.0),
    SS_TopK(40),
    SS_TopP(0.95),
    SS_MinP(0.05),
    SS_RepP(1.1, 256),
    SS_Sample(),
])
```

#### ComboSampler（推奨）

よく使われる設定を統合したサンプラー。

```python
class ComboSampler(CustomSampler):
    def __init__(
        self,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        min_p: float = 0.0,
        rep_p: float = 1.0,
        pres_p: float = 0.0,
        freq_p: float = 0.0,
        ...
    ):
        # 適切な順序でサンプリングステップを構築
```

---

## EXL3量子化システム

**ファイル**:
- `exllamav3/modules/quant/exl3_lib/quantize.py`
- `exllamav3/modules/quant/exl3.py`
- `exllamav3/conversion/convert_model.py`

### 概要

EXL3は、QTIPベースの最新量子化フォーマットです。

**特徴**:
- 2-8 bits per weight (bpw)
- Hessian-aware 最適化
- プロシージャルコードブック
- Tail-biting trellis 構造
- メモリバウンド推論

### アルゴリズム

1. **Hadamard変換**: 重み行列を前処理
   ```python
   had_k, had_n = 128, 128
   # Hadamard行列で重みを変換
   weights_transformed = hadamard_transform(weights)
   ```

2. **タイル化**: 重みを256要素のタイルに分割
   ```python
   tiles = weights.reshape(-1, 256)
   ```

3. **Viterbiアルゴリズム**: 最適量子化の計算
   ```python
   def quantize_tiles(tiles, K):
       # Hessianベースのコスト計算
       # Viterbiパスファインディング
       # 量子化インデックスの決定
       return quantized_tiles, indices
   ```

4. **テンソルコア最適化**: 配置の再配置
   ```python
   # Tensor Core用のパーミュテーション
   perm = tensor_core_perm(device)
   weights_permuted = weights[perm]
   ```

### LinearEXL3 クラス

量子化線形層の実装。

```python
class LinearEXL3(Module):
    def __init__(self, ...):
        self.q_weight = None      # 量子化重み
        self.q_idx = None         # 量子化インデックス
        self.q_scale = None       # スケール
        self.q_perm = None        # パーミュテーション

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # カスタムGEMMカーネルの呼び出し
        return ext.gemm_exl3(x, self.q_weight, self.q_idx, ...)
```

### GEMM カーネル

**ファイル**: `exllamav3_ext/quant/exl3_gemm.cu`

高度に最適化されたGEMM実装:
- Marlin風デザイン
- Tensor Core活用
- 共有メモリ最適化
- Warp-level並列化

**性能**:
- 4bpw @ RTX 4090: ~メモリバウンド
- 効率: 80-90% of theoretical max

---

## CUDA拡張とカーネル

**ディレクトリ**: `exllamav3/exllamav3_ext/`

### 主要カーネル

#### 1. Quantization (`quant/`)

- **exl3_gemm.cu**: EXL3量子化GEMM
- **exl3_viterbi.cu**: Viterbiアルゴリズム
- **exl3_pack.cu**: テンソルパッキング

#### 2. Attention (`flash_attention`)

- FlashAttention-2統合
- ページドKVキャッシュサポート

#### 3. RoPE (`rope.cu`)

Rotary Position Embedding:
```cpp
__global__ void rope_kernel(
    float* q, float* k,
    const int* positions,
    const float* sin_cos_table,
    ...
) {
    // Rotary埋め込みの適用
    // 効率的なベクトル回転
}
```

#### 4. Normalization (`norm.cu`)

- **RMSNorm**: Root Mean Square正規化
- **LayerNorm**: レイヤー正規化

```cpp
__global__ void rmsnorm_kernel(
    const half* input,
    half* output,
    const half* weight,
    float eps,
    ...
) {
    // RMS計算
    // スケーリング
}
```

#### 5. Activation (`activation.cu`)

活性化関数:
- SiLU (Swish)
- GELU
- ReLU

#### 6. Hadamard変換 (`hadamard.cpp`)

高速Hadamard変換:
```cpp
void hadamard_transform_cpu(
    float* data,
    int size,
    int dim
) {
    // 再帰的Hadamard変換
}
```

#### 7. SafeTensors ローダー (`stloader.cpp`)

高速テンソルロード:
- メモリマッピング
- 並列ロード
- デバイス直接転送

---

## モデル変換プロセス

**スクリプト**: `convert.py`

### 変換ワークフロー

```
HuggingFace Model
       ↓
  [1. 読み込み]
       ↓
  [2. キャリブレーション]
       ↓
  [3. Hessian計算]
       ↓
  [4. ビット配分]
       ↓
  [5. 量子化]
       ↓
  [6. コンパイル]
       ↓
   EXL3 Model
```

### 使用方法

```bash
# 基本的な変換
python convert.py \
    -i /path/to/hf_model \
    -o /path/to/output \
    -w /path/to/work_dir \
    -b 4.0

# 高度なオプション
python convert.py \
    -i /path/to/hf_model \
    -o /path/to/output \
    -w /path/to/work_dir \
    -b 4.0 \
    -hb 6 \
    -cr 100 \
    -cc 2048 \
    -d 0,1,2 \
    -dr 2,2,4
```

### パラメータ

- `-i, --in_dir`: 入力モデルディレクトリ（HF形式）
- `-o, --out_dir`: 出力ディレクトリ
- `-w, --work_dir`: 作業ディレクトリ（一時ファイル）
- `-b, --bits`: ターゲットbits per weight (2.0-8.0)
- `-hb, --head_bits`: 出力層のbpw（デフォルト: 6）
- `-cr, --cal_rows`: キャリブレーションデータ行数
- `-cc, --cal_cols`: キャリブレーションデータ列数
- `-d, --devices`: 使用するGPU（例: "0,1,2"）
- `-dr, --device_ratios`: GPU分割比率（例: "2,2,4"）
- `-resume`: 中断した変換を再開

### 内部プロセス

#### 1. キャリブレーション (`calibration_data.py`)

```python
def get_default_calibration(
    tokenizer: Tokenizer,
    rows: int = 100,
    cols: int = 2048
) -> torch.Tensor:
    # 標準キャリブレーションデータの読み込み
    # - Code
    # - Technical text
    # - Wikipedia
    # - Multilingual
    # トークン化して返す
```

#### 2. Hessian計算

各レイヤーの重みの重要度を計算:
```python
# 入力アクティベーションからHessianを近似
H = X.T @ X / n_samples
```

#### 3. ビット配分 (`allocation.py`)

```python
def allocate_transformer(
    target_bits: float,
    surplus_bits: int,
    q_proj, k_proj, v_proj, o_proj,
    gate_proj, up_proj, down_proj
):
    # Hessianに基づいて各層にビットを配分
    # 重要な層により多くのビットを割り当て
```

#### 4. 量子化実行

```python
for module in model.modules:
    if isinstance(module, Linear):
        # 重みの取得
        weights = module.get_weights()

        # Hadamard変換
        weights_transformed = hadamard_transform(weights)

        # タイル化と量子化
        tiles = weights_transformed.reshape(-1, 256)
        q_tiles, q_idx = quantize_tiles(tiles, quant_args)

        # パッキング
        q_weight = pack_exl3(q_tiles, q_idx)

        # 保存
        module.set_quantized(q_weight, q_idx, ...)
```

#### 5. コンパイル (`compile.py`)

```python
def compile_model(args):
    # 量子化テンソルの収集
    # SafeTensorsファイルの作成
    # config.jsonのコピー
    # メタデータの追加
```

### 出力ファイル構造

```
output_dir/
├── config.json              # モデル設定
├── quantization_config.json # 量子化設定
├── model-00001.safetensors  # 量子化重み（シャード1）
├── model-00002.safetensors  # 量子化重み（シャード2）
├── ...
└── model.safetensors.index.json  # テンソルインデックス
```

---

## 使用例とワークフロー

### 基本的な推論

```python
from exllamav3 import model_init, Generator
from exllamav3.generator.sampler import ComboSampler

# モデル読み込み
model, config, cache, tokenizer = model_init.init(
    model_dir="/path/to/exl3_model",
    max_seq_len=4096,
)

# Generator作成
generator = Generator(
    model=model,
    cache=cache,
    tokenizer=tokenizer,
)

# サンプラー設定
sampler = ComboSampler(
    temperature=0.8,
    top_k=40,
    top_p=0.95,
)

# 生成
output = generator.generate(
    prompt="Once upon a time",
    max_new_tokens=200,
    sampler=sampler,
)
print(output)
```

### ストリーミング生成

```python
for result in generator.generate_stream(
    prompt="Explain quantum computing",
    max_new_tokens=500,
    sampler=sampler,
):
    if result["stage"] == "streaming":
        print(result["text"], end="", flush=True)
```

### バッチ生成

```python
prompts = [
    "What is AI?",
    "Explain machine learning",
    "Define neural networks",
]

outputs = generator.generate(
    prompt=prompts,
    max_new_tokens=100,
    sampler=sampler,
)

for prompt, output in zip(prompts, outputs):
    print(f"Q: {prompt}")
    print(f"A: {output}\n")
```

### 動的ジョブ管理

```python
from exllamav3 import Job

# 複数ジョブの作成
jobs = []
for prompt in prompts:
    ids = tokenizer.encode(prompt)
    job = Job(
        input_ids=ids,
        max_new_tokens=100,
        sampler=sampler,
    )
    jobs.append(job)

# エンキュー
serials = generator.enqueue(jobs)

# 非同期処理
while generator.num_remaining_jobs() > 0:
    results = generator.iterate()

    for result in results:
        if result["eos"]:
            print(f"Job {result['serial']} complete:")
            print(result["full_completion"])
```

### チャットボット実装

```python
from exllamav3.examples.chat_templates import prompt_formats

# プロンプトフォーマット
format = prompt_formats["llama3"]("User", "Assistant")
system_prompt = "You are a helpful assistant."

context = []
while True:
    # ユーザー入力
    user_input = input("User: ")
    context.append((user_input, None))

    # コンテキストのフォーマット
    formatted = format.format(system_prompt, context)

    # 生成
    response = ""
    for result in generator.generate_stream(
        prompt=formatted,
        max_new_tokens=500,
        sampler=sampler,
        stop_conditions=format.stop_conditions(tokenizer),
    ):
        if result["stage"] == "streaming":
            print(result["text"], end="", flush=True)
            response += result["text"]

    print()
    context[-1] = (user_input, response)
```

### 投機的デコーディング

```python
# ドラフトモデルの読み込み
draft_model, _, draft_cache, _ = model_init.init(
    model_dir="/path/to/small_model",
    max_seq_len=4096,
)

# Generator作成（ドラフトモデル付き）
generator = Generator(
    model=model,
    cache=cache,
    tokenizer=tokenizer,
    draft_model=draft_model,
    draft_cache=draft_cache,
    num_draft_tokens=4,  # 4トークン先読み
)

# 通常通り使用（自動的に高速化）
output = generator.generate(
    prompt="Write a story",
    max_new_tokens=500,
)
```

---

## パフォーマンス最適化

### メモリ最適化

#### 1. 量子化KVキャッシュ

```python
from exllamav3.cache import CacheLayer_quant

cache = Cache(
    model=model,
    max_num_tokens=65536,
    layer_type=CacheLayer_quant,
    k_bits=4,
    v_bits=4,
)
```

**メモリ削減**: ~75%（FP16比）

#### 2. キャッシュサイズ調整

```python
# コンテキスト長に基づいて調整
max_tokens = batch_size * context_length
cache = Cache(model, max_num_tokens=max_tokens)
```

#### 3. 低ビット量子化

```bash
# 2.5 bpwで量子化
python convert.py -i model -o output -w work -b 2.5
```

### 速度最適化

#### 1. バッチサイズ調整

```python
generator = Generator(
    model=model,
    cache=cache,
    tokenizer=tokenizer,
    max_batch_size=256,  # 大きいほど高スループット
)
```

#### 2. チャンクサイズ調整

```python
generator = Generator(
    model=model,
    cache=cache,
    tokenizer=tokenizer,
    max_chunk_size=2048,  # プリフィル速度
)
```

#### 3. FlashAttention最適化

FlashAttention-2が自動的に使用されます。最適な性能のため:
- コンテキスト長を256の倍数に
- バッチサイズを2の累乗に

#### 4. マルチGPU推論

```python
model, config, cache, tokenizer = model_init.init(
    model_dir="/path/to/model",
    max_seq_len=4096,
    gpu_split="17,24",  # GPU 0: 17GB, GPU 1: 24GB
)
```

### プロファイリング

```python
# ビジュアライザーを有効化
generator = Generator(
    model=model,
    cache=cache,
    tokenizer=tokenizer,
    show_visualizer=True,  # キャッシュ使用状況を可視化
)
```

### ベンチマーク

**典型的な性能** (RTX 4090, Llama-3-8B, 4bpw):
- プリフィル: ~100,000 tokens/sec
- 生成: ~100 tokens/sec（バッチサイズ1）
- 生成: ~1,000 tokens/sec（バッチサイズ16）

---

## まとめ

ExLlamaV3は、最新の量子化技術とシステム最適化を組み合わせた、高性能LLM推論エンジンです。

### 主な強み

1. **EXL3量子化**: QTIPベースの高品質量子化
2. **効率的なメモリ管理**: ページドKVキャッシュ
3. **柔軟なバッチング**: 動的ジョブ管理
4. **高速カーネル**: カスタムCUDA実装
5. **モジュラー設計**: 拡張しやすいアーキテクチャ

### 今後の開発予定

- ROCmサポート（AMD GPU）
- テンソル並列推論
- マルチモーダルサポート
- LoRAサポート
- 制約付きサンプリング（JSON文法など）
- さらなる最適化

### リファレンス

- GitHub: https://github.com/turboderp/exllamav3
- QTIP論文: https://arxiv.org/abs/2406.11235
- FlashAttention: https://github.com/Dao-AILab/flash-attention

---

**最終更新**: 2025-11-06
**バージョン**: ExLlamaV3 Early Preview
