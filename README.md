# Manual SLAM

手動でのSLAM（Simultaneous Localization and Mapping）ツール群。
LiDARスキャンデータを手動で位置合わせし、ループクロージャを設定してグラフ最適化を行う。

## ワークフロー

```
1. main.py          : 手動でフレームを位置合わせ → slam_poses_manual.json
2. loop_closure.py  : ループ拘束を設定 → loop_constraints.json
3. compute_constraints.py : 拘束と共分散を計算 → constraints_with_cov.json
4. optimize_g2o.py  : グラフ最適化 → slam_poses_g2o.json
5. visualize_poses.py : 結果を可視化 → poses_comparison.png
```

## ファイル構成

### スクリプト

| ファイル | 説明 |
|---------|------|
| `main.py` | 手動SLAMのメインUI。フレームを逐次的に位置合わせしてキーフレームを選択 |
| `loop_closure.py` | ループクロージャ設定UI。2つのキーフレーム間の相対姿勢を手動で設定 |
| `compute_constraints.py` | キーフレーム間の拘束を計算。ICP風の解析的ヤコビアンで共分散を推定 |
| `optimize_g2o.py` | g2oライブラリによるポーズグラフ最適化 |
| `visualize_poses.py` | 結果の可視化（PNG画像出力） |

### データファイル

| ファイル | 説明 |
|---------|------|
| `slam_poses_manual.json` | 手動位置合わせの結果（入力） |
| `loop_constraints.json` | 手動設定したループ拘束（入力） |
| `constraints_with_cov.json` | 計算された拘束と共分散 |
| `slam_poses_g2o.json` | 最終的な最適化結果 |

## 使い方

### 1. 手動位置合わせ (main.py)

```bash
uv run python main.py --data /path/to/all_frames.json
```

**操作:**
- `n/p` : 次/前のフレーム
- `←→↑↓` : フレームを移動
- `r/R` : 回転（時計回り/反時計回り）
- `Enter` : 位置を確定（キーフレーム化）
- `Shift+矢印` : ビューをパン
- `+/-` : ズームイン/アウト
- `s` : 保存
- `q` : 終了

### 2. ループクロージャ設定 (loop_closure.py)

```bash
uv run python loop_closure.py
```

**操作:**
- `n/p` : 次/前のキーフレーム
- `Enter` : キーフレーム1を選択 → キーフレーム2を選択 → 調整モード
- `←→↑↓` : KF2を移動（調整モード）
- `r/R` : KF2を回転（調整モード）
- `Enter` : 相対姿勢を確定
- `Escape` : キャンセル
- `q` : 保存して終了

### 3. 拘束計算 (compute_constraints.py)

```bash
uv run python compute_constraints.py --sigma 0.05 --skip 2
```

**オプション:**
- `--sigma` : ガウシアンの標準偏差（デフォルト: 0.05m）
- `--skip` : キーフレームスキップ数（1=連続のみ、2=k→k+2も追加）

**出力:**
- 連続キーフレーム間の拘束（skip-1, skip-2）
- ループクロージャ拘束
- 各拘束の共分散行列（ICP風の解析的ヤコビアンから推定）

### 4. グラフ最適化 (optimize_g2o.py)

```bash
uv run python optimize_g2o.py --iterations 100
```

**処理:**
- g2oのLevenberg-Marquardt法で最適化
- キーフレーム姿勢を最適化
- 非キーフレームは補間で計算

### 5. 可視化 (visualize_poses.py)

```bash
uv run python visualize_poses.py --compare
```

## データフォーマット

### slam_poses_*.json

```json
[
  {
    "x": 0.0,
    "y": 0.0,
    "theta": 0.0,
    "confirmed": true
  },
  ...
]
```

- `x`, `y` : 位置 [m]
- `theta` : 向き [rad]
- `confirmed` : キーフレームかどうか

### loop_constraints.json

```json
[
  {
    "kf1_frame_idx": 0,
    "kf2_frame_idx": 184,
    "relative_pose": {
      "x": -0.18,
      "y": -0.06,
      "theta": -0.25
    }
  }
]
```

### constraints_with_cov.json

```json
{
  "sigma": 0.05,
  "max_skip": 2,
  "keyframe_indices": [0, 20, 29, ...],
  "constraints": [
    {
      "type": "sequential_skip1",
      "frame_i": 0,
      "frame_j": 20,
      "relative_pose": {"x": ..., "y": ..., "theta": ...},
      "covariance": [[...], [...], [...]],
      "information": [[...], [...], [...]],
      "n_correspondences": 182,
      "mean_error": 0.069
    },
    ...
  ]
}
```

## 依存関係

```
numpy
matplotlib
scipy
g2opy
```

インストール:
```bash
uv add numpy matplotlib scipy g2opy
```

## アルゴリズム

### 共分散推定

ICP風のpoint-to-pointマッチングで情報行列を計算:

```
H = (1/σ²) * Σ J_i^T J_i
```

ここで `J_i` は変換された点の姿勢に対するヤコビアン。

### グラフ最適化

g2oによるポーズグラフ最適化:
- 頂点: キーフレーム姿勢 (SE2)
- エッジ: 相対姿勢拘束（情報行列付き）
- 最適化: Levenberg-Marquardt法
