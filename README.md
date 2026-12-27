# Myrmex

既存の小型言語モデルに対する後付け重み圧縮と、圧縮による個体差を利用したモデル間協調の研究。

本リポジトリは実験記録を整理するための研究リポジトリです。R1–R11（圧縮）の結果をまとめ、R12以降（モデル個体間の協調）を別の検証として扱います。

## R11までの到達点

対象は Qwen3.5-2B-Base のテキスト重み（BF16 3,763,655,360 B、1,881,827,680 パラメータ）。全INT4＋低ランク補正の980,415,859 B版は、元の重み容量から約73.95%削減し、同一評価位置のmain PPLが12.2989から14.7460、tail PPLが10.5371から12.4812になった（受領JSON・系列別集計・算術検算済み）。

R11で定めたmain PPLの悪化20%以内を満たしたが、生成終了率などには劣化が残る。評価は圧縮パックからBF16へ復元したモデルで行われ、圧縮形式の直接推論・実メモリ節約・高速化は未検証。全体1.5–2 bpwでの実用品質維持も未達。

- [R1–R11 研究記録・実験結果・失敗と限界](docs/compression-r1-r11.md)
- [全テキスト重みの容量・評価表（CSV）](results/full-text-comparison.csv)
- [R11 分野別評価（CSV）](results/r11-by-domain.csv)
- [添付成果物の照合状況・再現性](docs/evidence.md)
- [関連研究とR12への引き継ぎ](docs/related-work-and-r12.md)
- [集計表の算術検算](tools/check_results.py)

**Status:** Research record; received artifact hashes and reported metrics checked. R12 / MoCRE / model releases are future work. No model weights or full inference runtime are distributed here yet.

## English abstract

Myrmex investigates post-hoc weight compression and low-rank correction of pretrained language models, followed by a planned study of cooperation among compressed variants. On Qwen3.5-2B-Base, a representative-matrix study showed that preserving local output SQNR alone does not ensure model-level quality. Full-text-weight experiments later identified a mixed-precision capacity–quality tradeoff and a 980 MB INT4-plus-correction checkpoint meeting a limited perplexity criterion. Reported quality is measured after BF16 reconstruction. Direct packed inference, independent task accuracy, and collaborative model behavior remain unverified.
