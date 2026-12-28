# Myrmex

既存の小型言語モデルに対する後付け重み圧縮と、圧縮による個体差を利用したモデル間協調の研究。

本リポジトリは実験記録を整理するための研究リポジトリです。R1–R11（圧縮）の結果をまとめ、R12以降（モデル個体間の協調）を別の検証として扱います。

## R11までの到達点

対象は Qwen3.5-2B-Base のテキスト重み（BF16 3,763,655,360 B、1,881,827,680 パラメータ）。全INT4＋低ランク補正の980,415,859 B版は、元の重み容量から約73.95%削減し、同一評価位置のmain PPLが12.2989から14.7460、tail PPLが10.5371から12.4812になった（受領JSON・系列別集計・算術検算済み）。

R11で定めたmain PPLの悪化20%以内を満たしたが、生成終了率などには劣化が残る。R11の評価は圧縮パックからBF16へ復元したモデルで行われ、圧縮形式の直接推論・実メモリ節約・高速化は未検証。全体1.5–2 bpwでの実用品質維持も未達。

- [R1–R11 研究記録・実験結果・失敗と限界](docs/compression-r1-r11.md)
- [全テキスト重みの容量・評価表（CSV）](results/full-text-comparison.csv)
- [R11 分野別評価（CSV）](results/r11-by-domain.csv)
- [添付成果物の照合状況・再現性](docs/evidence.md)
- [関連研究とR12への引き継ぎ](docs/related-work-and-r12.md)
- [集計表の算術検算](tools/check_results.py)

## Myrmex v0.1 の検証状況

研究・開発 Makoto Seno

以下は実験担当からの報告値。R11までの集計と検証範囲が異なる。配布用の重みと実行コードはこのブランチに含まれない。R19の圧縮コアは汎用補正と4種の専門補正を含めて835,806,829 B。下記の常駐重みはR20で別途計測した。

- R12–R15では個体ごとに正解する位置が異なった。単一推論の自動選択で最良の固定個体を上回る効果は確認できなかった。
- R16での専門補正単独の評価を経て、R17–R18では汎用補正を残して専門補正を補間した。未知文書で次トークン正答率が0.281ポイント改善した一方、768件の生成評価では制約遵守と分野別品質の改善を確定できなかった。人手評価は未実施。
- R19–R20では手動選択式の4種の専門補正とINT3/INT4直接推論を試作した。常駐重みは826,489,536 B、復元版は3,763,655,360 B。総VRAMとは異なる。デコードはそれぞれ19.8、27.7 token/sで、直接推論の方が遅かった。

### 位置情報に関する訂正

R20.1の監査でR19の復元CLIにおけるRoPE初期化不良が判明した。R19の当該生成・評価とR20のattempt2旧基準値は使用しない。監査報告ではR20の最終比較とR19のGGUFは影響範囲外。修正版の再検証（R20.2）と高速化試験（R21）は結果待ち。

## English abstract

Myrmex studies mixed-precision compression of Qwen3.5-2B-Base text weights and interchangeable low-rank corrections. The packed prototype reduced resident weight bytes by 78% with slower decoding than BF16 reconstruction. Generation quality gains remain unconfirmed. Corrected CLI validation is pending.
