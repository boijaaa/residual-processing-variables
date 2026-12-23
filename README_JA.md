# Residual Processing Variables — 残余処理変数

複数の射影テキスト（ProjectionText）の差異・接着不全・残余などを9変数で比較する研究用プロトタイプです。

| 変数 | 内容 |
|---|---|
| D | 差異強度 |
| G | 接着不全 |
| R | 残余・欠落 |
| S | 特異性 |
| C | 制約圧 |
| P | 自己保存圧 |
| L | 抽象度の移動 |
| K | 領域横断的接続性 |
| T | 射影間の持続性 |

文字 n-gram TF-IDF、コサイン類似度、閾値グラフ、語彙辞書等を利用し、各変数を0〜1の値で出力します。D・G・R・Sの総合処理優先度への重みは合計75%です。射影は最低2件必要です。原文がない場合、Rは説明付きの0となります。スコアは観測可能なテキストに基づくヒューリスティックな代理指標です。

## 実行方法

```sh
python -m pip install -e ".[test]"
rpv examples/input.json -o result.json
python -m pytest
```

元のPythonコード6ファイルを復元し、パッケージ設定・説明・実行例・CIを追加しました。日本語トークン分割と語彙照合はv0.2.0とv0.2.1で改訂しています([CHANGELOG.md](CHANGELOG.md)を参照)。ライセンスはMITです([LICENSE](LICENSE)を参照)。

## 関連リポジトリ

- [Structural-Intervention-Engine](https://github.com/boijaaa/Structural-Intervention-Engine)（SIE）：手で書いた因果グラフで「次に何を変えるか」を探す
