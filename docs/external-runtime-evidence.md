# A23 外部 Runtime / IDE の採否記録

2026-12-03。AGENTIaC の基準は `ef904e4`。PoC を実行した環境は Linux x86_64。一時 HOME、製品ごとの作業ディレクトリ、ネットワーク名前空間を使用し、接続先は Unix ソケットまたは同じ名前空間の loopback に限定した。起動した子プロセスは `sleep` と固定文字列を扱う試験プログラム。実リポジトリ、推論サービス、認証情報、個人のセッションを入力に使わなかった。

## 固定した配布物

| 候補 | ソースの固定点 | ライセンス | 実行した配布物 |
|---|---|---|---|
| Herdr Core | v0.1.23 · `d21484342a1431b018f41e753b328ad049983649` | Apache-2.0。配布物にサードパーティ通知を同梱 | Linux x86_64 の配布アーカイブ。SHA-256 `c2779a183d8dae5183e08a3492b7fcb24e95d5da26386428365a884a9c02066d` |
| Paseo | v0.18.2 · `7762ce06398a365a31befd507da9319d0175b6b6` | Apache-2.0。サードパーティ部分は各ライセンス | npm `@getpaseo/cli@0.18.2` と `@getpaseo/server@0.18.2`。Node 24.22.0。隔離環境の npm lock SHA-256 `db3acebf4c0d7ac6d45209d99fd0b087fb5f73d4cabe1f4f0820e36663252df6` |
| Orca | v1.4.287 · `2b532cbb78828706c43415fb5052adddca152c19` | リポジトリの LICENSE は MIT | Linux x64 の headless server。SHA-256 `a3a0240109ff4d968b5916eb83ae33b7bac2922179357e68fcfe3556b6ab1e15` |

Paseo の npm integrity は CLI が `sha512-cf2NwxOtQuSkIeGahims4xc1062+/f1hhMB/yo+q1KTQt9c41aGeosRqVwyr4dz0nCBCWElw0HdggmgEMWzhjA==`、server が `sha512-9IdffL4vBkPSgVuyT0FmQFt9sGjB5oLIvwOVt6wqSVS3h4r1A4Hli/KtFPMYQx5EyHsXtqjhHuPD2x1ldU0TkQ==`。上流タグと実行した配布物は個別に固定した。ソースから同じバイナリが生成されることは未検証。arm64、macOS、Windows での起動も未検証。

配布元と固定ソースを参照した。[Herdr Core manifest](https://releases.herdr.dev/core/0.1.23/manifest.json) · [Herdr Core LICENSE](https://github.com/herdrdev/herdr-core/blob/d21484342a1431b018f41e753b328ad049983649/LICENSE) · [Paseo v0.18.2](https://github.com/getpaseo/paseo/tree/7762ce06398a365a31befd507da9319d0175b6b6) · [Paseo LICENSE](https://github.com/getpaseo/paseo/blob/7762ce06398a365a31befd507da9319d0175b6b6/LICENSE) · [Orca v1.4.287](https://github.com/stablyai/orca/releases/tag/v1.4.287) · [Orca LICENSE](https://github.com/stablyai/orca/blob/2b532cbb78828706c43415fb5052adddca152c19/LICENSE)

## 操作結果

| 検証項目 | Herdr Core | Paseo | Orca |
|---|---|---|---|
| ローカル接続と認証 | `HC_SOCKET` から接続。ソケットは 0775。0700 の親ディレクトリで OS のユーザー境界を作る。上流仕様は個別の API 認証やクライアント権限を設けていない | 0700 の専用 HOME 内に Unix ソケットを作り接続。ソケットは 0775。設定と環境の両方で hosted relay を無効化。パスワード認証と別 UID からの接続は未検証 | loopback の headless server と専用プロファイルを使用。pairing を無効化し、ローカル CLI の status で runtime ID を確認。別 UID・端末からの認証は未検証 |
| 起動と再送 | 名前の異なる dummy を2回起動し、それぞれの端末 ID と PID を取得。同じ live 名の再送は `name_taken`。再送で元の起動証明を取得する契約は未検証 | 端末を2つ作成し、各端末で dummy を起動して PID を確認。作成リクエストの再送保証は未検証 | dummy を2つ起動し、handle と incarnation ID を取得。CLI の端末作成に対する再送保証は未検証 |
| Inspect と再接続 | 別 CLI から同じ ID と PID を取得。端末への同時 attach も成立 | 別 CLI から2端末を再取得。daemon の停止・起動後は旧 ID が一覧から消えた。停止を挟んだ再起動で PID の連続性は確認できなかった | 別 CLI 呼び出しで同じ handle と incarnation ID を取得。daemon 再起動をまたぐ継承は未検証 |
| 停止と古い ID | `kill` 後に `finished` と `killed` を確認し、停止済み ID への入力は拒否された | `terminal kill` で2端末が消え、名前空間内の dummy が終了。古い ID への入力は `TERMINAL_NOT_FOUND` | `terminal close` が `ptyKilled: true` を返し、再取得時は接続・書き込み不可。旧 handle への入力は `terminal_not_writable`。workspace の一括 close も確認 |
| Attach の操作権限 | 2クライアントを同時に attach し、同じ子プロセスが両方の入力を受け取った。単一の writer を強制する境界として不合格 | 独立した2つの CLI 接続から同じ端末に入力し、両方の副作用を確認。CLI 経由の操作に単一 writer の保証はない。SDK の対話 attach は未検証 | ローカル CLI の端末入力を使用。同じ端末に対して独立した2つの CLI 入力が両方届いた。GUI の attach と fencing は未検証 |
| イベント欠落 | 切断前のイベントは seq 5、再接続時の snapshot は seq 6、次のイベントは seq 7。欠落中の変更は snapshot に反映された。欠落したイベント自体の再送は観測されなかった | 再接続後の capture で、切断中に出した試験マーカーを回収。構造化された操作イベントの欠落検知と cursor 再送は未検証 | 端末一覧から現状を再取得。構造化された端末イベントの cursor 再送は未検証 |
| AGENTIaC CLI と成果物参照 | 対象外 | 対象外 | Orca の端末から AGENTIaC の `run submit`、`run show`、`run events` を実行。隔離 SQLite を使用し、実行だけ代替処理に置き換えて `artifact_ref` を参照できた。Orca 自身の `artifacts list` は headless 版で `sharing_unavailable_on_host` |

Herdr のローカル認証境界、Paseo の relay・接続構成、Orca の端末ハンドルと headless の成果物制約を、各固定版の資料で確認した。[Herdr security](https://github.com/herdrdev/herdr-core/blob/d21484342a1431b018f41e753b328ad049983649/docs/security.md) · [Paseo architecture](https://github.com/getpaseo/paseo/blob/7762ce06398a365a31befd507da9319d0175b6b6/docs/architecture.md) · [Orca CLI](https://github.com/stablyai/orca/blob/2b532cbb78828706c43415fb5052adddca152c19/skill-guides/orca-cli.md)

## 採否

- Herdr Core と Paseo は managed Runtime として採用を見送る。起動・停止・現状取得は実証できた。操作権限の排他、同一リクエスト再送の照合、欠落イベントの再取得は AGENTIaC の既存境界が必要。
- Orca は既存 CLI を使う任意の操作者 UI の候補に留める。正本は AGENTIaC の台帳と成果物 pin。端末が切れた場合は AGENTIaC の CLI から run ID を参照し、古い terminal handle を作業の再開に使わない。
- 採用を再検討する条件は、隔離された対象プラットフォーム上での起動キー再送、process identity と停止証明、単一 writer、切断後の cursor 照合を実証できること。PTY の表示、capture、snapshot は構造化済みの操作証明として使わない。remote execution と MCP は別途審査する。

## 確認手順

- 各固定配布物の `--help` と Paseo の依存 lock をレビュー用に保存した。Herdr は `run --bg`、`get --json`、`attach`、`events --json`、`kill` を使った。Paseo は `daemon start`、`terminal create`、`send-keys`、`ls`、`capture`、`kill` を使った。Orca は `serve --bind 127.0.0.1 --refuse-public --no-pairing`、`repo add`、`status`、`terminal create/list/show/send/close` を使った。実験の保存対象はヘルプと構造化された結果に限り、端末 transcript はレビューに含めていない。
