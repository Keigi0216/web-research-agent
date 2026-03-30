# Webリサーチエージェント

URLを渡すと日本語で自動要約してくれるAIエージェントです。

## できること

- WebページのURLを入力するだけで内容を要約
- 概要と重要ポイントを整理して出力
- 日本語で結果を返す

## 活用例

- ニュース記事を素早く把握したい
- 競合他社のWebサイトを調査したい
- 英語のページを日本語で理解したい

## 使用技術

- Python 3.11
- LangGraph（AIエージェントフレームワーク）
- Groq API（LLM）
- BeautifulSoup4（Webスクレイピング）

## セットアップ

### 1. パッケージのインストール
```bash
pip install -r requirements.txt
```

### 2. APIキーの設定
`.env` ファイルを作成して以下を記述：
```
GROQ_API_KEY=your_api_key_here
```

Groqのアカウントは [groq.com](https://groq.com) で無料で作成できます。

### 3. 実行
```bash
python main.py
```

## 実行例
```
要約したいURLを入力してください：https://www.example.com

## 概要
このページは...

## ポイント
- ...
- ...
```

## カスタマイズ

`main.py` の SystemMessage を変更することで、要約の形式や言語を自由に変更できます。