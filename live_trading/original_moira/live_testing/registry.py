from zoneinfo import ZoneInfo

NY = ZoneInfo('America/New_York')
TICKERS = ('NVDA','GOOG','META','MSFT','JPM','AMZN','AAPL','AMD','WMT','TSLA')
MODEL_IDS = ('codex','finmem','moira')
BACKBONES = {name: 'gpt-5.3-codex' if name == 'codex' else 'gpt-4.1-mini' for name in MODEL_IDS}
