# 4-الف) ابتدا یک چک صحت سریع بگیرید
python - <<"PY"
import sqlite3
con = sqlite3.connect("data/db/legal_assistant.db")
print("integrity:", con.execute("PRAGMA integrity_check").fetchone()[0])
PY

# 4-ب) اگر integrity «ok» نیست، تلاش برای ترمیم
python -m scripts.repair_db --in data/db/legal_assistant.db --out data/db/legal_assistant_fixed.db
# سپس مسیر DB را در .env موقتاً به fixed اشاره دهید یا فایل fixed را جایگزین کنید.

# 4-ج) سپس ایندکس FTS را بسازید (روی DB سالم)
python -m scripts.build_keyword_index --db data/db/legal_assistant.db

# 4-د) اگر ترمیم ممکن نبود، از JSONها DB را بازسازی کنید
python -m scripts.rebuild_db_from_json --docs data/processed/documents.json --chunks data/processed/chunks.json --out data/db/legal_assistant.db
# و مجدداً ایندکس FTS را بسازید
python -m scripts.build_keyword_index --db data/db/legal_assistant.db