"""
extract_descriptions.py — извлекает описания объявлений domclick из data/*.xlsx
в SQLite-базу, удобную для загрузки документов в Haystack RAG.

Каждое объявление становится документом: текст описания + метаданные
(id, адрес, метро, комнаты, площадь, этаж, цена, ссылка).

Запуск:
    python extract_descriptions.py
    python extract_descriptions.py --data-dir data --db features/listings.db
"""

import argparse
import glob
import os
import re
import sqlite3
import sys
from datetime import datetime

import pandas as pd

# Заголовки колонок Instant Data Scraper (одинаковые во всех выгрузках domclick)
ID_HEADER = "sNO6x href"
DESCRIPTION_HEADER = "s7NDB"
ROOMS_HEADER = "s6KKu"
AREA_HEADER = "s6KKu 2"
FLOOR_HEADER = "s6KKu 3"
ADDRESS_HEADER = "sS4xs"
METRO_HEADER = "sgzUn"
PRICE_HEADER = "s5oAg"

DEFAULT_DB_PATH = "features/listings.db"


def find_column_by_header(df: pd.DataFrame, header: str) -> int | None:
    """Ищет индекс колонки по имени заголовка в первой строке."""
    names = [str(v).strip().lower() for v in df.iloc[0].tolist()] if len(df) else []
    for idx, name in enumerate(names):
        if name == header.lower():
            return idx
    return None


def find_description_column(df: pd.DataFrame) -> int | None:
    """Ищет колонку с длинными текстами описаний (запасной вариант, если нет заголовка)."""
    best_idx, best_len = None, 0
    for col_idx in df.columns:
        values = df.iloc[1:, col_idx].dropna().astype(str)
        if values.empty:
            continue
        mean_len = values.str.len().mean()
        # Описания — самый длинный текст в выгрузке, ссылки/цены/площади короче
        if mean_len > best_len and mean_len >= 100 and not values.str.startswith("http").all():
            best_idx, best_len = col_idx, mean_len
    return best_idx


def extract_id_from_url(text: str) -> str | None:
    m = re.search(r"/card/[a-z_]+__(\d+)", text)
    return m.group(1) if m else None


def parse_rooms(text: str) -> int | None:
    text = str(text)
    m = re.search(r"(\d+)\s*-\s*комн", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    if re.search(r"студи", text, re.IGNORECASE):
        return 0
    return None


def parse_area(text: str) -> float | None:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*м", str(text))
    return float(m.group(1).replace(",", ".")) if m else None


def parse_floor(text: str) -> tuple[int | None, int | None]:
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(text))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def parse_price(text: str) -> int | None:
    digits = re.sub(r"[^\d]", "", str(text))
    return int(digits) if digits else None


def clean_description(text: str) -> str:
    """Убирает литералы \\n из ячеек Excel и лишние пробелы."""
    text = str(text).replace("\\n", "\n").replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def resolve_column(df: pd.DataFrame, header: str) -> int | None:
    return find_column_by_header(df, header)


def extract_listings_from_file(path: str) -> list[dict]:
    """Читает один Excel-файл и возвращает объявления с описаниями."""
    df = pd.read_excel(path, header=None, dtype=str).fillna("")
    if df.empty:
        return []

    id_col = resolve_column(df, ID_HEADER)
    desc_col = resolve_column(df, DESCRIPTION_HEADER)
    if desc_col is None:
        desc_col = find_description_column(df)
    if id_col is None:
        # Запасной вариант: колонка, где встречаются ссылки на card
        for col_idx in df.columns:
            if df.iloc[1:, col_idx].astype(str).str.contains(r"/card/[a-z_]+__\d+").any():
                id_col = col_idx
                break
    if id_col is None or desc_col is None:
        print(f"  ⚠ в {os.path.basename(path)} не найдены колонки id/описания")
        return []

    meta_cols = {
        "rooms": resolve_column(df, ROOMS_HEADER),
        "area": resolve_column(df, AREA_HEADER),
        "floor": resolve_column(df, FLOOR_HEADER),
        "address": resolve_column(df, ADDRESS_HEADER),
        "metro": resolve_column(df, METRO_HEADER),
        "price": resolve_column(df, PRICE_HEADER),
    }

    def cell(row, name: str) -> str:
        idx = meta_cols[name]
        return str(row.iloc[idx]).strip() if idx is not None else ""

    listings = []
    for _, row in df.iloc[1:].iterrows():
        url = str(row.iloc[id_col]).strip()
        listing_id = extract_id_from_url(url)
        description = clean_description(row.iloc[desc_col])
        if listing_id is None or not description:
            continue

        floor, total_floors = parse_floor(cell(row, "floor"))
        listings.append({
            "id": listing_id,
            "url": url,
            "description": description,
            "rooms": parse_rooms(cell(row, "rooms")),
            "area": parse_area(cell(row, "area")),
            "floor": floor,
            "total_floors": total_floors,
            "price": parse_price(cell(row, "price")),
            "address": cell(row, "address"),
            "metro": cell(row, "metro"),
            "source_file": os.path.basename(path),
        })
    return listings


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS listing_descriptions (
            id TEXT PRIMARY KEY,
            url TEXT,
            description TEXT NOT NULL,
            rooms INTEGER,
            area REAL,
            floor INTEGER,
            total_floors INTEGER,
            price INTEGER,
            address TEXT,
            metro TEXT,
            source_file TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def save_listings(listings: list[dict], db_path: str) -> int:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        init_db(conn)
        conn.executemany(
            """
            INSERT INTO listing_descriptions
                (id, url, description, rooms, area, floor, total_floors, price,
                 address, metro, source_file, updated_at)
            VALUES
                (:id, :url, :description, :rooms, :area, :floor, :total_floors, :price,
                 :address, :metro, :source_file, :updated_at)
            ON CONFLICT(id) DO UPDATE SET
                url = excluded.url,
                description = excluded.description,
                rooms = excluded.rooms,
                area = excluded.area,
                floor = excluded.floor,
                total_floors = excluded.total_floors,
                price = excluded.price,
                address = excluded.address,
                metro = excluded.metro,
                source_file = excluded.source_file,
                updated_at = excluded.updated_at
            """,
            [{**item, "updated_at": now} for item in listings],
        )
        conn.commit()
    return len(listings)


def main(data_dir: str = "data", db_path: str = DEFAULT_DB_PATH) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    files = sorted(glob.glob(os.path.join(data_dir, "*.xls*")))
    if not files:
        print(f"В папке '{data_dir}' не найдено Excel-файлов.")
        return

    # Дубли по id между файлами схлопываем, оставляя самое длинное описание
    unique: dict[str, dict] = {}
    for path in files:
        print(f"Обработка: {path}")
        try:
            listings = extract_listings_from_file(path)
        except Exception as exc:
            print(f"  ⚠ ошибка: {exc}")
            continue
        print(f"  → найдено описаний: {len(listings)}")
        for item in listings:
            current = unique.get(item["id"])
            if current is None or len(item["description"]) > len(current["description"]):
                unique[item["id"]] = item

    if not unique:
        print("Не удалось извлечь описания.")
        return

    saved = save_listings(list(unique.values()), db_path)
    print(f"\nСохранено {saved} уникальных описаний в '{db_path}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Извлечение описаний объявлений в SQLite")
    parser.add_argument("--data-dir", default="data", help="Папка с Excel-выгрузками")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Путь к SQLite-базе с описаниями")
    args = parser.parse_args()
    main(data_dir=args.data_dir, db_path=args.db)
