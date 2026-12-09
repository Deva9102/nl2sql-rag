"""A small retail database for demos: data the model never saw during training."""
import os
import random
import sqlite3
from datetime import date, timedelta

SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT,
    signup_date DATE
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    price REAL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(customer_id),
    order_date DATE,
    status TEXT
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER REFERENCES orders(order_id),
    product_id INTEGER REFERENCES products(product_id),
    quantity INTEGER
);
"""

FIRST = ["Ava", "Liam", "Maya", "Noah", "Priya", "Omar", "Lena", "Kai", "Sofia", "Arjun", "Mei", "Leo"]
LAST = ["Patel", "Garcia", "Chen", "Smith", "Kim", "Nguyen", "Rossi", "Okafor", "Silva", "Murphy"]
CITIES = ["Boston", "Chicago", "Austin", "Seattle", "Denver", "Atlanta"]
PRODUCTS = [
    ("Trail running shoes", "Footwear", 129.0), ("Rain jacket", "Outerwear", 189.0),
    ("Wool socks", "Accessories", 18.0), ("Insulated bottle", "Accessories", 32.0),
    ("Daypack 20L", "Bags", 95.0), ("Down vest", "Outerwear", 149.0),
    ("Hiking boots", "Footwear", 210.0), ("Fleece pullover", "Outerwear", 79.0),
    ("Headlamp", "Gear", 45.0), ("Trekking poles", "Gear", 120.0),
]
STATUSES = ["delivered", "delivered", "delivered", "shipped", "processing", "cancelled"]


def create_demo_db(path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    rng = random.Random(7)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)

    start = date(2025, 1, 1)
    customers = [
        (i, f"{rng.choice(FIRST)} {rng.choice(LAST)}", rng.choice(CITIES), str(start + timedelta(rng.randrange(300))))
        for i in range(1, 201)
    ]
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)",
                     [(i, *p) for i, p in enumerate(PRODUCTS, start=1)])

    orders, items, item_id = [], [], 1
    for order_id in range(1, 1201):
        orders.append((order_id, rng.randint(1, 200), str(start + timedelta(rng.randrange(330))),
                       rng.choice(STATUSES)))
        for _ in range(rng.randint(1, 4)):
            items.append((item_id, order_id, rng.randint(1, len(PRODUCTS)), rng.randint(1, 3)))
            item_id += 1
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?)", items)
    conn.commit()
    conn.close()
    print(f"Wrote {path}: 200 customers, {len(PRODUCTS)} products, {len(orders)} orders, {len(items)} order items")
    return path
