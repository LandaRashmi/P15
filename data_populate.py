import sqlite3
import csv
import os

csv_file = os.path.join("data", "cases.csv")  # Path to CSV file
db_file = os.path.join("data", "lara_cases.db")  # Path to SQLite DB

if not os.path.exists(csv_file):
    print(f"CSV file not found at {csv_file}.")
    exit()

conn = sqlite3.connect(db_file)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    citation TEXT, court_name TEXT, judge_name TEXT,
    case_number TEXT, plaintiff TEXT, defendant TEXT,
    date_of_judgment TEXT, reference_of_acts_and_judgments TEXT,
    head_notes TEXT, judgment TEXT
)
""")

try:
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cursor.execute("""
            INSERT INTO cases (
                citation, court_name, judge_name, case_number,
                plaintiff, defendant, date_of_judgment,
                reference_of_acts_and_judgments, head_notes, judgment
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                row['citation'], row['court_name'], row['judge_name'], 
                row['case_number'], row['plaintiff'], row['defendant'], 
                row['date_of_judgment'], row['reference_of_acts_and_judgments'], 
                row['head_notes'], row['judgment']
            ))
except Exception as e:
    print(f"Error processing CSV: {e}")
    exit()

conn.commit()
conn.close()
print(f"Database initialized and populated from {csv_file}!")
