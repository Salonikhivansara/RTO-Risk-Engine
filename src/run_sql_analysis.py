
import sqlite3

# Connect to SQLite database
connection = sqlite3.connect("data/rto.db")

# Read SQL file
with open("src/features.sql", "r") as file:
    sql_code = file.read()

# Execute each SQL query separately
queries = sql_code.split(";")

for query in queries:
    if query.strip():
        cursor = connection.execute(query)

        if cursor.description:
            print("\n" + "=" * 50)
            print("SQL ANALYSIS RESULT")
            print("=" * 50)

            columns = [column[0] for column in cursor.description]
            print(" | ".join(columns))

            for row in cursor.fetchall():
                print(row)

connection.close()

print("\nSQL ANALYSIS COMPLETED!")
