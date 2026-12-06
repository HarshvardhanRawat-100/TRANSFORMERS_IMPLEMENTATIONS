from neo4j import GraphDatabase

URI = "bolt://localhost:7687"
USERNAME = "neo4j"
PASSWORD = "password123"

driver = GraphDatabase.driver(
    URI,
    auth=(USERNAME, PASSWORD)
)

def create_person(tx):
    tx.run("""
        CREATE (p:Person {
            name: $name,
            age: $age
        })
    """, name="Harsh", age=21)

with driver.session() as session:
    session.execute_write(create_person)

driver.close()