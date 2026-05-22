
from neo4j import GraphDatabase
from dotenv import load_dotenv
import os
load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URL", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USER", "neo4j"), "123456789"),
)
try:
    with driver.session() as session:
        print("Connected to Neo4j successfully!")
        print(session.run("MATCH (n:__Node__) RETURN n LIMIT 1").data())
finally:
    print("Closing Neo4j driver connection.")
    driver.close()