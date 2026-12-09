import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
driver = GraphDatabase.driver(os.getenv("NEO4J_URI"),
                              auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")))
db = os.getenv("NEO4J_DATABASE")

with driver.session(database=db) as s:
    print("=== NODES ===")
    for r in s.run("CALL db.schema.nodeTypeProperties()"):
        print(r["nodeLabels"], r["propertyName"], r["propertyTypes"])
    print("\n=== RELATIONSHIPS (pattern) ===")
    for r in s.run("""MATCH (a)-[r]->(b)
                      RETURN DISTINCT labels(a)[0] AS from, type(r) AS rel, labels(b)[0] AS to,
                             count(*) AS n ORDER BY n DESC"""):
        print(f"({r['from']})-[:{r['rel']}]->({r['to']})  x{r['n']}")
    print("\n=== REL PROPERTIES ===")
    for r in s.run("CALL db.schema.relTypeProperties()"):
        print(r["relType"], r["propertyName"], r["propertyTypes"])
    print("\n=== SAMPLE NODES ===")
    for r in s.run("CALL db.labels() YIELD label RETURN label"):
        lbl = r["label"]
        n = s.run(f"MATCH (n:`{lbl}`) RETURN properties(n) AS p LIMIT 1").single()
        print(lbl, "->", n["p"] if n else None)
driver.close()