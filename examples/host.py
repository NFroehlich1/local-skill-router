"""A minimal host adapter. Replace the example data and loader with the host API."""
from skill_router import SkillIndex

# These are the only records visible to the current principal.
records = {
    "files:pdf": ("PDF", "Rechnungen auslesen", "Extrahiere Betrag und Datum."),
    "files:sheet": ("Excel", "Werte übertragen", "Erstelle eine Zeile je Rechnung."),
}


def load_skill(skill_id):
    # Real hosts must check current permissions again here, including after revocation.
    return records[skill_id][2]


def main():
    router = SkillIndex({"id": key, "name": name, "description": desc}
                        for key, (name, desc, _) in records.items())
    first = router.select(query="Rechnungen aus PDF auslesen", budget=100)
    print(first["context"])
    more = router.search(query="Werte in Excel übertragen", budget=100,
                         exclude_ids=[s["id"] for s in first["skills"]])
    print(more["context"])
    # Simulated choice by a model. Selection is not an instruction to run a skill.
    chosen = "files:sheet"
    if chosen in {item["id"] for item in more["skills"]}:
        print(load_skill(chosen))


if __name__ == "__main__":
    main()
