import json
from collections import defaultdict

FILE_PATH = "data/processed/players.json"
MIN_PLAYERS_PER_TEAM = 4
EXPECTED_TEAMS = {
    "MEX","RSA","KOR","CZE",
    "CAN","BIH","QAT","SUI",
    "BRA","MAR","HTI","SCO",
    "USA","PAR","AUS","TUR",
    "GER","CUW","CIV","ECU",
    "NED","JPN","SWE","TUN",
    "BEL","EGY","IRN","NZL",
    "ESP","CPV","KSA","URU",
    "FRA","SEN","IRQ","NOR",
    "ARG","ALG","AUT","JOR",
    "POR","COD","UZB","COL",
    "ENG","CRO","GHA","PAN"
}


def load_players():
    with open(FILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def audit(players):
    errors = []
    warnings = []
    team_players = defaultdict(list)

    for p in players:
        team_players[p["team"]].append(p)

    missing = EXPECTED_TEAMS - set(team_players.keys())
    if missing:
        errors.append(f"Faltan equipos: {sorted(missing)}")

    for team, plist in team_players.items():
        if len(plist) < 3:
            errors.append(f"{team}: solo {len(plist)} jugadores (CRITICO)")
        elif len(plist) < MIN_PLAYERS_PER_TEAM:
            warnings.append(f"{team}: {len(plist)} jugadores (recomendado >= {MIN_PLAYERS_PER_TEAM})")

        pen_takers = [p for p in plist if p["is_penalty_taker"]]
        if len(pen_takers) == 0:
            warnings.append(f"{team}: sin penalty taker")
        if len(pen_takers) > 1:
            errors.append(f"{team}: {len(pen_takers)} penalty takers")

        attackers = [p for p in plist if p["position"] in ["FW", "MID"]]
        if len(attackers) < 3:
            warnings.append(f"{team}: pocos jugadores ofensivos ({len(attackers)})")

    seen = set()
    for p in players:
        key = (p["name"], p["team"])
        if key in seen:
            errors.append(f"Duplicado: {p['name']} ({p['team']})")
        seen.add(key)

    for p in players:
        gpm = p["goals_per_match"]

        if p["position"] == "FW":
            if gpm > 0.9:
                errors.append(f"{p['name']}: goals_per_match demasiado alto ({gpm})")
            elif gpm < 0.15:
                warnings.append(f"{p['name']}: FW con goals_per_match bajo ({gpm})")

        if p["position"] == "MID" and gpm > 0.35:
            warnings.append(f"{p['name']}: MID con goals_per_match alto ({gpm})")

        if p["position"] == "DEF" and gpm > 0.15:
            warnings.append(f"{p['name']}: DEF con goals_per_match alto ({gpm})")

    for p in players:
        if p["position"] == "GK":
            warnings.append(f"{p['name']} ({p['team']}): GK innecesario en modelo")

    teams_count = len(team_players)
    total_players = len(players)

    print("\n=== SUMMARY ===")
    print(f"Teams: {teams_count}")
    print(f"Players: {total_players}")
    print(f"Avg players per team: {total_players / teams_count:.2f}")

    print("\n=== ERRORS ===")
    for e in errors:
        print("ERROR:", e)

    print("\n=== WARNINGS ===")
    for w in warnings:
        print("WARNING:", w)

    print("\n=== STATUS ===")
    if not errors:
        print("OK: Dataset usable")
    else:
        print("ERROR: Dataset con errores criticos")


if __name__ == "__main__":
    players = load_players()
    audit(players)
