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
