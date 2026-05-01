"""
dossard_simulator.py
Simule 10 scouts avec GPS, chutes, SOS, isolation.
Écrit directement dans DWH_SCOUT.dbo.fact_Emergency (SQL Server)
"""

import random
import math
import time
import threading
from datetime import datetime
from database import get_conn, insert_scout_event, get_all_scouts

random.seed()

# ─── CONFIG ───────────────────────────────────────────────
UPDATE_EVERY  = 1.0
TRAIL_CENTER  = (36.8521, 10.1234)
TRAIL_RADIUS  = 0.002

# Probabilités
PROB_FALL    = 0.002
PROB_SOS     = 0.001
PROB_RECOVER = 0.05

CROWD_RADIUS   = 0.0005
ISOLATED_DIST  = 0.0015

# Load scouts from Dim_membre (top 10)
def load_scouts():
    return get_all_scouts()

SCOUTS = load_scouts()


class ScoutAgent:
    def __init__(self, scout_info):
        self.id      = scout_info["id"]
        self.name    = scout_info["name"]
        self.dossard = scout_info["dossard"]

        angle = random.uniform(0, 2 * math.pi)
        dist  = random.uniform(0, TRAIL_RADIUS * 0.5)
        self.lat = TRAIL_CENTER[0] + dist * math.cos(angle)
        self.lon = TRAIL_CENTER[1] + dist * math.sin(angle)

        self.direction = random.uniform(0, 2 * math.pi)
        self.speed     = random.uniform(0.5, 2.5)

        self.status  = "normal"
        self.battery = random.uniform(70, 100)
        self.sos     = False
        self.fall    = False

    def move(self):
        if self.status in ["fall", "sos"]:
            self.speed = 0
            return

        self.direction += random.uniform(-0.3, 0.3)
        self.speed = max(0.3, min(4.0, self.speed + random.uniform(-0.2, 0.2)))

        step = (self.speed / 3600) / 111
        self.lat += step * math.cos(self.direction)
        self.lon += step * math.sin(self.direction)

        dlat = self.lat - TRAIL_CENTER[0]
        dlon = self.lon - TRAIL_CENTER[1]
        if math.sqrt(dlat**2 + dlon**2) > TRAIL_RADIUS:
            self.direction += math.pi + random.uniform(-0.5, 0.5)

    def random_events(self):
        events = []

        if self.status == "normal":
            if random.random() < PROB_FALL:
                self.status = "fall"
                self.fall   = True
                self.speed  = 0
                events.append(("fall", f"Chute détectée — dossard #{self.dossard}"))

            elif random.random() < PROB_SOS:
                self.status = "sos"
                self.sos    = True
                self.speed  = 0
                events.append(("sos", f"SOS activé — dossard #{self.dossard}"))

        elif self.status in ["fall", "sos"]:
            if random.random() < PROB_RECOVER:
                self.status = "normal"
                self.fall   = False
                self.sos    = False
                events.append(("recovered", f"Scout #{self.dossard} récupéré"))

        self.battery = max(0, self.battery - random.uniform(0, 0.01))
        if self.battery < 20:
            events.append(("battery_low",
                           f"Batterie faible #{self.dossard}: {self.battery:.0f}%"))

        return events

    def dist_from_others(self, agents):
        others = [(a.lat, a.lon) for a in agents
                  if a.id != self.id and a.status == "normal"]
        if not others:
            return 0
        return min(
            math.sqrt((self.lat - lat)**2 + (self.lon - lon)**2)
            for lat, lon in others
        )

    def to_dict(self):
        return {
            "id": self.id, "name": self.name, "dossard": self.dossard,
            "lat": self.lat, "lon": self.lon, "speed": self.speed,
            "battery": self.battery, "status": self.status,
            "sos": self.sos, "fall": self.fall,
        }


def check_group_rules(agents):
    """Vérifie isolation + crowd, insère alertes dans fact_Emergency."""
    for agent in agents:
        if agent.status in ["fall", "sos"]:
            continue

        dist = agent.dist_from_others(agents)

        if dist > ISOLATED_DIST and agent.status != "isolated":
            agent.status = "isolated"
            print(f"  🟡 Scout #{agent.dossard} ({agent.name}) isolé — {dist*111000:.0f}m")
            insert_scout_event(
                scout_id=agent.id,
                event_type="isolated",
                description=f"Scout #{agent.dossard} isolé — {dist*111000:.0f}m du groupe",
                lat=agent.lat, lon=agent.lon,
                battery=agent.battery,
                dist_from_group=dist * 111000
            )

        elif dist <= ISOLATED_DIST and agent.status == "isolated":
            agent.status = "normal"

    # Crowd check
    active = [a for a in agents if a.status == "normal"]
    if len(active) >= 6:
        center_lat = sum(a.lat for a in active) / len(active)
        center_lon = sum(a.lon for a in active) / len(active)
        close = sum(
            1 for a in active
            if math.sqrt((a.lat - center_lat)**2 + (a.lon - center_lon)**2) < CROWD_RADIUS
        )
        if close >= 6:
            print(f"  🚨 Foule dense — {close} scouts dans zone restreinte")
            insert_scout_event(
                scout_id=None,
                event_type="crowd_danger",
                description=f"Foule dense — {close} scouts dans zone restreinte",
                lat=center_lat, lon=center_lon
            )


def save_events_to_db(agents, events):
    """Sauvegarde les events random (fall, sos, battery_low, recovered)."""
    for scout_id, event_type, description in events:
        agent = next((a for a in agents if a.id == scout_id), None)
        if not agent:
            continue
        insert_scout_event(
            scout_id=scout_id,
            event_type=event_type,
            description=description,
            lat=agent.lat,
            lon=agent.lon,
            battery=agent.battery,
            dist_from_group=agent.dist_from_others(agents) * 111000
        )


def print_status(agents, tick):
    print(f"\n{'='*60}")
    print(f"⏱  Tick {tick:04d} — {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*60}")
    for a in agents:
        icon = {"normal": "🟢", "fall": "🔴", "sos": "🆘",
                "isolated": "🟡"}.get(a.status, "⚪")
        print(f"  {icon} #{a.dossard} {a.name:20s} "
              f"spd:{a.speed:.1f}km/h bat:{a.battery:.0f}%"
              f"{' 📍ISOLÉ'  if a.status == 'isolated' else ''}"
              f"{' 💥CHUTE'  if a.fall else ''}"
              f"{' 🆘SOS'    if a.sos  else ''}")


def trigger_scenario(agents, scenario):
    if scenario == "1":
        agents[2].status = "fall"
        agents[2].fall   = True
        agents[2].speed  = 0
        insert_scout_event(agents[2].id, "fall",
                           f"Scénario: {agents[2].name} vient de tomber",
                           lat=agents[2].lat, lon=agents[2].lon,
                           battery=agents[2].battery)
        print(f"🎬 Scénario 1: {agents[2].name} vient de tomber!")

    elif scenario == "2":
        agents[6].status = "sos"
        agents[6].sos    = True
        agents[6].speed  = 0
        insert_scout_event(agents[6].id, "sos",
                           f"Scénario: {agents[6].name} a activé SOS",
                           lat=agents[6].lat, lon=agents[6].lon,
                           battery=agents[6].battery)
        print(f"🎬 Scénario 2: {agents[6].name} a activé SOS!")

    elif scenario == "3":
        agents[9].lat   += TRAIL_RADIUS * 1.2
        agents[9].status = "isolated"
        insert_scout_event(agents[9].id, "isolated",
                           f"Scénario: {agents[9].name} s'est isolé",
                           lat=agents[9].lat, lon=agents[9].lon,
                           battery=agents[9].battery)
        print(f"🎬 Scénario 3: {agents[9].name} s'est isolé!")

    elif scenario == "4":
        for a in agents:
            a.lat    = TRAIL_CENTER[0] + random.uniform(-0.0001, 0.0001)
            a.lon    = TRAIL_CENTER[1] + random.uniform(-0.0001, 0.0001)
            a.status = "normal"
        print("🎬 Scénario 4: Tous les scouts se regroupent (foule)!")

    elif scenario == "5":
        for a in agents:
            a.status = "normal"
            a.fall   = False
            a.sos    = False
        print("🎬 Scénario 5: Reset — tous les scouts sont normaux")


def input_thread(agents):
    print("\n📋 Scénarios disponibles:")
    print("   1 → Chute")
    print("   2 → SOS")
    print("   3 → Isolation")
    print("   4 → Foule dense")
    print("   5 → Reset")
    print("   q → Quitter\n")
    while True:
        try:
            cmd = input()
            if cmd == "q":
                import os; os._exit(0)
            trigger_scenario(agents, cmd)
        except EOFError:
            # Quand lancé en thread depuis main.py, stdin peut être fermé
            time.sleep(1)
            continue
        except Exception:
            time.sleep(1)
            continue



def main():
    print("=" * 60)
    print("🏕️  SCOUT DOSSARD SIMULATOR — SQL Server")
    print("=" * 60)

    # Test connexion
    from database import test_connection
    if not test_connection():
        print("❌ Impossible de démarrer — vérifie SQL Server")
        return

    agents = [ScoutAgent(s) for s in SCOUTS]

    t = threading.Thread(target=input_thread, args=(agents,), daemon=True)
    t.start()

    tick = 0
    print(f"\n🚀 Simulation démarrée — écriture dans DWH_SCOUT.dbo.fact_Emergency\n")

    while True:
        tick += 1

        all_events = []
        for agent in agents:
            agent.move()
            events = agent.random_events()
            for event_type, desc in events:
                all_events.append((agent.id, event_type, desc))
                print(f"  ⚡ [{agent.dossard}] {desc}")

        # Sauvegarde events dans fact_Emergency
        if all_events:
            save_events_to_db(agents, all_events)

        # Règles groupe
        check_group_rules(agents)

        # Affichage console toutes les 10s
        if tick % 10 == 0:
            print_status(agents, tick)

        time.sleep(UPDATE_EVERY)


if __name__ == "__main__":
    main()

    