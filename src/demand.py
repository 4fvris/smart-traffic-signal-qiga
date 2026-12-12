"""
Traffic demand generation for the four-way signalised intersection.

Generates one SUMO route file per demand scenario. Arrivals are modelled as a
Poisson process (SUMO's period="exp(rate)" form) rather than uniform spacing,
because uniform arrivals produce artificially regular platoons that flatter
any signal controller and would make the comparison unrealistic.

Randomness is driven entirely by the SUMO --seed option at runtime, NOT baked
into the route file. This matters for experimental validity: for a given seed
every control method sees a byte-for-byte identical arrival sequence, so any
difference in the measured metrics is attributable to the signal timing alone.
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom

from config import (
    DEMAND_DIR, CONFIG_DIR, NET_FILE, SCENARIOS, TURN_SPLIT,
    VEHICLE_TYPE, FINAL_DURATION, STEP_LENGTH,
)

# Movement -> (incoming edge, outgoing edge) for every approach.
# Right/through/left are given relative to the direction of travel.
MOVEMENTS = {
    "N": {"right": ("N_in", "W_out"), "through": ("N_in", "S_out"), "left": ("N_in", "E_out")},
    "E": {"right": ("E_in", "N_out"), "through": ("E_in", "W_out"), "left": ("E_in", "S_out")},
    "S": {"right": ("S_in", "E_out"), "through": ("S_in", "N_out"), "left": ("S_in", "W_out")},
    "W": {"right": ("W_in", "S_out"), "through": ("W_in", "E_out"), "left": ("W_in", "N_out")},
}


def _pretty(elem) -> str:
    raw = ET.tostring(elem, encoding="unicode")
    return minidom.parseString(raw).toprettyxml(indent="    ")


def build_route_file(scenario: str) -> str:
    """Write demand/<scenario>.rou.xml and return its path."""
    spec = SCENARIOS[scenario]
    root = ET.Element("routes")

    vtype = ET.SubElement(root, "vType")
    for k, v in VEHICLE_TYPE.items():
        vtype.set(k, str(v))

    # Named routes, one per movement
    for approach, moves in MOVEMENTS.items():
        for move, (src, dst) in moves.items():
            r = ET.SubElement(root, "route")
            r.set("id", f"r_{approach}_{move}")
            r.set("edges", f"{src} {dst}")

    # Poisson flows, one per movement per demand segment. A steady scenario
    # has a single segment; a time-varying scenario has several.
    counter = 0
    for (begin, end, flows) in spec["profile"]:
        for approach, moves in MOVEMENTS.items():
            approach_vph = flows[approach]
            for move, _ in moves.items():
                vph = approach_vph * TURN_SPLIT[move]
                if vph <= 0:
                    continue
                rate = vph / 3600.0          # vehicles per second
                f = ET.SubElement(root, "flow")
                f.set("id", f"f{counter}_{approach}_{move}")
                counter += 1
                f.set("type", VEHICLE_TYPE["id"])
                f.set("route", f"r_{approach}_{move}")
                f.set("begin", str(begin))
                f.set("end", str(end))
                f.set("period", f"exp({rate:.6f})")
                f.set("departLane", "best")
                f.set("departSpeed", "max")

    path = DEMAND_DIR / f"{scenario}.rou.xml"
    seg_lines = "\n".join(
        f"       {b:>5} - {e:>5} s : {fl}" for (b, e, fl) in spec["profile"]
    )
    header = (
        f"<!-- Demand scenario: {scenario}  [family: {spec['family']}]\n"
        f"     {spec['description']}\n"
        f"     Demand profile (veh/h per approach):\n{seg_lines}\n"
        f"     Design (surveyed mean) flows used to size the fixed-time\n"
        f"     plan: {spec['flows']}\n"
        f"     Turn split: {TURN_SPLIT}\n"
        f"     Arrivals are Poisson; randomness comes from the SUMO seed. -->\n"
    )
    body = _pretty(root)
    body = body.replace('<?xml version="1.0" ?>\n',
                        '<?xml version="1.0" encoding="UTF-8"?>\n' + header)
    path.write_text(body, encoding="utf-8")
    return str(path)


def build_sumocfg(scenario: str) -> str:
    """Write config/<scenario>.sumocfg and return its path."""
    root = ET.Element("configuration")

    inp = ET.SubElement(root, "input")
    # RELATIVE paths, resolved by SUMO against the location of this .sumocfg.
    # Absolute paths would hard-code the machine the files were generated on
    # and break the moment the project is copied elsewhere.
    ET.SubElement(inp, "net-file").set("value", "../network/junction.net.xml")
    ET.SubElement(inp, "route-files").set("value", f"../demand/{scenario}.rou.xml")

    t = ET.SubElement(root, "time")
    ET.SubElement(t, "begin").set("value", "0")
    ET.SubElement(t, "step-length").set("value", str(STEP_LENGTH))

    rep = ET.SubElement(root, "report")
    ET.SubElement(rep, "no-step-log").set("value", "true")
    ET.SubElement(rep, "no-warnings").set("value", "true")
    ET.SubElement(rep, "duration-log.disable").set("value", "true")

    proc = ET.SubElement(root, "processing")
    # Vehicles that cannot be inserted wait in the insertion backlog rather
    # than being discarded, so demand is conserved and throughput comparisons
    # stay honest. Both limits are bounded rather than infinite: under the
    # near-saturation surge scenario an unbounded backlog grows without limit
    # and exhausts memory, and an unbounded teleport time allows permanent
    # gridlock that makes the metrics meaningless.
    ET.SubElement(proc, "max-depart-delay").set("value", "600")
    ET.SubElement(proc, "time-to-teleport").set("value", "300")
    ET.SubElement(proc, "collision.action").set("value", "warn")

    path = CONFIG_DIR / f"{scenario}.sumocfg"
    body = _pretty(root).replace('<?xml version="1.0" ?>',
                                 '<?xml version="1.0" encoding="UTF-8"?>')
    # Write via a temporary file and atomically replace, so a config can be
    # regenerated safely while simulations are reading it.
    tmp = path.with_suffix(".sumocfg.tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)
    return str(path)


def build_all():
    out = []
    for s in SCENARIOS:
        out.append((build_route_file(s), build_sumocfg(s)))
    return out


if __name__ == "__main__":
    for rou, cfg in build_all():
        print("wrote", rou)
        print("wrote", cfg)
