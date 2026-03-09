# write_jds.py
import pandas as pd
from pathlib import Path

JDS = {
 "aviation": """HR title: Aviation Operations Coordinator
Responsibilities:
- Coordinate flight schedules, crew rosters, and ground support requests.
- Maintain compliance with FAA and airport safety protocols.
- Track maintenance logs and escalate discrepancies to MRO teams.
- Collaborate with dispatch to manage delays, diversions, and slot times.
Requirements:
- Bachelor’s in Aviation Management or related field (or equivalent experience).
- Familiarity with FAA Part 121/135 ops, NOTAMs, weight & balance basics.
- Strong Excel/Sheets, scheduling tools, and documentation discipline.
- Clear written & verbal communication with pilots, ATC, and ground ops.""",

 "automobile": """Job title: Automotive Production Planner
Responsibilities:
- Plan and monitor assembly line schedules, material availability, and takt time.
- Coordinate with suppliers on lead times, quality holds, and shortages.
- Maintain ERP/MRP data accuracy and issue build plans to shop floor.
- Support continuous improvement (5S, Kaizen) and scrap/rework reduction.
Requirements:
- Experience with automotive manufacturing or supply chain.
- Understanding of BOMs, routings, Kanban, and lean principles.
- Proficiency with Excel and at least one ERP/MRP system.
- Strong problem solving and cross-functional communication.""",

 "engineering": """Job title: Junior Mechanical Engineer
Responsibilities:
- Assist in CAD modeling, tolerance stacks, and design for manufacturability.
- Run basic FEA checks and document validation test plans.
- Support prototype builds and root-cause analysis (DFMEA/PFMEA exposure).
- Collaborate with manufacturing on drawings, GD&T, and release process.
Requirements:
- BS in Mechanical Engineering or related.
- CAD proficiency (SolidWorks/Inventor/Fusion) and basic FEA understanding.
- Experience with lab instrumentation and test reporting.
- Strong communication and version control hygiene."""
}

def main():
    Path("data").mkdir(exist_ok=True, parents=True)
    for k, v in JDS.items():
        pd.DataFrame([{"text": v}]).to_csv(f"data/jd_{k}.csv", index=False)
        print(f"Wrote data/jd_{k}.csv")

if __name__ == "__main__":
    main()
